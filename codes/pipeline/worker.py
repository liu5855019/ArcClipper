# codes/pipeline/worker.py
# 子进程入口：读 job.json，执行流水线，把事件写成 JSONL（界面轮询这个文件）。
# 用独立进程的好处：torch 崩溃 / 内存爆炸不会带崩界面，取消直接杀进程。
from __future__ import annotations

import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


class _Emitter:
    """把事件写成 JSONL 给界面轮询，同时把日志行直接追加进任务日志文件。"""

    def __init__(self, events_path: Path, log_path: Path, title: str = "任务") -> None:
        events_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._events = events_path.open("w", encoding="utf-8", newline="\n", buffering=1)
        self._log = log_path.open("a", encoding="utf-8", newline="\n", buffering=1)
        # 走 log() 而不是 write_log()：这样分隔行也会作为事件发给界面，
        # 界面实时显示的内容和日志文件保持一致。
        self.log(f"===== {title}开始 {time.strftime('%Y-%m-%d %H:%M:%S')} =====")

    def emit(self, payload: dict) -> None:
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with self._lock:
            self._events.write(line + "\n")

    def write_log(self, text: str) -> None:
        """直接追加一行到任务日志文件（界面显示的就是这个文件）。"""
        text = _ANSI.sub("", str(text)).rstrip()
        if not text:
            return
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self._log.write(f"[{stamp}] {text}\n")

    def log(self, text: str, level: str = "info") -> None:
        text = _ANSI.sub("", str(text)).rstrip()
        if not text:
            return
        self.write_log(text)
        self.emit({"type": "log", "level": level, "text": text, "ts": time.time()})

    def close(self) -> None:
        for handle in (self._events, self._log):
            try:
                handle.close()
            except OSError:
                pass


class _Redirect:
    """把子进程的 stdout/stderr 变成日志事件（日志同时写进任务日志文件）。

    tqdm 进度条用 \r 原地刷新，这里只在换行或 flush 时输出最后一条，
    并对 \r 行做节流，避免日志面板被几千行进度条淹没。
    """

    def __init__(self, emitter: _Emitter, level: str) -> None:
        self._emitter = emitter
        self._level = level
        self._buf = ""
        self._pending_cr = ""
        self._last_cr_emit = 0.0
        self.encoding = "utf-8"
        self.errors = "replace"

    def write(self, text) -> int:
        if not isinstance(text, str):
            text = str(text)
        self._buf += text
        self._drain()
        return len(text)

    def _drain(self) -> None:
        while True:
            newline = self._buf.find("\n")
            carriage = self._buf.find("\r")
            if newline < 0 and carriage < 0:
                break
            if carriage < 0 or (0 <= newline < carriage):
                line = self._buf[:newline]
                self._buf = self._buf[newline + 1:]
                if self._pending_cr:
                    self._emit(self._pending_cr)
                    self._pending_cr = ""
                if line.strip():
                    self._emit(line)
            else:
                segment = self._buf[:carriage]
                self._buf = self._buf[carriage + 1:]
                if segment.strip():
                    self._pending_cr = segment

    def _emit(self, text: str) -> None:
        self._emitter.log(text, self._level)

    def flush(self) -> None:
        self._drain()
        now = time.time()
        if self._pending_cr and now - self._last_cr_emit >= 0.8:
            self._emit(self._pending_cr)
            self._pending_cr = ""
            self._last_cr_emit = now

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._emitter._log.fileno()


# 进度节流：逐帧上报会写出大量事件行，界面也来不及显示。
# 同一阶段最多每 _PROGRESS_MIN_INTERVAL 秒发一条；完成度一次推进超过
# _PROGRESS_MIN_PERCENT 个百分点时也补发一条，避免慢速阶段长时间没动静。
_PROGRESS_MIN_INTERVAL = 0.3
_PROGRESS_MIN_PERCENT = 5


class _WorkerHooks:
    def __init__(self, emitter: _Emitter) -> None:
        self._e = emitter
        self._progress_state: dict[str, tuple[float, int]] = {}

    def run_start(self, stages: list[dict]) -> None:
        self._progress_state.clear()
        self._e.emit({"type": "run_start", "stages": stages})

    def stage(self, key, label, status, index, total, elapsed=None, message="") -> None:
        # 阶段日志由 worker 统一写入，保证和流水线日志严格按发生顺序落盘；
        # 界面只负责刷新显示，不再异步追加，避免阶段行跑到后面的日志后面。
        if status == "skip":
            self._e.log(f"跳过（复用已有结果）: {label}")
        elif status == "done":
            suffix = f"，{elapsed} 秒" if elapsed is not None else ""
            self._e.log(f"完成: {label}{suffix}")
        elif status == "error":
            self._e.log(f"失败: {label} — {message}")
        self._e.emit({
            "type": "stage", "key": key, "label": label, "status": status,
            "index": index, "total": total, "elapsed": elapsed, "message": message,
        })

    def progress(self, key, current, total) -> None:
        total = int(total or 0)
        current = int(current or 0)
        if total <= 0:
            return
        finished = current >= total
        percent = 100 if finished else min(99, current * 100 // total)
        now = time.monotonic()

        last = self._progress_state.get(key)
        if last is not None and not finished:
            last_time, last_percent = last
            if (now - last_time < _PROGRESS_MIN_INTERVAL
                    and percent - last_percent < _PROGRESS_MIN_PERCENT):
                return

        self._progress_state[key] = (now, percent)
        self._e.emit({"type": "progress", "key": key, "current": current, "total": total})

    def log(self, text, level="info") -> None:
        self._e.log(text, level)


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    events_path = Path(job["events"])
    log_path = Path(job["log"])
    emitter = _Emitter(events_path, log_path)

    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = _Redirect(emitter, "stdout")
    sys.stderr = _Redirect(emitter, "stderr")

    try:
        from .config import PipelineConfig
        from .runner import Cancelled, run_pipeline

        cfg = PipelineConfig.from_dict(job["config"], sport=job.get("sport"))
        problems = cfg.validate()
        if problems:
            emitter.emit({"type": "error", "message": "参数不合法: " + "; ".join(problems)})
            return 1

        result = run_pipeline(cfg, _WorkerHooks(emitter), sport=job.get("sport"))
        emitter.log(f"===== 任务结束，用时 {result.get('elapsed')} 秒 =====")
        emitter.emit({"type": "result", **result})
        return 0

    except Cancelled:
        emitter.log("===== 任务已取消 =====")
        emitter.emit({"type": "cancelled", "message": "已取消"})
        return 2

    except BaseException as exc:  # noqa: BLE001 - 需要把任何异常都回报给界面
        emitter.log(f"===== 任务失败: {type(exc).__name__}: {exc} =====")
        emitter.emit({
            "type": "error",
            "message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        return 1

    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:  # noqa: BLE001, S110
            pass
        sys.stdout, sys.stderr = old_stdout, old_stderr
        emitter.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python -m codes.pipeline.worker <job.json>", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(main(sys.argv[1]))
