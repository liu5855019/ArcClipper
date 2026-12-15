# codes/ui/worker_client.py
# 在子进程里跑 codes.pipeline.worker，并通过 events.jsonl 接收进度 / 日志。
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from codes.pipeline.paths import is_frozen, project_root

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class PipelineProcess(QObject):
    event = Signal(dict)
    finished = Signal(int)
    started = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._events_path: Path | None = None
        self._offset = 0
        self._buf = b""
        self._bootstrap_path: Path | None = None
        self._bootstrap_handle = None

        # 进度事件在 worker 侧已按时间/百分比节流，这里不必高频轮询：
        # 400ms 一次既能及时刷新进度条和日志，又能明显降低读文件的开销。
        self._timer = QTimer(self)
        self._timer.setInterval(400)
        self._timer.timeout.connect(self._poll)

    # ------------------------------------------------------------------
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, job_path: Path, events_path: Path, bootstrap_path: Path, cwd: Path) -> None:
        self._events_path = Path(events_path)
        self._bootstrap_path = Path(bootstrap_path)
        self._offset = 0
        self._buf = b""

        self._bootstrap_handle = self._bootstrap_path.open("wb")
        cmd = self._command(job_path)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        if not is_frozen():
            # 源码模式下 cwd 是工作目录，需要显式把项目根加进 sys.path
            root = str(project_root())
            env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._bootstrap_handle,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
        self._timer.start()
        self.started.emit()

    def cancel(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(self._proc.pid), "/T", "/F"],
                check=False,
                capture_output=True,
                creationflags=CREATE_NO_WINDOW,
            )
        else:
            self._proc.terminate()

    def bootstrap_tail(self, lines: int = 20) -> str:
        if not self._bootstrap_path or not self._bootstrap_path.is_file():
            return ""
        try:
            text = self._bootstrap_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    # ------------------------------------------------------------------
    def _command(self, job_path: Path) -> list[str]:
        if is_frozen():
            return [sys.executable, "--worker", str(job_path)]
        return [sys.executable, "-m", "codes.pipeline.worker", str(job_path)]

    def _poll(self) -> None:
        self._read_events()
        if self._proc is None:
            return
        code = self._proc.poll()
        if code is None:
            return

        self._read_events()  # 进程退出前最后几条
        self._timer.stop()
        self._proc = None
        if self._bootstrap_handle is not None:
            try:
                self._bootstrap_handle.close()
            except OSError:
                pass
            self._bootstrap_handle = None
        self.finished.emit(int(code))

    def _read_events(self) -> None:
        if not self._events_path:
            return
        try:
            with self._events_path.open("rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
                self._offset = handle.tell()
        except OSError:
            return
        if not chunk:
            return

        self._buf += chunk
        while b"\n" in self._buf:
            raw, self._buf = self._buf.split(b"\n", 1)
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except ValueError:
                continue
            if isinstance(payload, dict):
                self.event.emit(payload)
