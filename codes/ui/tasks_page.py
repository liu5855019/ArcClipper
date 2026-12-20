# codes/ui/tasks_page.py
# 任务页容器：组合任务列表、任务详情、分段编辑三个子页，
# 并负责运行控制（启动/继续/取消）、子进程事件、进度与日志等共享逻辑。

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox, QStackedWidget, QWidget

from codes.pipeline import task as task_store
from codes.pipeline.config import PipelineConfig
from codes.ui.common import (
    STAGE_SPECS,
    STATUS_COLORS,
    _default_stage_list,
    _fmt_duration,
    _stage_artifacts,
    _stages_for_task,
    _task_key,
    _task_log_path,
    _task_stem,
)
from codes.ui.segment_editor_page import SegmentEditorPageMixin
from codes.ui.task_detail_page import TaskDetailPageMixin
from codes.ui.task_list_page import TaskListPageMixin


class TasksPageMixin(TaskListPageMixin, TaskDetailPageMixin, SegmentEditorPageMixin):
    # 三个子页共用一套运行状态，组合在这里；共享逻辑（启动/事件/日志）也放在这个类里。

    def _build_tasks_page(self) -> QWidget:
        self.tasks_stack = QStackedWidget()
        self.tasks_stack.addWidget(self._build_task_list_page())
        self.tasks_stack.addWidget(self._build_task_detail_page())
        self.tasks_stack.addWidget(self._build_segment_editor_page())
        return self.tasks_stack

    def _set_footer_status(self, text: str, color: str | None = None) -> None:
        """底部状态栏同时承担任务状态和阶段进度，状态颜色跟任务状态走。"""
        self.task_label.setText(text)
        self.task_label.setStyleSheet(f"color:{color};" if color else "color:#57606a;")

    def _task_status_text(self, task: dict) -> str:
        """底部状态文字：完成时带上总用时，其余直接显示任务状态。"""
        status = str(task.get("status") or "")
        result = task.get("result") or {}
        elapsed = result.get("elapsed")
        if status == task_store.STATUS_DONE and elapsed is not None:
            return f"{status} · 总用时 {elapsed} 秒"
        return status

    def _set_progress(self, value: int) -> None:
        value = max(0, min(int(value), 100))
        self.progress.setValue(value)
        task = self._current_task()
        if task is not None:
            task["progress"] = value
            self._refresh_row_status(task)

    def _set_busy(self, active: bool) -> None:
        """没有细分进度的阶段用忙碌态，避免界面看起来卡死。"""
        value = 0 if active else 100
        self.progress.setRange(0, value)

    def _launch_task(self, cfg: PipelineConfig, task: dict, *, go_list: bool) -> None:
        if self.is_training_running():
            QMessageBox.information(
                self, "正在训练", "模型训练进行中，等训练完成或取消后再开始任务。"
            )
            return
        work = Path(cfg.work_dir)
        run_dir = work / ".run"
        run_dir.mkdir(parents=True, exist_ok=True)
        events_path = run_dir / "events.jsonl"
        job_path = run_dir / "job.json"
        job_path.write_text(
            json.dumps({
                "config": cfg.to_dict(),
                "events": str(events_path),
                "log": str(_task_log_path(work)),
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        task["status"] = task_store.STATUS_RUNNING
        task["error"] = None
        task["result"] = None
        task["progress"] = 0
        task["config"] = cfg.to_dict()
        task["roi"] = [[float(point[0]), float(point[1])] for point in cfg.roi]
        task["stages"] = _default_stage_list(cfg.to_dict())
        task_path = task_store.save_task(work, task)

        self._current_task_path = _task_key(task_path)
        self._task_by_path[self._current_task_path] = task
        self._current_work = work
        self._last_result = None
        self._error_message = None
        self._cancel_all = False
        self._stages = []
        self._stage_index = {}
        self._progress_mark = None
        self._set_busy(False)
        self._set_progress(0)

        video = task.get("video") or {}
        name = str(video.get("name") or Path(str(cfg.video_path)).name or "任务")
        self._set_footer_status(
            f"运行中 · {name}", STATUS_COLORS.get(task_store.STATUS_RUNNING)
        )
        # 分隔行由 worker 自己写进日志文件，这里只补一条选区信息，避免重复。
        self._append_log(f"选区: {cfg.roi}")

        # 上一轮的事件文件可能还在；启动前清掉，避免界面第一轮轮询读到旧事件。
        try:
            events_path.unlink(missing_ok=True)
        except OSError:
            pass
        self.worker.start(
            job_path=job_path,
            events_path=events_path,
            bootstrap_path=run_dir / "bootstrap.log",
            cwd=work,
        )
        if go_list:
            # 新任务：开始后跳到任务列表，双击任务查看阶段和日志。
            self._go_page(1)
        else:
            # 继续任务：留在详情页实时刷新。
            self._detail_task_path = self._current_task_path
            self.tasks_stack.setCurrentIndex(1)
            self._render_detail(task)
        self._update_actions()
        self._refresh_task_table()
        self._select_task(self._current_task_path)

    def _clean_unfinished_stages(self, cfg: PipelineConfig, task: dict) -> list[str]:
        """重跑前清掉「运行中/已取消/失败」阶段的半成品。

        只动被中断的那几个阶段：已完成阶段的产物保留，runner 只按产物是否存在/完整来复用。
        返回被清掉的阶段中文名，方便写日志。
        """
        work = Path(cfg.work_dir)
        task_stages = _stages_for_task(task, work)
        stage_keys = [str(stage.get("key")) for stage in task_stages]
        unfinished = {
            str(stage.get("key")) for stage in task_stages
            if stage.get("status") in ("运行中", "已取消", "失败")
        }
        retry: list[str] = []
        cfg_dict = cfg.to_dict()
        stem = _task_stem(task)
        for key in stage_keys:
            if key not in unfinished:
                continue
            for path in _stage_artifacts(work, stem, key, cfg_dict):
                try:
                    if path.is_dir():
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        path.unlink(missing_ok=True)
                except OSError:
                    pass
            retry.append(key)
        labels = {key: label for key, label in STAGE_SPECS}
        return [labels.get(key, key) for key in retry]

    def _cancel_run(self) -> None:
        if not self.worker.is_running():
            return
        self._cancel_all = True
        self._append_log("正在取消…")
        self.worker.cancel()

    def _current_task(self) -> dict | None:
        if self._current_task_path is None:
            return None
        return self._task_by_path.get(self._current_task_path)

    def _mark_current_cancelled(self) -> None:
        """关窗口时子进程被强杀，把磁盘上的“运行中”改成“已取消”。"""
        task = self._current_task()
        if task is None:
            return
        if task.get("status") == task_store.STATUS_RUNNING:
            task["status"] = task_store.STATUS_CANCELLED
        for stage in task.get("stages") or []:
            if stage.get("status") == "运行中":
                stage["status"] = "已取消"
        self._save_current_task()

    def _save_current_task(self) -> None:
        task = self._current_task()
        if task is None or self._current_task_path is None:
            return
        task_store.save_task(Path(self._current_task_path).parent, task)

    def _on_event(self, event: dict) -> None:
        kind = event.get("type")
        task = self._current_task()
        if kind == "run_start":
            self._stages = event.get("stages") or []
            self._stage_index = {item["key"]: i for i, item in enumerate(self._stages)}
            self._progress_mark = None
            if task is not None:
                task["stages"] = [
                    {"key": item.get("key", ""), "label": item.get("label", ""),
                     "status": "等待中", "elapsed": None, "message": ""}
                    for item in self._stages
                ]
                self._save_current_task()
                self._refresh_detail_live(task)
            self._set_busy(False)
            self._set_progress(0)
        elif kind == "stage":
            if task is not None:
                self._apply_stage_event(task, event)
                self._save_current_task()
            self._on_stage(event)
        elif kind == "progress":
            self._on_progress(event)
        elif kind == "log":
            # 日志内容全部以文件为准：收到任何消息都重读一次文件。
            self._refresh_log_view()
        elif kind == "result":
            self._last_result = event
            if task is not None:
                task["result"] = {k: v for k, v in event.items() if k != "type"}
                self._save_current_task()
            rallies = event.get("rallies")
            summary = f"完成，用时 {event.get('elapsed')} 秒"
            if rallies is not None:
                summary += f"，检测到 {rallies} 个回合" if rallies else "，没有检测到有效回合"
            self._append_log(summary)
            if task is not None:
                self._refresh_detail_live(task)
        elif kind == "error":
            self._error_message = event.get("message") or "未知错误"
            if task is not None:
                task["error"] = self._error_message
                self._save_current_task()
            self._append_log("错误: " + self._error_message)
            if event.get("traceback"):
                self._append_log(event["traceback"])
        elif kind == "cancelled":
            self._append_log("已取消")

    def _apply_stage_event(self, task: dict, event: dict) -> None:
        key = event.get("key")
        stages = task.get("stages") or []
        stage = next((item for item in stages if item.get("key") == key), None)
        if stage is None:
            return
        mapping = {
            "start": "运行中",
            "skip": "已跳过",
            "done": "已完成",
            "error": "失败",
        }
        status = mapping.get(str(event.get("status")))
        if status:
            stage["status"] = status
        elapsed = event.get("elapsed")
        if elapsed is not None:
            stage["elapsed"] = elapsed
        message = event.get("message")
        if message:
            stage["message"] = message

    def _on_stage(self, event: dict) -> None:
        label = event.get("label", "")
        status = event.get("status")
        index = int(event.get("index", 0))
        total = int(event.get("total", 1)) or 1

        # 阶段切换后，剩余时间要重新从新阶段的第一次进度事件开始估算。
        if status in ("start", "skip", "done", "error"):
            self._progress_mark = None

        if status == "start":
            self._set_progress(int(100 * index / total))
            self._set_busy(True)
            self._set_footer_status(
                f"运行中 · ({index + 1}/{total}) {label}",
                STATUS_COLORS.get(task_store.STATUS_RUNNING),
            )
        elif status == "skip":
            self._set_busy(False)
            self._append_log(f"跳过（复用已有结果）: {label}")
            self._set_progress(int(100 * (index + 1) / total))
        elif status == "done":
            self._set_busy(False)
            elapsed = event.get("elapsed")
            suffix = f"，{elapsed} 秒" if elapsed is not None else ""
            self._append_log(f"完成: {label}{suffix}")
            self._set_progress(int(100 * (index + 1) / total))
        elif status == "error":
            self._set_busy(False)
            self._append_log(f"失败: {label} — {event.get('message', '')}")
        if status in ("done", "skip"):
            self._set_footer_status(
                f"运行中 · ({index + 1}/{total}) {label}",
                STATUS_COLORS.get(task_store.STATUS_RUNNING),
            )
        task = self._current_task()
        if task is not None:
            self._refresh_detail_live(task)

    def _on_progress(self, event: dict) -> None:
        key = event.get("key")
        current = int(event.get("current", 0))
        total = int(event.get("total", 0))
        if not total or key not in self._stage_index or not self._stages:
            return
        index = self._stage_index[key]
        stages = len(self._stages) or 1
        fraction = min(current / total, 1.0)
        self._set_busy(False)
        self._set_progress(int(100 * (index + fraction) / stages))
        label = self._stages[index].get("label", key)

        # 用第一次进度事件做锚点，计算当前阶段的平均速度，估算剩余时间。
        # 这样不会把加载模型、启动 ffmpeg 的时间算进速度里。
        eta_text = ""
        mark = self._progress_mark
        if mark is None or current < mark[1]:
            self._progress_mark = (time.monotonic(), current)
        else:
            started, started_current = mark
            elapsed = time.monotonic() - started
            done = current - started_current
            if elapsed >= 0.5 and done > 0 and current < total:
                remaining = (total - current) / (done / elapsed)
                eta_text = f" · 剩余约 {_fmt_duration(remaining)}"

        self._set_footer_status(
            f"运行中 · ({index + 1}/{stages}) {label}  {current}/{total}{eta_text}",
            STATUS_COLORS.get(task_store.STATUS_RUNNING),
        )

    def _on_finished(self, code: int) -> None:
        if self._closing:
            return
        self._set_busy(False)
        task = self._current_task()
        done = False
        if task is not None:
            result = self._last_result
            if self._cancel_all or code == 2:
                task["status"] = task_store.STATUS_CANCELLED
                for stage in task.get("stages") or []:
                    if stage.get("status") == "运行中":
                        stage["status"] = "已取消"
            elif code == 0 and result is not None:
                task["status"] = task_store.STATUS_DONE
                task["result"] = {k: v for k, v in result.items() if k != "type"}
                done = True
            else:
                task["status"] = task_store.STATUS_FAILED
                message = self._error_message or f"子进程退出码 {code}"
                task["error"] = message
                for stage in task.get("stages") or []:
                    if stage.get("status") == "运行中":
                        stage["status"] = "失败"
                self._append_log("失败: " + message)
                tail = self.worker.bootstrap_tail()
                if tail:
                    self._append_log("[子进程启动日志]\n" + tail)
            task["progress"] = 100 if done else 0
            self._save_current_task()

        if self._cancel_all:
            self._set_progress(0)
        elif done:
            self._set_progress(100)
        if task is not None:
            status = str(task.get("status") or "")
            self._set_footer_status(self._task_status_text(task), STATUS_COLORS.get(status))
        else:
            self._set_footer_status("就绪")

        self._cancel_all = False
        self._update_actions()
        self._refresh_task_table()
        if self._current_task_path:
            self._select_task(self._current_task_path)
        if task is not None:
            self._refresh_detail_live(task)

    def _run_log_path(self) -> Path | None:
        """正在运行的任务的日志文件（界面写的日志必须进这个文件，而不是正在浏览的别的任务）。"""
        if self._current_work is None:
            return None
        return _task_log_path(Path(self._current_work))

    def _current_log_path(self) -> Path | None:
        """当前界面显示的任务的日志文件。"""
        if self._detail_task_path:
            return _task_log_path(Path(self._detail_task_path).parent)
        return self._run_log_path()

    def _append_log(self, text: str, write_file: bool = True) -> None:
        """界面自己产生的日志也写进任务日志文件，然后按文件内容刷新日志框。"""
        if text and write_file:
            path = self._run_log_path()
            if path is not None:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a", encoding="utf-8", newline="\n") as handle:
                        handle.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")
                except OSError:
                    pass
        self._refresh_log_view()

    def _refresh_log_view(self) -> None:
        """日志框只显示文件内容：收到消息就整段重读文件，避免界面和文件对不上。"""
        if self._detail_task_path is None or self._detail_task_path != self._current_task_path:
            return
        path = self._current_log_path()
        if path is None:
            return
        try:
            text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        except OSError:
            return
        self.log.setPlainText(text)
        scrollbar = self.log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _clear_log(self) -> None:
        path = self._current_log_path()
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")
            except OSError:
                pass
        self._refresh_log_view()
        if self._detail_task_path is None or self._detail_task_path != self._current_task_path:
            self.log.clear()

    def _open_path(self, path_text: str) -> None:
        if not path_text:
            return
        path = Path(path_text)
        if not path.exists():
            QMessageBox.information(self, "文件不存在", str(path))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
