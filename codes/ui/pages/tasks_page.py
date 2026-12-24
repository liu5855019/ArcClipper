# codes/ui/pages/tasks_page.py
# 任务页容器：组合任务列表、任务详情、分段编辑三个子页，并提供底部状态/进度等共享辅助。
# 运行控制与事件在 task_run.py，日志同步在 task_log.py，详情界面在 task_detail_page.py。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox, QStackedWidget, QWidget

from codes.pipeline import task as task_store
from codes.ui.pages.segment_editor_page import SegmentEditorPageMixin
from codes.ui.pages.task_detail_page import TaskDetailPageMixin
from codes.ui.pages.task_list_page import TaskListPageMixin
from codes.ui.pages.task_log import TaskLogMixin
from codes.ui.pages.task_run import TaskRunMixin


class TasksPageMixin(
    TaskListPageMixin,
    TaskDetailPageMixin,
    SegmentEditorPageMixin,
    TaskRunMixin,
    TaskLogMixin,
):
    # 三个子页共用一套运行状态，组合在这里。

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

    def _open_path(self, path_text: str) -> None:
        if not path_text:
            return
        path = Path(path_text)
        if not path.exists():
            QMessageBox.information(self, "文件不存在", str(path))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
