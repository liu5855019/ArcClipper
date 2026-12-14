# codes/ui/task_list_page.py
# 任务列表页：扫描任务目录、展示任务表格、进入详情、删除任务与打开输出目录。

from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.ui.common import (
    STATUS_COLORS,
    _fmt_duration,
    _page_header,
    _status_text,
    _task_key,
)


class TaskListPageMixin:
    def _build_task_list_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(_page_header(
            "任务列表",
            "一个视频一条任务。双击任务进入详情，查看处理阶段、日志和产物；"
            "选中后点『删除任务』会删除整个任务文件夹。",
        ))

        toolbar = QHBoxLayout()
        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.clicked.connect(self._refresh_tasks)
        self.delete_task_btn = QPushButton("删除任务")
        self.delete_task_btn.setToolTip(
            "删除选中任务的整个工作目录（task.json、日志和所有产物），不可恢复。"
        )
        self.delete_task_btn.clicked.connect(self._delete_selected_task)
        toolbar.addWidget(self.refresh_btn)
        toolbar.addWidget(self.delete_task_btn)
        toolbar.addStretch(1)
        self.cancel_task_btn = QPushButton("取消当前任务")
        self.cancel_task_btn.clicked.connect(self._cancel_run)
        toolbar.addWidget(self.cancel_task_btn)
        self.tasks_open_btn = QPushButton("打开输出目录")
        self.tasks_open_btn.clicked.connect(self._open_output)
        toolbar.addWidget(self.tasks_open_btn)
        layout.addLayout(toolbar)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["视频", "时长", "状态", "更新时间", "输出"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setAcceptDrops(False)
        self.table.viewport().setAcceptDrops(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3, 4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemDoubleClicked.connect(self._on_table_double_click)
        layout.addWidget(self.table, 1)
        return page

    def _refresh_row_status(self, task: dict) -> None:
        if self._current_task_path is None:
            return
        for row in range(self.table.rowCount()):
            if self._task_path_at_row(row) != self._current_task_path:
                continue
            item = self.table.item(row, 2)
            if item is None:
                item = QTableWidgetItem()
                self.table.setItem(row, 2, item)
            item.setText(_status_text(task))
            color = STATUS_COLORS.get(str(task.get("status") or ""))
            if color:
                item.setForeground(QColor(color))
            return

    def _refresh_tasks(self) -> None:
        self._scanned_root = ""
        self._refresh_task_table()

    def _refresh_task_table(self) -> None:
        root = self._out_root()
        if root and root != self._scanned_root:
            for task_path, task in task_store.scan_tasks(root):
                # 不覆盖本次会话里正在更新的任务（尤其是当前运行中的任务）。
                self._task_by_path.setdefault(_task_key(task_path), task)
            self._scanned_root = root
        self._fill_task_table()

    def _fill_task_table(self) -> None:
        selected = self._selected_task_path()
        items = sorted(
            self._task_by_path.items(),
            key=lambda item: str(item[1].get("updated_at", "")),
            reverse=True,
        )

        self.table.blockSignals(True)
        try:
            self.table.setRowCount(0)
            for row, (task_path, task) in enumerate(items):
                self.table.insertRow(row)
                video = task.get("video") or {}
                name = str(video.get("name") or Path(str(video.get("path", ""))).name or "未命名")
                name_item = QTableWidgetItem(name)
                name_item.setData(Qt.ItemDataRole.UserRole, task_path)
                name_item.setToolTip(str(video.get("path", "")))
                self.table.setItem(row, 0, name_item)

                duration_item = QTableWidgetItem(_fmt_duration(video.get("duration")))
                self.table.setItem(row, 1, duration_item)

                status = str(task.get("status") or task_store.STATUS_PENDING)
                status_item = QTableWidgetItem(_status_text(task))
                color = STATUS_COLORS.get(status)
                if color:
                    status_item.setForeground(QColor(color))
                self.table.setItem(row, 2, status_item)

                updated = str(task.get("updated_at", "")).replace("T", " ")[:19]
                self.table.setItem(row, 3, QTableWidgetItem(updated))

                result = task.get("result") or {}
                output = result.get("output")
                output_name = Path(str(output)).name if output else ""
                self.table.setItem(row, 4, QTableWidgetItem(output_name))
        finally:
            self.table.blockSignals(False)

        if selected:
            self._select_task(selected)

    def _selected_task_path(self) -> str | None:
        rows = {index.row() for index in self.table.selectedIndexes()}
        if len(rows) != 1:
            return None
        return self._task_path_at_row(rows.pop())

    def _task_path_at_row(self, row: int) -> str | None:
        item = self.table.item(row, 0)
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _select_task(self, task_path: str | None) -> None:
        if not task_path:
            return
        for row in range(self.table.rowCount()):
            if self._task_path_at_row(row) == task_path:
                self.table.selectRow(row)
                return

    def _on_table_double_click(self, item: QTableWidgetItem) -> None:
        task_path = self._task_path_at_row(item.row())
        if task_path:
            self._open_task_detail(task_path)

    def _delete_selected_task(self) -> None:
        """删除选中的一个任务：警告确认后直接删掉整个任务文件夹。"""
        if self.worker.is_running():
            QMessageBox.information(
                self, "任务正在运行", "还有任务在处理，完成或取消后才能删除。"
            )
            return
        if self._preview_thread is not None and self._preview_thread.isRunning():
            QMessageBox.information(self, "正在生成预览", "等预览生成完再删除任务。")
            return
        if self._merge_thread is not None and self._merge_thread.isRunning():
            QMessageBox.information(self, "正在合成", "等合成完成再删除任务。")
            return

        path = self._selected_task_path()
        if not path:
            QMessageBox.information(self, "没有选中任务", "先在列表里选中一个任务。")
            return
        work = Path(path).parent
        if not work.is_dir():
            return

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("删除任务")
        box.setText("确定删除这个任务文件夹吗？")
        box.setInformativeText(
            f"{work}\n\n"
            "task.json、日志、阶段产物和成片都会一起永久删除，无法恢复。"
        )
        delete_button = box.addButton("删除", QMessageBox.ButtonRole.DestructiveRole)
        cancel_button = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel_button)
        box.setEscapeButton(cancel_button)
        box.exec()
        if box.clickedButton() is not delete_button:
            return

        # 先释放可能占用任务目录里视频的播放器。
        self._stop_segment_player()
        try:
            shutil.rmtree(work)
        except OSError as exc:
            QMessageBox.warning(self, "删除失败", f"{work}\n\n{exc}")
            return

        key = _task_key(path)
        self._task_by_path.pop(key, None)
        if self._current_task_path == key:
            self._current_task_path = None
            self._current_work = None
        if self._detail_task_path == key:
            self._detail_task_path = None
        if self._edit_task_path and _task_key(self._edit_task_path) == key:
            self._exit_edit_mode()
            self._clear_video()
            self._show_task_landing()

        self.tasks_stack.setCurrentIndex(0)
        self._fill_task_table()
        self._update_actions()
        if not self._task_by_path:
            self._set_footer_status("就绪")

    def _open_selected_work_dir(self) -> None:
        if self._detail_task_path is not None:
            self._open_detail_work_dir()
            return
        target = self._current_work
        task_path = self._selected_task_path()
        if task_path:
            target = Path(task_path).parent
        if target is None or not target.exists():
            target = Path(self._out_root()) if self._out_root() else None
        if target is None or not target.exists():
            QMessageBox.information(self, "还没有输出", "还没有生成任何结果。")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _open_output(self) -> None:
        self._open_selected_work_dir()
