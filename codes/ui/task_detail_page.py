# codes/ui/task_detail_page.py
# 任务详情页：阶段表、运行日志、产物查看/删除、阶段可视化、继续与编辑任务。

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.pipeline.config import PipelineConfig
from codes.pipeline.export_dataset import (
    ACTION_ZH,
    RECOMMENDED_RATIOS,
    dataset_counts,
    dataset_dir,
    players_export_dir,
)
from codes.ui.common import (
    PREVIEW_STAGES,
    STAGE_STATUS_COLORS,
    STATUS_COLORS,
    _annotated_path,
    _detail_meta_text,
    _path_size_text,
    _read_task_log,
    _stage_artifacts,
    _stages_for_task,
    _task_log_path,
    _task_stem,
)
from codes.ui.players_editor import PlayersEditorDialog
from codes.ui.widgets import (
    _DoubleClickFilter,
    _ExportThread,
    _ImageView,
    _PreviewThread,
)


class TaskDetailPageMixin:
    def _build_task_detail_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        header = QHBoxLayout()
        self.detail_back_btn = QPushButton("← 返回任务列表")
        self.detail_back_btn.clicked.connect(self._back_to_task_list)
        header.addWidget(self.detail_back_btn)
        self.detail_title = QLabel("任务详情")
        self.detail_title.setStyleSheet("font-size:18px; font-weight:bold;")
        header.addWidget(self.detail_title, 1)
        self.detail_start_btn = QPushButton("开始任务")
        self.detail_start_btn.setToolTip("继续这个未完成的任务；已完成阶段会复用。")
        self.detail_start_btn.clicked.connect(self._resume_task)
        header.addWidget(self.detail_start_btn)
        self.detail_edit_btn = QPushButton("编辑任务")
        self.detail_edit_btn.setToolTip("载入这个任务的选区和参数，在任务页修改后重新开始；视频地址不可改。")
        self.detail_edit_btn.clicked.connect(self._edit_task)
        header.addWidget(self.detail_edit_btn)
        self.detail_cancel_btn = QPushButton("取消任务")
        self.detail_cancel_btn.clicked.connect(self._cancel_run)
        header.addWidget(self.detail_cancel_btn)
        layout.addLayout(header)

        self.detail_meta = QLabel("")
        self.detail_meta.setStyleSheet("color:#6e7781;")
        self.detail_meta.setWordWrap(True)
        layout.addWidget(self.detail_meta)

        splitter = QSplitter(Qt.Orientation.Vertical)

        stages_box = QWidget()
        stages_layout = QVBoxLayout(stages_box)
        stages_layout.setContentsMargins(0, 0, 0, 0)
        stages_layout.setSpacing(6)
        stages_header = QHBoxLayout()
        stages_title = QLabel("处理阶段")
        stages_title.setStyleSheet("font-weight:bold;")
        stages_header.addWidget(stages_title)
        stages_header.addStretch(1)
        self.detail_dir_btn = QPushButton("打开目录")
        self.detail_dir_btn.clicked.connect(self._open_detail_work_dir)
        stages_header.addWidget(self.detail_dir_btn)
        self.detail_config_btn = QPushButton("查看配置")
        self.detail_config_btn.clicked.connect(lambda: self._show_task_config(self._detail_task_path))
        stages_header.addWidget(self.detail_config_btn)
        stages_layout.addLayout(stages_header)
        self.stage_table = QTableWidget(0, 4)
        self.stage_table.setHorizontalHeaderLabels(["阶段", "状态", "耗时", "产物"])
        self.stage_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.stage_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stage_table.verticalHeader().setVisible(False)
        stage_header = self.stage_table.horizontalHeader()
        stage_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        stage_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        stage_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        stage_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.stage_table.itemDoubleClicked.connect(self._on_stage_double_click)
        stages_layout.addWidget(self.stage_table, 1)
        hint = QLabel(
            "双击阶段：人物检测 / 选区找人 / 动作分类会生成可视化图；"
            "回合分段进入分段编辑页；合成成片直接播放成片。"
        )
        hint.setStyleSheet("color:#8c959f; font-size:11px;")
        stages_layout.addWidget(hint)
        splitter.addWidget(stages_box)

        self.log_box = self._build_log_box()
        splitter.addWidget(self.log_box)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([350, 210])
        layout.addWidget(splitter, 1)

        result_row = QHBoxLayout()
        self.detail_result = QLineEdit()
        self.detail_result.setReadOnly(True)
        self.detail_result.setPlaceholderText("还没有生成成片")
        result_row.addWidget(self.detail_result, 1)
        self.detail_play_btn = QPushButton("播放成片")
        self.detail_play_btn.clicked.connect(lambda: self._open_path(self.detail_result.text()))
        self.detail_play_btn.setEnabled(False)
        result_row.addWidget(self.detail_play_btn)
        self.detail_annotated_btn = QPushButton("标注视频")
        self.detail_annotated_btn.setToolTip("带人物框、选区（4~6 点）、动作标签和帧状态的视频")
        self.detail_annotated_btn.clicked.connect(self._open_annotated)
        self.detail_annotated_btn.setEnabled(False)
        result_row.addWidget(self.detail_annotated_btn)
        self.detail_players_export_btn = QPushButton("导出数据集")
        self.detail_players_export_btn.setToolTip(
            "读取动作分类结果，把每帧每名运动员裁剪后导出到 <视频名>_dataset 文件夹，\n"
            "同时生成 labels.json；文件名带视频名防重名，bbox 左右扩 20%、上下扩 10%"
        )
        self.detail_players_export_btn.clicked.connect(self._export_players)
        self.detail_players_export_btn.setEnabled(False)
        result_row.addWidget(self.detail_players_export_btn)
        self.detail_players_edit_btn = QPushButton("编辑数据集")
        self.detail_players_edit_btn.setToolTip("逐张检查裁剪图，修改动作分类或删除图片。")
        self.detail_players_edit_btn.clicked.connect(self._edit_players)
        self.detail_players_edit_btn.hide()
        result_row.addWidget(self.detail_players_edit_btn)
        layout.addLayout(result_row)
        return page

    def _build_log_box(self) -> QWidget:
        box = QGroupBox("运行日志")
        layout = QVBoxLayout(box)

        row = QHBoxLayout()
        self.log_path_label = QLabel("")
        self.log_path_label.setStyleSheet("color:#8c959f; font-size:11px;")
        row.addWidget(self.log_path_label, 1)
        clear_btn = QPushButton("清空日志")
        clear_btn.setToolTip("清空这个任务的日志文件内容。")
        clear_btn.clicked.connect(self._clear_log)
        row.addWidget(clear_btn)
        layout.addLayout(row)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 9))
        self.log.setPlaceholderText("任务开始后，日志会直接写入这个任务的日志文件并显示在这里。")
        layout.addWidget(self.log, 1)
        return box

    def _edit_task(self) -> None:
        if self.worker.is_running() or self._detail_task_path is None:
            return
        task_path = self._detail_task_path
        task = self._task_by_path.get(task_path)
        if task is None:
            return
        video_path = str((task.get("video") or {}).get("path", ""))
        if not video_path or not Path(video_path).is_file():
            QMessageBox.warning(self, "视频不存在", f"找不到任务对应的视频：\n{video_path}")
            return
        self._load_task_into_editor(task_path, task)

    def _resume_task(self) -> None:
        if self.worker.is_running() or self._detail_task_path is None:
            return
        task = self._task_by_path.get(self._detail_task_path)
        if task is None:
            return

        # 和配置页的「开始任务」一致：先体检环境，缺 ffmpeg/模型就拦下来。
        self._refresh_env()
        if not self._env_ok:
            QMessageBox.warning(self, "环境检查未通过", "\n".join(self._env["problems"]))
            return

        video_path = str((task.get("video") or {}).get("path", ""))
        if not video_path or not Path(video_path).is_file():
            QMessageBox.warning(self, "视频不存在", f"找不到任务对应的视频：\n{video_path}")
            return

        cfg = PipelineConfig.from_dict(task.get("config") or {})
        self._apply_global_models(cfg)
        cfg.video_path = video_path
        cfg.work_dir = str(Path(self._detail_task_path).parent)
        roi = task.get("roi") or cfg.roi
        if roi:
            cfg.roi = [list(point) for point in roi]

        problems = cfg.validate()
        if problems:
            QMessageBox.warning(self, "无法继续任务", "\n".join(problems))
            return

        # 取消 / 失败 / 中断时，正在跑的那个阶段可能留下了半成品；
        # 先清掉这些不可信的产物，避免被「有文件就复用」的逻辑误用。
        retry = self._clean_unfinished_stages(cfg, task)

        self.tasks_stack.setCurrentIndex(1)
        self._launch_task(cfg, task, go_list=False)
        if retry:
            self._append_log("继续任务，重跑阶段: " + "、".join(retry))

    def _open_task_detail(self, task_path: str) -> None:
        self._detail_task_path = task_path
        self.tasks_stack.setCurrentIndex(1)
        task = self._task_by_path.get(task_path)
        if task is not None:
            self._render_detail(task)
            self._update_actions()

    def _back_to_task_list(self) -> None:
        self._detail_task_path = None
        self.tasks_stack.setCurrentIndex(0)
        self._refresh_task_table()
        self._update_actions()

    def _render_detail(self, task: dict) -> None:
        task_path = self._detail_task_path
        if task_path is None:
            return
        work = Path(task_path).parent
        video = task.get("video") or {}
        title = str(video.get("name") or Path(str(video.get("path", ""))).name or "任务详情")
        self.detail_title.setText(title)
        self.detail_meta.setText(_detail_meta_text(task))
        status = str(task.get("status") or "")
        # 底部状态栏是唯一的状态显示；任务正在跑时由阶段/进度事件接管，别覆盖。
        if not (task_path == self._current_task_path and self.worker.is_running()):
            self._set_footer_status(self._task_status_text(task), STATUS_COLORS.get(status))

        result = task.get("result") or {}
        output = result.get("output")
        self.detail_result.setText(str(output) if output else "")
        self.detail_play_btn.setEnabled(bool(output and Path(str(output)).is_file()))
        self.detail_annotated_btn.setEnabled(bool(_annotated_path(task, work)))
        self._render_stages(task, work)
        self._render_log(task_path, work)
        self._refresh_export_buttons()

    def _refresh_detail_live(self, task: dict) -> None:
        if self._detail_task_path is None or self._detail_task_path != self._current_task_path:
            return
        video = task.get("video") or {}
        self.detail_title.setText(str(video.get("name") or "任务详情"))
        self.detail_meta.setText(_detail_meta_text(task))
        status = str(task.get("status") or "")
        if not self.worker.is_running():
            self._set_footer_status(self._task_status_text(task), STATUS_COLORS.get(status))
        result = task.get("result") or {}
        output = result.get("output")
        self.detail_result.setText(str(output) if output else "")
        self.detail_play_btn.setEnabled(bool(output and Path(str(output)).is_file()))
        work = Path(self._detail_task_path).parent
        self.detail_annotated_btn.setEnabled(bool(_annotated_path(task, work)))
        self._render_stages(task, work)
        self._refresh_export_buttons()

    def _render_stages(self, task: dict, work: Path) -> None:
        stages = _stages_for_task(task, work)
        self.stage_table.blockSignals(True)
        try:
            self.stage_table.setRowCount(0)
            for row, stage in enumerate(stages):
                self.stage_table.insertRow(row)
                label_item = QTableWidgetItem(str(stage.get("label", stage.get("key", ""))))
                label_item.setData(Qt.ItemDataRole.UserRole, stage.get("key"))
                self.stage_table.setItem(row, 0, label_item)

                status = str(stage.get("status") or "等待中")
                status_item = QTableWidgetItem(status)
                color = STAGE_STATUS_COLORS.get(status)
                if color:
                    status_item.setForeground(QColor(color))
                self.stage_table.setItem(row, 1, status_item)

                elapsed = stage.get("elapsed")
                elapsed_item = QTableWidgetItem(f"{elapsed} 秒" if elapsed is not None else "")
                self.stage_table.setItem(row, 2, elapsed_item)

                artifacts = _stage_artifacts(work, _task_stem(task), stage.get("key"), task.get("config") or {})
                cell = self._build_artifact_cell(
                    stage.get("key"),
                    artifacts,
                    on_open=lambda r=row: self._open_stage_row(r),
                )
                self.stage_table.setCellWidget(row, 3, cell)
                self.stage_table.setRowHeight(row, max(28, min(cell.sizeHint().height() + 4, 116)))
        finally:
            self.stage_table.blockSignals(False)

    def _build_artifact_cell(self, key, artifacts: list[Path], on_open=None) -> QWidget:
        """产物单元格：每个产物一行（文件名 + 大小 + 删除按钮），多了就滚动显示。"""
        if key == "segments" and artifacts:
            # 回合分段不逐个列文件，只显示分段目录本身；具体分段去「分段编辑」看。
            artifacts = [artifacts[0].parent]
        cell = QWidget()
        outer = QVBoxLayout(cell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        if not artifacts:
            placeholder = QLabel("-")
            placeholder.setStyleSheet("color:#8c959f;")
            layout.addWidget(placeholder)
            outer.addWidget(content)
            return cell
        for path in artifacts:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            name = QLabel(path.name + ("/" if path.is_dir() else ""))
            name.setToolTip(str(path))
            name.setStyleSheet("font-size:11px;")
            size = QLabel(_path_size_text(path))
            size.setStyleSheet("color:#8c959f; font-size:11px;")
            size.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            size.setMinimumWidth(66)
            delete_btn = QPushButton("×")
            delete_btn.setFixedSize(18, 18)
            delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            delete_btn.setToolTip(f"删除这个产物：\n{path}")
            delete_btn.setStyleSheet(
                "QPushButton{border:none; color:#cf222e; font-weight:bold;}"
                "QPushButton:hover{background:#ffebe9; border-radius:9px;}"
            )
            delete_btn.clicked.connect(lambda _=False, p=path, k=key: self._delete_artifact(p, k))
            row.addWidget(name, 1)
            row.addWidget(size)
            row.addWidget(delete_btn)
            layout.addLayout(row)

        # 分段多的时候行数会很长，这里换成固定高度的滚动区，避免把阶段表撑爆。
        if len(artifacts) > 3:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setMaximumHeight(104)
            scroll.setWidget(content)
            outer.addWidget(scroll)
        else:
            outer.addWidget(content)

        if on_open is not None:
            # 单元格里的控件不会把双击冒泡给表格，这里统一装一个转发器；
            # 删除按钮上的双击仍然只走按钮自己的逻辑。
            forwarder = _DoubleClickFilter(on_open, cell)
            for widget in (cell, content, *content.findChildren(QWidget)):
                if not isinstance(widget, QPushButton):
                    widget.installEventFilter(forwarder)
        return cell

    def _delete_artifact(self, path: Path, key) -> None:
        if not path.exists():
            self._refresh_detail_if_open()
            return
        was_dir = path.is_dir()
        if was_dir:
            answer = QMessageBox.question(
                self, "删除产物", f"删除整个目录？\n{path}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                path.unlink()
            except OSError as exc:
                QMessageBox.warning(self, "删除失败", f"{path}\n{exc}")
                return
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is not None:
            # 删单个分段只是让成片过期，不该让「回合分段」重跑（否则删掉的分段会被重新生成）。
            if key == "segments" and was_dir:
                keys = {"segments", "merge"}
            elif key in ("segments", "merge"):
                keys = {"merge"}
            else:
                keys = {key}
            for stage in task.get("stages") or []:
                if stage.get("key") in keys:
                    stage["status"] = "等待中"
                    stage["elapsed"] = None
            task_store.save_task(Path(self._detail_task_path).parent, task)
            self._render_detail(task)

    def _refresh_detail_if_open(self) -> None:
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is not None:
            self._render_detail(task)

    def _render_log(self, task_path: str, work: Path) -> None:
        text = _read_task_log(work)
        self.log_path_label.setText(f"日志文件：{_task_log_path(work)}")
        self.log.setPlainText(text)
        scrollbar = self.log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_stage_double_click(self, item: QTableWidgetItem) -> None:
        self._open_stage_row(item.row())

    def _open_stage_row(self, row: int) -> None:
        key_item = self.stage_table.item(row, 0)
        if key_item is None or self._detail_task_path is None:
            return
        task = self._task_by_path.get(self._detail_task_path)
        if task is None:
            return
        key = key_item.data(Qt.ItemDataRole.UserRole)
        work = Path(self._detail_task_path).parent
        cfg = task.get("config") or {}
        stem = _task_stem(task)

        if key in PREVIEW_STAGES:
            status_item = self.stage_table.item(row, 1)
            if status_item is not None and status_item.text() == "运行中":
                QMessageBox.information(self, "阶段还在运行", "等这个阶段完成后再查看可视化。")
                return
            if self._preview_thread is not None:
                QMessageBox.information(self, "正在生成预览", "上一个阶段的可视化还在生成，请稍候。")
                return
            roi = task.get("roi") or cfg.get("roi") or []
            self._start_stage_preview(key_item.text(), work, stem, key, roi)
            return

        if key in ("segments", "merge"):
            status_item = self.stage_table.item(row, 1)
            if status_item is not None and status_item.text() == "运行中":
                QMessageBox.information(self, "阶段还在运行", "等这个阶段完成后再查看。")
                return
        if key == "segments":
            self._open_segment_editor()
            return
        if key == "merge":
            merged = work / f"{stem}_cliped.mp4"
            if merged.is_file():
                self._open_path(str(merged))
            else:
                QMessageBox.information(self, "还没有成片", "「合成成片」阶段还没有产物。")
            return

        paths = _stage_artifacts(work, stem, key, cfg)
        self._show_artifacts(key_item.text(), paths)

    def _start_stage_preview(self, label: str, work: Path, stem: str,
                             key: str, roi: list) -> None:
        thread = _PreviewThread(work, stem, key, roi, self)
        self._preview_thread = thread
        self.setCursor(Qt.CursorShape.WaitCursor)
        queued = Qt.ConnectionType.QueuedConnection
        thread.ready.connect(lambda folder: self._preview_ready(label, folder), queued)
        thread.failed.connect(lambda message: self._preview_failed(message), queued)
        thread.finished.connect(lambda: self._preview_finished(thread), queued)
        thread.start()

    def _preview_ready(self, label: str, folder: Path) -> None:
        self.unsetCursor()
        if not self._closing:
            self._show_image_preview(label, folder)

    def _preview_failed(self, message: str) -> None:
        self.unsetCursor()
        if not self._closing:
            QMessageBox.warning(self, "无法生成可视化", message)

    def _preview_finished(self, thread: _PreviewThread) -> None:
        if thread is self._preview_thread:
            self.unsetCursor()
            self._preview_thread = None
        thread.deleteLater()

    def _show_image_preview(self, label: str, folder: Path) -> None:
        images = sorted(Path(folder).glob("*.jpg"))
        if not images:
            QMessageBox.information(self, "没有预览图", f"阶段「{label}」还没有生成预览图。")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle(f"{label} 可视化（{len(images)} 张）")
        dialog.resize(1040, 680)
        layout = QVBoxLayout(dialog)

        view = _ImageView()
        layout.addWidget(view, 1)

        bar = QHBoxLayout()
        prev_btn = QPushButton("上一张")
        next_btn = QPushButton("下一张")
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, len(images) - 1)
        counter = QLabel()
        bar.addWidget(prev_btn)
        bar.addWidget(slider, 1)
        bar.addWidget(next_btn)
        bar.addWidget(counter)
        layout.addLayout(bar)

        state = {"index": 0}

        def show(index: int) -> None:
            index = max(0, min(int(index), len(images) - 1))
            state["index"] = index
            view.set_image(images[index])
            if slider.value() != index:
                slider.blockSignals(True)
                slider.setValue(index)
                slider.blockSignals(False)
            counter.setText(f"{index + 1}/{len(images)}  {images[index].name}")

        slider.valueChanged.connect(show)
        prev_btn.clicked.connect(lambda: show(state["index"] - 1))
        next_btn.clicked.connect(lambda: show(state["index"] + 1))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        show(0)
        dialog.exec()

    def _show_artifacts(self, label: str, paths: list[Path]) -> None:
        paths = [path for path in paths if path.exists()]
        if not paths:
            QMessageBox.information(self, "还没有产物", f"阶段「{label}」还没有生成产物。")
            return
        if len(paths) == 1:
            self._open_path(str(paths[0]))
            return

        dialog = QDialog(self)
        dialog.setWindowTitle(f"{label} 产物")
        dialog.resize(720, 420)
        layout = QVBoxLayout(dialog)
        listing = QListWidget()
        for path in paths:
            item = QListWidgetItem(str(path))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            listing.addItem(item)
        listing.itemDoubleClicked.connect(
            lambda item: self._open_path(item.data(Qt.ItemDataRole.UserRole))
        )
        layout.addWidget(listing, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _show_task_config(self, task_path: str | None = None) -> None:
        path = task_path or self._detail_task_path or self._selected_task_path()
        if not path:
            return
        task = self._task_by_path.get(path)
        if task is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"任务配置 - {Path(path).name}")
        dialog.resize(760, 640)
        layout = QVBoxLayout(dialog)

        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setFont(QFont("Consolas", 9))
        text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        text.setPlainText(json.dumps(task, ensure_ascii=False, indent=2))
        layout.addWidget(text, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _open_annotated(self) -> None:
        if self._detail_task_path is None:
            return
        task = self._task_by_path.get(self._detail_task_path)
        if task is None:
            return
        path = _annotated_path(task, Path(self._detail_task_path).parent)
        if not path:
            QMessageBox.information(
                self, "还没有标注视频",
                "勾选「生成标注视频」并完成任务后才有这个产物。",
            )
            return
        self._open_path(path)

    def _open_detail_work_dir(self) -> None:
        if self._detail_task_path is None:
            return
        work = Path(self._detail_task_path).parent
        if work.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(work)))

    def _refresh_export_buttons(self) -> None:
        if not hasattr(self, "detail_players_export_btn"):
            return
        blocked = self.worker.is_running() or self._export_thread is not None
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is None:
            self.detail_players_export_btn.setEnabled(False)
            self.detail_players_export_btn.show()
            self.detail_players_edit_btn.hide()
            return

        work = Path(self._detail_task_path).parent
        stem = _task_stem(task)
        export_dir = players_export_dir(work, stem)
        if export_dir is not None:
            self.detail_players_export_btn.hide()
            self.detail_players_edit_btn.show()
            self.detail_players_edit_btn.setEnabled(not blocked)
            return

        self.detail_players_edit_btn.hide()
        self.detail_players_export_btn.show()
        frames = bool(_stage_artifacts(work, stem, "frames", task.get("config") or {}))
        action_ok = (work / f"{stem}_3_classify_action.json").is_file()
        dataset_exists = dataset_dir(work, stem).exists()
        self.detail_players_export_btn.setEnabled(
            not blocked and frames and action_ok and not dataset_exists
        )
        if blocked:
            tip = "等任务运行/导出完成后再操作。"
        elif dataset_exists:
            tip = "数据集文件夹已存在，只能导出一次；如需重新导出请先删除该文件夹。"
        elif not frames:
            tip = "还没有抽帧结果，先完成「抽帧」阶段。"
        elif not action_ok:
            tip = "还没有动作分类结果，先完成「动作分类」阶段。"
        else:
            tip = (
                "读取动作分类结果，把每帧每名运动员裁剪后导出到 <视频名>_dataset 文件夹，\n"
                "同时生成 labels.json；文件名带视频名防重名，bbox 左右扩 20%、上下扩 10%"
            )
        self.detail_players_export_btn.setToolTip(tip)

    def _export_players(self) -> None:
        if self._detail_task_path is None:
            return
        if self.worker.is_running():
            QMessageBox.information(self, "任务正在运行", "等任务完成后再导出。")
            return
        if self._export_thread is not None:
            QMessageBox.information(self, "正在导出", "正在导出数据集，请稍候。")
            return
        task = self._task_by_path.get(self._detail_task_path)
        if task is None:
            return
        work = Path(self._detail_task_path).parent
        stem = _task_stem(task)
        if dataset_dir(work, stem).exists():
            QMessageBox.information(
                self, "导出数据集",
                "数据集文件夹已存在，只能导出一次。\n如需重新导出，请先删除该文件夹。",
            )
            return
        frames = _stage_artifacts(work, stem, "frames", task.get("config") or {})
        if not frames:
            QMessageBox.information(self, "导出数据集", "还没有抽帧结果，先完成「抽帧」阶段。")
            return
        action_source = work / f"{stem}_3_classify_action.json"
        if not action_source.is_file():
            QMessageBox.information(
                self, "导出数据集", "还没有动作分类结果，先完成「动作分类」阶段。"
            )
            return

        thread = _ExportThread(work, stem, self)
        self._export_thread = thread
        self._refresh_export_buttons()
        self._set_footer_status(
            "正在导出数据集…", STATUS_COLORS.get(task_store.STATUS_RUNNING)
        )
        queued = Qt.ConnectionType.QueuedConnection
        thread.progress.connect(self._export_progress, queued)
        thread.done.connect(lambda result: self._export_done(result), queued)
        thread.failed.connect(lambda message: self._export_failed(message), queued)
        thread.finished.connect(lambda: self._export_finished(thread), queued)
        thread.start()

    def _export_progress(self, current: int, total: int) -> None:
        if self.worker.is_running():
            return
        self._set_footer_status(
            f"正在导出数据集… {current}/{total}",
            STATUS_COLORS.get(task_store.STATUS_RUNNING),
        )

    def _restore_detail_footer(self) -> None:
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is not None and not self.worker.is_running():
            status = str(task.get("status") or "")
            self._set_footer_status(self._task_status_text(task), STATUS_COLORS.get(status))

    def _export_done(self, result: dict) -> None:
        self._restore_detail_footer()
        if result.get("cancelled"):
            return
        out_dir = Path(result["out_dir"])
        saved = int(result.get("saved") or 0)
        skipped = []
        if result.get("skipped_no_image"):
            skipped.append(f"读取不到帧图片 {result['skipped_no_image']} 个")
        if result.get("skipped_bad_box"):
            skipped.append(f"bbox 无效 {result['skipped_bad_box']} 个")
        if result.get("skipped_write"):
            skipped.append(f"写入失败 {result['skipped_write']} 个")
        text = f"已导出 {saved} 张裁剪图并生成 labels.json：\n{out_dir}"
        if skipped:
            text += "\n\n跳过：" + "，".join(skipped)

        box = QMessageBox(self)
        box.setWindowTitle("导出数据集完成")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(text)
        open_btn = box.addButton("打开文件夹", QMessageBox.ButtonRole.AcceptRole)
        edit_btn = box.addButton("开始编辑", QMessageBox.ButtonRole.ActionRole)
        box.addButton("关闭", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is open_btn and out_dir.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))
        elif clicked is edit_btn:
            self._edit_players()

    def _export_failed(self, message: str) -> None:
        self._restore_detail_footer()
        QMessageBox.warning(self, "导出失败", message)

    def _export_finished(self, thread: _ExportThread) -> None:
        if thread is self._export_thread:
            self._export_thread = None
        self._refresh_export_buttons()
        thread.deleteLater()

    def _edit_players(self) -> None:
        if self._detail_task_path is None:
            return
        work = Path(self._detail_task_path).parent
        task = self._task_by_path.get(self._detail_task_path)
        if task is None:
            return
        stem = _task_stem(task)
        export_dir = players_export_dir(work, stem)
        if export_dir is None:
            QMessageBox.information(self, "还没有导出结果", "先点「导出数据集」。")
            return
        dialog = PlayersEditorDialog(export_dir, self)
        if dialog.is_empty():
            dialog.deleteLater()
            self._show_dataset_summary(export_dir)
            return
        dialog.exec()
        self._refresh_export_buttons()

    def _show_dataset_summary(self, export_dir: Path) -> None:
        """所有图片都已归类时，展示各类数量、实际比例与推荐比例。"""
        counts = dataset_counts(export_dir)
        total = sum(counts.values())
        if total <= 0:
            QMessageBox.information(
                self, "数据集是空的", f"数据集文件夹里还没有图片：\n{export_dir}"
            )
            return

        severe_gap = 0.05  # 与推荐比例相差 5 个百分点及以上视为严重不符合
        dialog = QDialog(self)
        dialog.setWindowTitle("数据集已全部分类")
        dialog.resize(680, 460)
        layout = QVBoxLayout(dialog)

        tip = QLabel(
            f"共 {total} 张；实际比例与推荐比例相差 {severe_gap:.0%} 及以上时标红。"
        )
        layout.addWidget(tip)

        table = QTableWidget(len(counts) + 1, 4, dialog)
        table.setHorizontalHeaderLabels(["分类", "数量", "实际比例", "推荐比例"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
            header_item = table.horizontalHeaderItem(column)
            if header_item is not None:
                header_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )

        red = QColor("#cf222e")
        for row, (action, count) in enumerate(counts.items()):
            ratio = count / total
            recommended = RECOMMENDED_RATIOS.get(action, 0.0)
            severe = abs(ratio - recommended) >= severe_gap
            values = [
                f"{ACTION_ZH.get(action, action)}（{action}）",
                str(count),
                f"{ratio:.1%}",
                f"{recommended:.0%}",
            ]
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column > 0:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                if severe and column == 2:
                    item.setForeground(red)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                table.setItem(row, column, item)

        total_row = len(counts)
        for column, text in enumerate(["合计", str(total), "100%", ""]):
            item = QTableWidgetItem(text)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            if column > 0:
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            table.setItem(total_row, column, item)
        layout.addWidget(table, 1)

        buttons = QDialogButtonBox(dialog)
        open_btn = buttons.addButton("打开目录", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("关闭", QDialogButtonBox.ButtonRole.RejectRole)
        open_btn.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(export_dir))
        ))
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()
        dialog.deleteLater()
