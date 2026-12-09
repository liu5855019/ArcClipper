# codes/ui/tasks_page.py
# 任务页：任务列表、任务详情、运行事件处理、日志与产物展示。

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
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
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.pipeline.clip import delete_segment, segment_duration, segment_span
from codes.pipeline.config import PipelineConfig
from codes.ui.common import (
    PREVIEW_STAGES,
    STAGE_SPECS,
    STAGE_STATUS_COLORS,
    STATUS_COLORS,
    _annotated_path,
    _default_stage_list,
    _detail_meta_text,
    _detail_stage_text,
    _fmt_duration,
    _page_header,
    _path_size_text,
    _read_task_log,
    _segment_files,
    _stage_artifacts,
    _stages_for_task,
    _status_text,
    _task_key,
    _task_log_path,
    _task_stem,
)
from codes.ui.widgets import _ImageView, _MergeThread, _PreviewThread


class TasksPageMixin:
    # ------------------------------------------------------------------
    def _build_tasks_page(self) -> QWidget:
        self.tasks_stack = QStackedWidget()
        self.tasks_stack.addWidget(self._build_task_list_page())
        self.tasks_stack.addWidget(self._build_task_detail_page())
        self.tasks_stack.addWidget(self._build_segment_editor_page())
        return self.tasks_stack

    def _build_task_list_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(_page_header(
            "任务列表",
            "一个视频一条任务。双击任务进入详情，查看处理阶段、日志和产物。",
        ))

        toolbar = QHBoxLayout()
        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.clicked.connect(self._refresh_tasks)
        self.remove_btn = QPushButton("从列表移除")
        self.remove_btn.clicked.connect(self._remove_selected_tasks)
        self.clear_btn = QPushButton("清空列表")
        self.clear_btn.clicked.connect(self._clear_tasks)
        toolbar.addWidget(self.refresh_btn)
        toolbar.addWidget(self.remove_btn)
        toolbar.addWidget(self.clear_btn)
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
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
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
        self.detail_status = QLabel("")
        self.detail_status.setStyleSheet("font-weight:bold;")
        header.addWidget(self.detail_status)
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

        self.detail_stage = QLabel("")
        self.detail_stage.setStyleSheet("color:#0969da;")
        self.detail_stage.setWordWrap(True)
        layout.addWidget(self.detail_stage)

        self.detail_progress = QProgressBar()
        self.detail_progress.setRange(0, 100)
        self.detail_progress.setValue(0)
        self.detail_progress.setTextVisible(True)
        layout.addWidget(self.detail_progress)

        splitter = QSplitter(Qt.Orientation.Vertical)

        stages_box = QGroupBox("处理阶段")
        stages_layout = QVBoxLayout(stages_box)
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
        splitter.setSizes([420, 140])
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
        self.detail_dir_btn = QPushButton("打开目录")
        self.detail_dir_btn.clicked.connect(self._open_detail_work_dir)
        result_row.addWidget(self.detail_dir_btn)
        self.detail_config_btn = QPushButton("查看配置")
        self.detail_config_btn.clicked.connect(lambda: self._show_task_config(self._detail_task_path))
        result_row.addWidget(self.detail_config_btn)
        layout.addLayout(result_row)
        return page

    def _build_segment_editor_page(self) -> QWidget:
        """分段编辑页：上面播放当前分段，下面横排列出所有分段。"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        header = QHBoxLayout()
        self.segment_back_btn = QPushButton("← 返回任务详情")
        self.segment_back_btn.clicked.connect(self._close_segment_editor)
        header.addWidget(self.segment_back_btn)
        self.segment_title = QLabel("分段编辑")
        self.segment_title.setStyleSheet("font-size:18px; font-weight:bold;")
        header.addWidget(self.segment_title, 1)
        self.segment_merge_btn = QPushButton("重新合成")
        self.segment_merge_btn.setToolTip("按当前剩余的分段重新合成成片。")
        self.segment_merge_btn.clicked.connect(self._remerge_segments)
        header.addWidget(self.segment_merge_btn)
        self.segment_delete_btn = QPushButton("删除该分段")
        self.segment_delete_btn.setToolTip("删除当前选中的分段，成片需要点「重新合成」才会更新。")
        self.segment_delete_btn.clicked.connect(self._delete_selected_segment)
        self.segment_delete_btn.setEnabled(False)
        header.addWidget(self.segment_delete_btn)
        layout.addLayout(header)

        self.segment_player = QMediaPlayer(self)
        self.segment_audio = QAudioOutput(self)
        self.segment_player.setAudioOutput(self.segment_audio)
        self.segment_video = QVideoWidget()
        self.segment_video.setMinimumHeight(260)
        self.segment_player.setVideoOutput(self.segment_video)
        layout.addWidget(self.segment_video, 1)

        controls = QHBoxLayout()
        self.segment_play_btn = QPushButton("播放")
        self.segment_play_btn.clicked.connect(self._toggle_segment_play)
        controls.addWidget(self.segment_play_btn)
        self.segment_slider = QSlider(Qt.Orientation.Horizontal)
        self.segment_slider.setRange(0, 0)
        self.segment_slider.sliderMoved.connect(self._on_segment_slider_moved)
        controls.addWidget(self.segment_slider, 1)
        self.segment_time_label = QLabel("0:00.0 / 0:00.0")
        self.segment_time_label.setStyleSheet("color:#6e7781;")
        controls.addWidget(self.segment_time_label)
        layout.addLayout(controls)

        listing = QGroupBox("所有分段")
        listing_layout = QVBoxLayout(listing)
        self.segment_hint = QLabel("点击下面的分段即可在上方播放。")
        self.segment_hint.setStyleSheet("color:#8c959f; font-size:11px;")
        listing_layout.addWidget(self.segment_hint)
        self.segment_scroll = QScrollArea()
        self.segment_scroll.setWidgetResizable(True)
        self.segment_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.segment_scroll.setFixedHeight(96)
        self.segment_strip = QWidget()
        self.segment_strip_layout = QHBoxLayout(self.segment_strip)
        self.segment_strip_layout.setContentsMargins(2, 2, 2, 2)
        self.segment_strip_layout.setSpacing(6)
        self.segment_strip_layout.addStretch(1)
        self.segment_scroll.setWidget(self.segment_strip)
        listing_layout.addWidget(self.segment_scroll)
        layout.addWidget(listing)

        self._segment_paths: list[Path] = []
        self._segment_buttons: list[QPushButton] = []
        self._segment_work: Path | None = None
        self._segment_selected: Path | None = None
        self._merge_thread: _MergeThread | None = None

        self.segment_player.positionChanged.connect(self._on_segment_position)
        self.segment_player.durationChanged.connect(self._on_segment_duration)
        self.segment_player.playbackStateChanged.connect(self._on_segment_state)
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

    def _set_progress(self, value: int) -> None:
        value = max(0, min(int(value), 100))
        self.progress.setValue(value)
        task = self._current_task()
        if task is not None:
            task["progress"] = value
            self._refresh_row_status(task)
        if self._detail_task_path is not None and self._detail_task_path == self._current_task_path:
            self.detail_progress.setValue(value)

    def _set_busy(self, active: bool) -> None:
        """没有细分进度的阶段用忙碌态，避免界面看起来卡死。"""
        value = 0 if active else 100
        for bar in (self.progress, self.detail_progress):
            bar.setRange(0, value)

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

    def _launch_task(self, cfg: PipelineConfig, task: dict, *, go_list: bool) -> None:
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
        task["stage"] = ""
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
        self._set_busy(False)
        self._set_progress(0)

        video = task.get("video") or {}
        name = str(video.get("name") or Path(str(cfg.video_path)).name or "任务")
        self.task_label.setText(f"处理中: {name}")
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
        self.detail_status.setText("运行中")
        self.detail_stage.setText("正在启动…")
        self.detail_progress.setValue(0)
        self._launch_task(cfg, task, go_list=False)
        if retry:
            self._append_log("继续任务，重跑阶段: " + "、".join(retry))

    def _cancel_run(self) -> None:
        if not self.worker.is_running():
            return
        self._cancel_all = True
        self._append_log("正在取消…")
        if self._detail_task_path == self._current_task_path:
            self.detail_stage.setText("正在取消…")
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

    # ==================================================================
    # 子进程事件
    # ==================================================================
    def _on_event(self, event: dict) -> None:
        kind = event.get("type")
        task = self._current_task()
        if kind == "run_start":
            self._stages = event.get("stages") or []
            self._stage_index = {item["key"]: i for i, item in enumerate(self._stages)}
            if task is not None:
                task["stages"] = [
                    {"key": item.get("key", ""), "label": item.get("label", ""),
                     "status": "等待中", "elapsed": None, "message": ""}
                    for item in self._stages
                ]
                task["stage"] = "准备"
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
        task["stage"] = event.get("label", "")

    def _on_stage(self, event: dict) -> None:
        label = event.get("label", "")
        status = event.get("status")
        index = int(event.get("index", 0))
        total = int(event.get("total", 1)) or 1

        detail_open = (
            self._detail_task_path is not None
            and self._detail_task_path == self._current_task_path
        )
        if status == "start":
            self._set_progress(int(100 * index / total))
            self._set_busy(True)
            self.task_label.setText(f"({index + 1}/{total}) {label}")
            if detail_open:
                self.detail_stage.setText(f"({index + 1}/{total}) {label}")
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
            self.task_label.setText(f"({index + 1}/{total}) {label}")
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
        self.task_label.setText(f"({index + 1}/{stages}) {label}  {current}/{total}")
        if self._detail_task_path == self._current_task_path:
            self.detail_stage.setText(f"({index + 1}/{stages}) {label}  {current}/{total}")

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
            task["stage"] = ""
            task["progress"] = 100 if done else 0
            self._save_current_task()

        if self._cancel_all:
            self._set_progress(0)
            self.task_label.setText("已取消")
        else:
            self.task_label.setText("就绪")
            if done:
                self._set_progress(100)

        self._cancel_all = False
        self._update_actions()
        self._refresh_task_table()
        if self._current_task_path:
            self._select_task(self._current_task_path)
        if task is not None:
            self._refresh_detail_live(task)

    # ==================================================================
    # 任务列表
    # ==================================================================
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
        self.detail_status.setText(str(task.get("status") or ""))
        color = STATUS_COLORS.get(str(task.get("status") or ""))
        self.detail_status.setStyleSheet(f"font-weight:bold; color:{color};" if color else "font-weight:bold;")
        stages = _stages_for_task(task, work)
        self.detail_stage.setText(_detail_stage_text(task, stages))

        if task_path == self._current_task_path and self.worker.is_running():
            self.detail_progress.setValue(self.progress.value())
        elif task.get("status") == task_store.STATUS_DONE:
            self.detail_progress.setValue(100)
        else:
            self.detail_progress.setValue(0)

        result = task.get("result") or {}
        output = result.get("output")
        self.detail_result.setText(str(output) if output else "")
        self.detail_play_btn.setEnabled(bool(output and Path(str(output)).is_file()))
        self.detail_annotated_btn.setEnabled(bool(_annotated_path(task, work)))
        self._render_stages(task, work)
        self._render_log(task_path, work)

    def _refresh_detail_live(self, task: dict) -> None:
        if self._detail_task_path is None or self._detail_task_path != self._current_task_path:
            return
        video = task.get("video") or {}
        self.detail_title.setText(str(video.get("name") or "任务详情"))
        self.detail_meta.setText(_detail_meta_text(task))
        status = str(task.get("status") or "")
        self.detail_status.setText(status)
        color = STATUS_COLORS.get(status)
        self.detail_status.setStyleSheet(f"font-weight:bold; color:{color};" if color else "font-weight:bold;")
        if self.worker.is_running():
            self.detail_progress.setValue(self.progress.value())
        elif status == task_store.STATUS_DONE:
            self.detail_progress.setValue(100)
        if not self.worker.is_running():
            self.detail_stage.setText(_detail_stage_text(task, _stages_for_task(task, Path(self._detail_task_path).parent)))
        result = task.get("result") or {}
        output = result.get("output")
        self.detail_result.setText(str(output) if output else "")
        self.detail_play_btn.setEnabled(bool(output and Path(str(output)).is_file()))
        work = Path(self._detail_task_path).parent
        self.detail_annotated_btn.setEnabled(bool(_annotated_path(task, work)))
        self._render_stages(task, work)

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
                cell = self._build_artifact_cell(stage.get("key"), artifacts)
                self.stage_table.setCellWidget(row, 3, cell)
                self.stage_table.setRowHeight(row, max(28, min(cell.sizeHint().height() + 4, 116)))
        finally:
            self.stage_table.blockSignals(False)

    def _build_artifact_cell(self, key, artifacts: list[Path]) -> QWidget:
        """产物单元格：每个产物一行（文件名 + 大小 + 删除按钮），多了就滚动显示。"""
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
            name = QLabel(path.name)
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
        row = item.row()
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

    # ==================================================================
    # 分段编辑
    # ==================================================================
    def _open_segment_editor(self) -> None:
        if self._detail_task_path is None:
            return
        task = self._task_by_path.get(self._detail_task_path)
        if task is None:
            return
        self._segment_work = Path(self._detail_task_path).parent
        self.segment_title.setText(f"分段编辑 - {_task_stem(task)}")
        self.segment_hint.setText("点击下面的分段即可在上方播放；删除后点「重新合成」更新成片。")
        self._load_segment_strip()
        self.tasks_stack.setCurrentIndex(2)
        self._update_actions()

    def _load_segment_strip(self) -> None:
        while self.segment_strip_layout.count():
            item = self.segment_strip_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._segment_buttons = []
        self._segment_paths = _segment_files(self._segment_work) if self._segment_work else []

        if not self._segment_paths:
            empty = QLabel("还没有分段文件，先跑完「回合分段」阶段。")
            empty.setStyleSheet("color:#8c959f;")
            self.segment_strip_layout.addWidget(empty)
            self.segment_strip_layout.addStretch(1)
            self._segment_selected = None
            self.segment_delete_btn.setEnabled(False)
            self.segment_merge_btn.setEnabled(False)
            self._stop_segment_player()
            return

        for index, path in enumerate(self._segment_paths):
            span = segment_span(path)
            text = f"{index + 1}."
            if span is not None:
                text += f" {_fmt_seconds(span[0])}"
            duration = segment_duration(path)
            if duration is not None:
                text += f" · {duration:.1f}s"
            button = QPushButton(text)
            button.setCheckable(True)
            button.setToolTip(str(path))
            button.setMinimumWidth(88)
            button.clicked.connect(lambda _=False, p=path: self._select_segment(p))
            self.segment_strip_layout.addWidget(button)
            self._segment_buttons.append(button)
        self.segment_strip_layout.addStretch(1)
        self.segment_merge_btn.setEnabled(True)
        self._select_segment(self._segment_paths[0], autoplay=False)

    def _select_segment(self, path: Path, autoplay: bool = True) -> None:
        self._segment_selected = Path(path)
        for button, candidate in zip(self._segment_buttons, self._segment_paths):
            button.setChecked(candidate == path)
        self.segment_delete_btn.setEnabled(path.is_file())
        if autoplay:
            self.segment_player.setSource(QUrl.fromLocalFile(str(path)))
            self.segment_player.play()

    def _toggle_segment_play(self) -> None:
        if not self.segment_player.source().toLocalFile():
            if self._segment_paths:
                self._select_segment(self._segment_paths[0])
            return
        if self.segment_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.segment_player.pause()
        else:
            self.segment_player.play()

    def _on_segment_slider_moved(self, value: int) -> None:
        self.segment_player.setPosition(int(value))

    def _on_segment_position(self, value: int) -> None:
        if not self.segment_slider.isSliderDown():
            self.segment_slider.setValue(int(value))
        self._update_segment_time()

    def _on_segment_duration(self, value: int) -> None:
        self.segment_slider.setRange(0, int(value))
        self._update_segment_time()

    def _on_segment_state(self, state) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.segment_play_btn.setText("暂停" if playing else "播放")

    def _update_segment_time(self) -> None:
        position = self.segment_player.position() / 1000.0
        duration = self.segment_player.duration() / 1000.0
        self.segment_time_label.setText(f"{_fmt_seconds(position)} / {_fmt_seconds(duration)}")

    def _stop_segment_player(self) -> None:
        self.segment_player.stop()
        self.segment_player.setSource(QUrl())
        self.segment_play_btn.setText("播放")
        self.segment_slider.setRange(0, 0)
        self._update_segment_time()

    def _close_segment_editor(self) -> None:
        self._stop_segment_player()
        self.tasks_stack.setCurrentIndex(1)
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is not None:
            self._render_detail(task)
        self._update_actions()

    def _delete_selected_segment(self) -> None:
        path = self._segment_selected
        if path is None or not path.is_file():
            return
        answer = QMessageBox.question(
            self, "删除分段", f"确定删除这个分段吗？\n{path.name}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if Path(self.segment_player.source().toLocalFile()) == path:
            self._stop_segment_player()
        if not delete_segment(path):
            QMessageBox.warning(self, "删除失败", f"删不掉这个分段：\n{path}")
            return
        self._mark_segment_stage_stale()
        self._load_segment_strip()
        self.segment_hint.setText("已删除分段，点「重新合成」把成片更新为剩余分段。")

    def _remerge_segments(self) -> None:
        if self._segment_work is None or self._detail_task_path is None or self._merge_thread is not None:
            return
        if not self._segment_paths:
            QMessageBox.information(self, "没有分段", "没有可合成的分段文件。")
            return
        task = self._task_by_path.get(self._detail_task_path) or {}
        merged = self._segment_work / f"{_task_stem(task)}_cliped.mp4"
        thread = _MergeThread(self._segment_work, merged, self)
        self._merge_thread = thread
        self.segment_merge_btn.setEnabled(False)
        self.segment_hint.setText("正在按剩余分段合成…")
        queued = Qt.ConnectionType.QueuedConnection
        thread.done.connect(lambda out: self._merge_done(out), queued)
        thread.failed.connect(lambda message: self._merge_failed(message), queued)
        thread.finished.connect(lambda: self._merge_finished(thread), queued)
        thread.start()

    def _merge_done(self, out_path: Path) -> None:
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is None:
            return
        result = dict(task.get("result") or {})
        result["output"] = str(out_path)
        task["result"] = result
        for stage in task.get("stages") or []:
            if stage.get("key") == "merge":
                stage["status"] = "已完成"
                stage["elapsed"] = None
                stage["message"] = "手动重新合成"
        work = Path(self._detail_task_path).parent
        task_store.save_task(work, task)
        self.segment_hint.setText(f"合成完成：{Path(out_path).name}")
        self._render_detail(task)

    def _merge_failed(self, message: str) -> None:
        self.segment_hint.setText("合成失败，详见日志。")
        QMessageBox.warning(self, "合成失败", message)

    def _merge_finished(self, thread: _MergeThread) -> None:
        if thread is self._merge_thread:
            self._merge_thread = None
            self.segment_merge_btn.setEnabled(bool(self._segment_paths))
        thread.deleteLater()

    def _mark_segment_stage_stale(self) -> None:
        """删掉分段后成片就过期了：只把「合成成片」标回等待中。

        「回合分段」阶段不重置——它的缓存签名不含分段列表，
        续跑时会直接复用（不会把用户删掉的分段又生成回来）。
        只有分段全删光时，它下次运行会因「产物不存在」自动重跑。
        """
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is None:
            return
        for stage in task.get("stages") or []:
            if stage.get("key") == "merge":
                stage["status"] = "等待中"
                stage["elapsed"] = None
        if not _segment_files(Path(self._detail_task_path).parent):
            for stage in task.get("stages") or []:
                if stage.get("key") == "segments":
                    stage["status"] = "等待中"
                    stage["elapsed"] = None
        task_store.save_task(Path(self._detail_task_path).parent, task)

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

    def _remove_selected_tasks(self) -> None:
        if self.worker.is_running():
            return
        rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            path = self._task_path_at_row(row)
            if path:
                self._task_by_path.pop(path, None)
                if path == self._current_task_path:
                    self._current_task_path = None
                if path == self._detail_task_path:
                    self._detail_task_path = None
                    self.tasks_stack.setCurrentIndex(0)
        self._fill_task_table()

    def _clear_tasks(self) -> None:
        if self.worker.is_running():
            return
        self._task_by_path.clear()
        self._current_task_path = None
        self._detail_task_path = None
        self.tasks_stack.setCurrentIndex(0)
        self._scanned_root = self._out_root()
        self._fill_task_table()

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

    # ==================================================================
    # 日志（每个任务一个 task.log，界面显示的就是文件内容）
    # ==================================================================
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


def _fmt_seconds(seconds) -> str:
    """秒数转 m:ss.s，用于分段列表和播放进度。"""
    try:
        value = max(float(seconds), 0.0)
    except (TypeError, ValueError):
        return "0:00.0"
    minutes, rest = divmod(value, 60)
    return f"{int(minutes)}:{rest:04.1f}"

