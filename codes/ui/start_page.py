# codes/ui/start_page.py
# 开始剪辑页：选视频 → 配置页（选区 + 参数）→ 开始任务（此时才落盘 task.json）。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.pipeline.config import (
    MAX_ROI_POINTS,
    MIN_ROI_POINTS,
    TASK_NAME,
    PipelineConfig,
    resolve_work_dir,
    validate_roi,
)
from codes.pipeline.selfcheck import probe_video
from codes.ui.common import (
    STEP_TITLES,
    VIDEO_EXTS,
    _default_roi,
    _default_roi_frame,
    _fmt_duration,
    _fmt_fps,
    _fmt_resolution,
    _fmt_size,
    _page_header,
    _task_key,
    _video_summary,
)
from codes.ui.params_panel import ParamsPanel
from codes.ui.roi_editor import RoiEditor


def _table_tennis_icon() -> QIcon:
    """画一个乒乓球拍 + 球的按钮图标，避免依赖外部图片资源。"""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    painter.save()
    painter.translate(27, 29)
    painter.rotate(35)
    painter.setPen(QPen(QColor("#8a4b1f"), 2))
    painter.setBrush(QColor("#d79b5b"))
    painter.drawRoundedRect(QRectF(-5.5, 12, 11, 28), 4, 4)
    painter.setPen(QPen(QColor("#9e1c28"), 2))
    painter.setBrush(QColor("#e5484d"))
    painter.drawEllipse(QRectF(-20, -25, 40, 44))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255, 55))
    painter.drawEllipse(QRectF(-15, -20, 13, 22))
    painter.restore()

    painter.setPen(QPen(QColor("#c77700"), 2))
    painter.setBrush(QColor("#ffb020"))
    painter.drawEllipse(QPointF(49, 15), 7.5, 7.5)
    painter.end()
    return QIcon(pixmap)


def _badminton_icon() -> QIcon:
    """画一个羽毛球拍 + 羽毛球的按钮图标，避免依赖外部图片资源。"""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    painter.save()
    painter.translate(27, 28)
    painter.rotate(35)
    painter.setPen(QPen(QColor("#7a4a21"), 2))
    painter.setBrush(QColor("#d79b5b"))
    painter.drawRoundedRect(QRectF(-4.5, 17, 9, 32), 3.5, 3.5)
    painter.setPen(QPen(QColor(255, 255, 255, 110), 1.3))
    for y in range(22, 45, 6):
        painter.drawLine(QPointF(-3.5, y), QPointF(3.5, y))

    painter.setPen(QPen(QColor("#0969da"), 2.5))
    painter.setBrush(QColor("#ddf4ff"))
    head = QRectF(-15, -21, 30, 38)
    painter.drawEllipse(head)
    painter.setPen(QPen(QColor("#54aeff"), 1.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    clip = QPainterPath()
    clip.addEllipse(head)
    painter.setClipPath(clip)
    for x in range(-12, 13, 4):
        painter.drawLine(QPointF(x, -23), QPointF(x, 19))
    for y in range(-18, 18, 4):
        painter.drawLine(QPointF(-17, y), QPointF(17, y))
    painter.restore()

    painter.save()
    painter.translate(50, 14)
    painter.rotate(35)
    painter.setPen(QPen(QColor("#8c959f"), 1.5))
    painter.setBrush(QColor("#ffffff"))
    cone = QPainterPath()
    cone.moveTo(-6, -14)
    cone.lineTo(6, -14)
    cone.lineTo(3.5, 2)
    cone.lineTo(-3.5, 2)
    cone.closeSubpath()
    painter.drawPath(cone)
    painter.setPen(QPen(QColor("#9a6700"), 1.5))
    painter.setBrush(QColor("#ffd33d"))
    painter.drawEllipse(QPointF(0, 3.5), 4.2, 4.2)
    painter.restore()
    painter.end()
    return QIcon(pixmap)


class StartPageMixin:
    # ------------------------------------------------------------------
    def _build_start_page(self) -> QWidget:
        # 当前正在新建/编辑的任务运动项目，以及下次新建默认使用的项目。
        self._task_sport = task_store.DEFAULT_SPORT
        self._pending_sport = task_store.DEFAULT_SPORT
        self.task_stack = QStackedWidget()
        self.task_stack.addWidget(self._build_task_landing())
        self.task_stack.addWidget(self._build_task_wizard())
        return self.task_stack

    def _build_task_landing(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(_page_header(
            "任务",
            "点击『开始剪辑』选择视频并进入配置页；点『开始任务』后才会创建任务并保存 task.json。"
            "已存在的任务可以到「任务列表」里查看和编辑。",
        ))
        layout.addStretch(1)

        def make_create_button(icon: QIcon, sport: str, tip: str) -> QPushButton:
            button = QPushButton("开始剪辑")
            button.setIcon(icon)
            button.setIconSize(QSize(26, 26))
            button.setMinimumHeight(52)
            button.setMinimumWidth(220)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setStyleSheet(
                "QPushButton { font-size:16px; padding:10px 28px; border-radius:8px;"
                " background:#0969da; color:#ffffff; font-weight:bold; }"
                "QPushButton:hover { background:#0a5fc2; }"
                "QPushButton:disabled { background:#8c959f; }"
            )
            button.setToolTip(tip)
            button.clicked.connect(
                lambda _checked=False, value=sport: self._begin_new_task(value)
            )
            return button

        buttons_row = QHBoxLayout()
        buttons_row.setSpacing(16)
        buttons_row.addStretch(1)
        self.create_task_btn = make_create_button(
            _table_tennis_icon(), task_store.SPORT_TABLE_TENNIS,
            "乒乓球：选择视频并开始剪辑",
        )
        self.create_badminton_task_btn = make_create_button(
            _badminton_icon(), task_store.SPORT_BADMINTON,
            "羽毛球：选择视频并开始剪辑",
        )
        buttons_row.addWidget(self.create_task_btn)
        buttons_row.addWidget(self.create_badminton_task_btn)
        buttons_row.addStretch(1)
        layout.addLayout(buttons_row)

        tip = QLabel("一条视频对应一个任务；选定视频后不能更换。全程本地处理。")
        tip.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        tip.setStyleSheet("color:#6e7781;")
        layout.addWidget(tip)
        layout.addStretch(2)
        return page

    def _build_task_wizard(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(_page_header(
            "任务",
            "确认选区与参数后点『开始任务』；点开始任务时才会创建并保存 task.json。"
        ))
        layout.addLayout(self._build_step_bar())

        self.edit_banner = QLabel("")
        self.edit_banner.setWordWrap(True)
        self.edit_banner.setStyleSheet(
            "background:#fff8c5; border:1px solid #d4a72c; border-radius:6px;"
            " padding:6px 10px; color:#7d4e00;"
        )
        self.edit_banner.setVisible(False)
        layout.addWidget(self.edit_banner)

        self.start_stack = QStackedWidget()
        self.start_stack.addWidget(self._build_step_video())
        self.start_stack.addWidget(self._build_step_config())
        layout.addWidget(self.start_stack, 1)
        return page

    def _build_step_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.step_labels: list[QLabel] = []
        for index, text in enumerate(STEP_TITLES):
            if index:
                arrow = QLabel("→")
                arrow.setStyleSheet("color:#8c959f;")
                row.addWidget(arrow)
            label = QLabel(text)
            row.addWidget(label)
            self.step_labels.append(label)
        row.addStretch(1)
        self._style_step_labels(0)
        return row

    def _style_step_labels(self, current: int) -> None:
        for index, label in enumerate(self.step_labels):
            if index == current:
                label.setStyleSheet("color:#0969da; font-weight:bold;")
            else:
                label.setStyleSheet("color:#8c959f;")

    def _build_step_video(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        row = QHBoxLayout()
        self.video_label = QLabel("还没有选择视频")
        self.video_label.setStyleSheet("color:#24292f; font-weight:bold;")
        self.video_label.setWordWrap(True)
        row.addWidget(self.video_label, 1)
        layout.addLayout(row)

        hint = QLabel(
            "视频已锁定，不能更换。要求固定镜头拍摄；可拖动滑条选帧，"
            "再拖动 4 个点圈出球员活动区域。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8c959f; font-size:11px;")
        layout.addWidget(hint)

        self.roi_editor = RoiEditor()
        self.roi_editor.changed.connect(self._on_roi_changed)
        layout.addWidget(self.roi_editor, 1)

        nav = QHBoxLayout()
        # 新任务还没有落盘；编辑已有任务时取消只放弃本次改动。
        self.cancel_video_btn = QPushButton("取消保存")
        self.cancel_video_btn.setToolTip(
            "新任务：放弃当前配置，不保存任务；编辑已有任务：只放弃未保存的改动。"
        )
        self.cancel_video_btn.clicked.connect(self._cancel_config)
        nav.addWidget(self.cancel_video_btn)
        nav.addStretch(1)
        self.next_btn = QPushButton("下一步：确认信息")
        self.next_btn.setMinimumHeight(38)
        self.next_btn.clicked.connect(lambda: self._go_step(1))
        nav.addWidget(self.next_btn)
        layout.addLayout(nav)
        return page

    def _build_step_config(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        info_box = QGroupBox("视频信息")
        grid = QGridLayout(info_box)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        self.info_labels: dict[str, QLabel] = {}

        def add_value(key: str) -> QLabel:
            value = QLabel("-")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setWordWrap(key == "path")
            self.info_labels[key] = value
            return value

        info_fields = [
            ("name", "文件名"),
            ("resolution", "分辨率"),
            ("fps", "帧率"),
            ("duration", "时长"),
            ("file_size", "文件大小"),
        ]
        for index, (key, text) in enumerate(info_fields):
            row_index, column = divmod(index, 2)
            grid.addWidget(QLabel(f"{text}："), row_index, column * 2)
            grid.addWidget(add_value(key), row_index, column * 2 + 1)
        path_row = (len(info_fields) + 1) // 2
        grid.addWidget(QLabel("路径："), path_row, 0)
        grid.addWidget(add_value("path"), path_row, 1, 1, 3)
        sport_row = path_row + 1
        grid.addWidget(QLabel("运动项目："), sport_row, 0)
        self.sport_combo = QComboBox()
        self.sport_combo.setToolTip(
            "运动项目由『开始剪辑』入口决定，进入任务后不可修改；"
            "乒乓球 / 羽毛球分别使用设置页对应的参数模板和动作预测模型。"
        )
        for sport in task_store.SPORTS:
            self.sport_combo.addItem(task_store.sport_label(sport), sport)
        self.sport_combo.setEnabled(False)
        grid.addWidget(self.sport_combo, sport_row, 1, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        layout.addWidget(info_box)

        out_box = QGroupBox("输出位置")
        out_layout = QVBoxLayout(out_box)
        self.out_hint = QLabel("")
        self.out_hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.out_hint.setWordWrap(True)
        out_layout.addWidget(self.out_hint)
        note_out = QLabel("所有任务统一存到『设置』页配置的输出目录下，每条视频一个子目录。")
        note_out.setStyleSheet("color:#6e7781;")
        out_layout.addWidget(note_out)
        layout.addWidget(out_box)

        params_box = QGroupBox("本视频参数")
        params_layout = QVBoxLayout(params_box)
        note_row = QHBoxLayout()
        self.params_note = QLabel(
            "默认来自『设置』页的『乒乓球参数模板』；每个视频可以单独修改。"
            "人物检测 / 动作预测模型使用『设置』页配置的路径。"
        )
        self.params_note.setStyleSheet("color:#6e7781;")
        self.params_note.setWordWrap(True)
        note_row.addWidget(self.params_note, 1)
        self.template_btn = QPushButton("从模板重置")
        self.template_btn.clicked.connect(self._reset_params_from_template)
        note_row.addWidget(self.template_btn)
        params_layout.addLayout(note_row)

        self.task_params = ParamsPanel()
        self.task_params.changed.connect(self._env_timer.start)
        params_layout.addWidget(self.task_params, 1)
        layout.addWidget(params_box, 1)

        nav = QHBoxLayout()
        self.back_btn = QPushButton("← 上一步")
        self.back_btn.clicked.connect(lambda: self._go_step(0))
        nav.addWidget(self.back_btn)
        self.cancel_btn = QPushButton("取消保存")
        self.cancel_btn.setToolTip(
            "新任务：放弃当前配置，不保存任务；编辑已有任务：只放弃未保存的改动。"
        )
        self.cancel_btn.clicked.connect(self._cancel_config)
        nav.addWidget(self.cancel_btn)
        nav.addStretch(1)
        self.start_btn = QPushButton("开始任务")
        self.start_btn.setDefault(True)
        self.start_btn.setMinimumHeight(38)
        self.start_btn.clicked.connect(self._start_run)
        nav.addWidget(self.start_btn)
        layout.addLayout(nav)

        self.start_hint = QLabel("")
        self.start_hint.setWordWrap(True)
        self.start_hint.setStyleSheet("color:#cf222e;")
        layout.addWidget(self.start_hint)
        return page

    def _current_sport(self) -> str:
        return task_store.normalize_sport(
            getattr(self, "_task_sport", task_store.DEFAULT_SPORT)
        )

    def _sync_sport_combo(self, sport: str) -> None:
        combo = getattr(self, "sport_combo", None)
        if combo is None:
            return
        index = combo.findData(sport)
        if index < 0 or index == combo.currentIndex():
            return
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(index)
        finally:
            combo.blockSignals(False)

    def _update_sport_ui(self) -> None:
        label = task_store.sport_label(self._current_sport())
        note = getattr(self, "params_note", None)
        if note is not None:
            note.setText(
                f"默认来自『设置』页的『{label}参数模板』；每个视频可以单独修改。"
                "人物检测 / 动作预测模型使用『设置』页配置的路径。"
            )
        self._update_edit_banner()

    def _update_edit_banner(self) -> None:
        banner = getattr(self, "edit_banner", None)
        if (
            banner is None
            or self._video is None
            or self._edit_task_path is None
        ):
            return
        label = task_store.sport_label(self._current_sport())
        if self._new_task_editing:
            banner.setText(
                f"新任务（{label}）：{self._video.name} · 视频已锁定；"
                "确认选区和参数后点『开始任务』，此时才会保存 task.json。"
            )
        else:
            banner.setText(
                f"编辑任务（{label}）：{self._video.name} · 视频地址和运动项目已锁定，"
                "可修改选区和参数。"
            )

    def _set_task_sport(self, sport: str) -> None:
        normalized = task_store.normalize_sport(sport)
        self._task_sport = normalized
        self._sync_sport_combo(normalized)
        self._update_sport_ui()

    def _show_task_landing(self) -> None:
        self._exit_edit_mode()
        if hasattr(self, "task_stack"):
            self.task_stack.setCurrentIndex(0)
        self._update_actions()

    def _show_task_wizard(self) -> None:
        self.stack.setCurrentIndex(0)
        for i, button in enumerate(self.nav_buttons):
            button.setChecked(i == 0)
        self.task_stack.setCurrentIndex(1)
        self._update_actions()

    def _exit_edit_mode(self) -> None:
        self._edit_task_path = None
        self._new_task_editing = False
        if hasattr(self, "edit_banner"):
            self.edit_banner.setVisible(False)
        if hasattr(self, "start_btn"):
            self.start_btn.setText("开始任务")

    def _config_task_open(self) -> bool:
        """配置页里是否还挂着一个新建草稿或已落盘、未开始的任务。"""
        path = self._edit_task_path
        if not path:
            return False
        return bool(self._new_task_editing or Path(path).is_file())

    def _begin_new_task(self, sport: str = task_store.DEFAULT_SPORT) -> None:
        if self.worker.is_running():
            return
        # 已经有任务停在配置页：直接回到它，不新建。
        if self._config_task_open():
            self._go_page(0)
            return
        self._pending_sport = task_store.normalize_sport(sport)
        self._choose_video(self._pending_sport)

    def _load_task_into_editor(self, task_path: str, task: dict) -> None:
        self._open_config(task_path, task, new=False)

    def _open_config(self, task_path: str, task: dict, *, new: bool) -> None:
        """打开任务的配置页（视频和运动项目已锁定，只能改选区和参数）。"""
        cfg = PipelineConfig.from_dict(task.get("config") or {})
        video = Path(str((task.get("video") or {}).get("path", "")))
        if not video.is_file():
            QMessageBox.warning(self, "视频不存在", f"找不到任务对应的视频：\n{video}")
            return

        # 输出根目录统一在『设置』页配置，这里只显示任务目录。
        self._scanned_root = ""

        # 先按普通流程载入视频，再锁定视频地址并恢复任务参数。
        self._edit_task_path = None
        self._new_task_editing = False
        self._set_video(video)
        self._edit_task_path = task_path
        # 新任务此时还没落盘（点开始任务才保存）；编辑已有任务只放弃未保存的改动。
        self._new_task_editing = bool(new)
        self._set_task_sport(task_store.task_sport(task))

        roi = task.get("roi") or cfg.roi or []
        if MIN_ROI_POINTS <= len(roi) <= MAX_ROI_POINTS:
            self.roi_editor.set_points(roi)
        else:
            self.roi_editor.set_points(_default_roi())
        # 回到用户上次选区的那个帧，下次编辑不用重新拖滑条找位置。
        self.roi_editor.set_frame_seconds(task_store.roi_frame_seconds(task))
        self.task_params.apply(task.get("config") or cfg.to_dict())
        self._params_seeded_for = str(video.resolve())

        self._update_edit_banner()
        self.edit_banner.setVisible(True)
        self._show_task_wizard()
        self._go_step(0)
        self._refresh_env()
        self._on_roi_changed()
        self._update_actions()

    def _go_step(self, index: int) -> None:
        if not 0 <= index < self.start_stack.count():
            return
        if index == 1:
            self._update_info_labels()
            self._ensure_task_params()
        self.start_stack.setCurrentIndex(index)
        self._style_step_labels(index)
        if hasattr(self, "back_btn"):
            self.back_btn.setVisible(index > 0)
        self._update_actions()

    def _ensure_task_params(self) -> None:
        if self._video is None:
            return
        key = str(self._video.resolve())
        if key == self._params_seeded_for:
            return
        self.task_params.apply(self._params_template_for_sport(self._current_sport()))
        self._params_seeded_for = key
        self._env_timer.start()

    def _reset_params_from_template(self) -> None:
        self.task_params.apply(self._params_template_for_sport(self._current_sport()))
        if self._video is not None:
            self._params_seeded_for = str(self._video.resolve())
        self._refresh_env()

    # ==================================================================
    # 视频 / 选区
    # ==================================================================
    def _choose_video(self, sport: str | None = None) -> None:
        if self.worker.is_running():
            return
        if sport is not None:
            self._pending_sport = task_store.normalize_sport(sport)
        else:
            self._pending_sport = task_store.normalize_sport(
                getattr(self, "_pending_sport", task_store.DEFAULT_SPORT)
            )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            self._last_dir,
            "视频文件 (*.mp4 *.mkv *.mov *.avi *.flv *.wmv *.m4v *.ts *.webm);;所有文件 (*.*)",
        )
        if path:
            self._last_dir = str(Path(path).parent)
            self._create_task(Path(path), self._pending_sport)

    def _create_task(self, path: Path, sport: str | None = None) -> None:
        """选定视频后先在内存里准备任务草稿并进入配置页，点开始任务才写 task.json。"""
        if self.worker.is_running():
            return
        pending = getattr(self, "_pending_sport", task_store.DEFAULT_SPORT)
        sport = task_store.normalize_sport(pending if sport is None else sport)
        try:
            video = path.resolve()
        except OSError:
            video = path
        if not video.is_file() or video.suffix.lower() not in VIDEO_EXTS:
            QMessageBox.warning(self, "无法添加", f"不是支持的视频文件：\n{path}")
            return

        out_root = self._out_root()
        work = resolve_work_dir(out_root, video)
        existing = task_store.load_task(work, as_history=True)
        if existing is not None:
            # 一条视频只对应一个任务：已经有任务时直接打开它。
            self._open_config(str(work / TASK_NAME), existing, new=False)
            return

        info = probe_video(video) or {}
        cfg = PipelineConfig.from_dict(self._params_template_for_sport(sport))
        self._apply_global_models(cfg, sport)
        cfg.video_path = str(video)
        cfg.work_dir = str(work)
        cfg.roi = _default_roi()
        task = task_store.make_task(
            video, info, cfg.roi, cfg, sport=sport,
            roi_frame=_default_roi_frame(info),
        )

        self._last_dir = str(video.parent)
        self._scanned_root = ""
        # 只进入配置页，不保存 task.json，也不提前加入任务列表。
        self._open_config(str(work / TASK_NAME), task, new=True)

    def _set_video(self, path: Path) -> None:
        if self.worker.is_running() or self._edit_task_path is not None:
            return
        try:
            video = path.resolve()
        except OSError:
            video = path
        if not video.is_file() or video.suffix.lower() not in VIDEO_EXTS:
            QMessageBox.warning(self, "无法添加", f"不是支持的视频文件：\n{path}")
            return

        info = probe_video(video) or {}
        self._video = video
        self._video_info = info
        self._params_seeded_for = ""

        self.video_label.setText(_video_summary(video, info))
        self.roi_editor.set_video(video, info)

        self._go_step(0)
        self._env_timer.start()
        self._on_roi_changed()
        self._update_out_hint()
        self._update_actions()

    def _clear_video(self) -> None:
        if self.worker.is_running() or self._edit_task_path is not None:
            return
        self._video = None
        self._video_info = {}
        self._params_seeded_for = ""
        self.video_label.setText("还没有选择视频")
        self.roi_editor.clear()
        self._set_progress(0)
        self._go_step(0)
        self._on_roi_changed()
        self._update_out_hint()
        self._update_actions()

    def _cancel_config(self) -> None:
        """取消保存：新任务只放弃草稿；编辑已有任务只放弃未保存的改动。"""
        if self.worker.is_running():
            return
        if self._new_task_editing:
            answer = QMessageBox.question(
                self,
                "取消保存",
                "当前任务还没有开始，取消后会放弃当前选区和参数，不会保存 task.json。\n"
                "确定取消吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self._exit_edit_mode()
            self._clear_video()
            self._show_task_landing()
            return

        path = self._edit_task_path
        if not path or not Path(path).is_file():
            return
        # 编辑已有任务：task.json 和视频都保留，只是不写回这次的选区和参数。
        answer = QMessageBox.question(
            self,
            "取消保存",
            "放弃这次编辑？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._exit_edit_mode()
        self._clear_video()
        self._go_page(1)
        self._open_task_detail(_task_key(path))

    def _update_info_labels(self) -> None:
        info = self._video_info or {}
        if self._video is None:
            values = {key: "-" for key in self.info_labels}
        else:
            values = {
                "name": self._video.name,
                "path": str(self._video),
                "resolution": _fmt_resolution(info),
                "fps": _fmt_fps(info),
                "duration": _fmt_duration(info.get("duration")) or "-",
                "file_size": _fmt_size(info.get("size_mb")),
            }
        for key, label in self.info_labels.items():
            label.setText(values.get(key) or "-")
        self._update_out_hint()

    def _update_out_hint(self) -> None:
        if not hasattr(self, "out_hint"):
            return
        root = Path(self._out_root())
        if self._video is None:
            self.out_hint.setText(f"{root}")
        else:
            self.out_hint.setText(str(root / self._video.stem))

    # ==================================================================
    # 拖拽
    # ==================================================================
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if self._edit_task_path is not None:
            QMessageBox.information(self, "视频已锁定", "编辑任务时不能更换视频。")
            return
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return
        candidate: Path | None = None
        for path in paths:
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                candidate = path
                break
            if path.is_dir():
                found = next(
                    (p for p in sorted(path.iterdir())
                     if p.is_file() and p.suffix.lower() in VIDEO_EXTS),
                    None,
                )
                if found is not None:
                    candidate = found
                    break
        if candidate is None:
            QMessageBox.information(self, "没有视频", "拖入的文件里没有可识别的视频。")
            return
        self._create_task(candidate)
        event.acceptProposedAction()

    def _refresh_start_hint(self) -> None:
        has_video = self._video is not None and self._video.is_file()
        problems = self._env.get("problems") or []
        if has_video and self._roi_problems:
            self.start_hint.setText("选区错误：" + "；".join(self._roi_problems))
        elif problems:
            self.start_hint.setText("环境检查未通过：" + "；".join(problems))
        else:
            self.start_hint.setText("")

    def _on_roi_changed(self) -> None:
        has_video = self._video is not None and self._video.is_file()
        self._roi_problems = validate_roi(self.roi_editor.points()) if has_video else []
        self._refresh_start_hint()
        self._update_actions()

    def _update_actions(self) -> None:
        running = self.worker.is_running()
        training = self.is_training_running()
        has_video = self._video is not None and self._video.is_file()
        step = self.start_stack.currentIndex() if hasattr(self, "start_stack") else 0
        editing = self._edit_task_path is not None

        self.next_btn.setEnabled(not running and has_video)
        self.back_btn.setEnabled(not running and step == 1)
        self.cancel_btn.setEnabled(not running and editing)
        self.cancel_video_btn.setEnabled(not running and editing)
        self.start_btn.setEnabled(
            not running and not training and has_video and self._env_ok and step == 1
            and not self._roi_problems
        )
        if hasattr(self, "create_task_btn"):
            self.create_task_btn.setEnabled(not running)
        if hasattr(self, "create_badminton_task_btn"):
            self.create_badminton_task_btn.setEnabled(not running)
        # 配置页里输出位置统一在『设置』页配置，这里只显示。
        self.template_btn.setEnabled(not running)
        if hasattr(self, "sport_combo"):
            # 运动项目在创建任务时由入口按钮决定，任务内不可编辑。
            self.sport_combo.setEnabled(False)
        self.roi_editor.setEnabled(not running)
        self.task_params.setEnabled(not running)
        self.params.setEnabled(not running)
        self.badminton_params.setEnabled(not running)

        self.refresh_btn.setEnabled(not running)
        self.delete_task_btn.setEnabled(not running)
        self.cancel_task_btn.setEnabled(running)
        detail_task = (
            self._task_by_path.get(self._detail_task_path)
            if self._detail_task_path is not None else None
        )
        detail_status = str((detail_task or {}).get("status") or "")
        # 已完成的任务也允许点「开始任务」：产物被删/要重合成时靠它补跑，缓存命中时几乎不耗时。
        resumable = detail_task is not None and detail_status != task_store.STATUS_RUNNING
        self.detail_start_btn.setEnabled(not running and not training and resumable)
        self.detail_edit_btn.setEnabled(not running and detail_task is not None)
        self.detail_cancel_btn.setEnabled(
            running and self._detail_task_path is not None
            and self._detail_task_path == self._current_task_path
        )
        self.detail_back_btn.setEnabled(True)
        if hasattr(self, "segment_merge_btn"):
            self.segment_merge_btn.setEnabled(not running and bool(self._segment_paths))
            self.segment_delete_btn.setEnabled(not running and self._segment_selected is not None)
        if hasattr(self, "_refresh_export_buttons"):
            self._refresh_export_buttons()
        if hasattr(self, "_update_train_actions"):
            self._update_train_actions()

        tips = []
        if training:
            tips.append("模型训练进行中，等训练完成或取消后再开始任务。")
        if has_video and self._roi_problems:
            tips.append("选区错误：" + "；".join(self._roi_problems))
        if not self._env_ok and has_video:
            tips.append("环境检查未通过：" + "；".join(self._env.get("problems") or []))
        self.start_btn.setToolTip("\n".join(tips) if has_video else "")

    # ==================================================================
    # 运行
    # ==================================================================
    def _start_run(self) -> None:
        if self.worker.is_running():
            return
        if self.is_training_running():
            QMessageBox.information(
                self, "正在训练", "模型训练进行中，等训练完成或取消后再开始任务。"
            )
            return
        self._refresh_env()
        if not self._env_ok:
            QMessageBox.warning(self, "环境检查未通过", "\n".join(self._env["problems"]))
            return
        if self._video is None or not self._video.is_file():
            QMessageBox.information(self, "还没有视频", "先点『开始剪辑』选择要处理的视频。")
            return

        out_root = self._out_root()
        sport = self._current_sport()
        cfg = PipelineConfig.from_dict(self.task_params.values())
        self._apply_global_models(cfg, sport)
        cfg.video_path = str(self._video)
        cfg.work_dir = str(resolve_work_dir(out_root, self._video))
        cfg.roi = self.roi_editor.points()

        edit_path = self._edit_task_path
        if edit_path:
            # 新建草稿 / 编辑已有任务都沿用配置页对应的目录，避免一条视频出现两个任务。
            cfg.work_dir = str(Path(edit_path).parent)

        problems = cfg.validate()
        if problems:
            self.start_hint.setText("参数错误：" + "；".join(problems))
            QMessageBox.warning(self, "参数错误", "\n".join(problems))
            return

        task = None
        if edit_path and Path(edit_path).is_file():
            # 复用配置页里那条任务，保留创建时间，只更新参数后开始跑。
            task = self._task_by_path.get(_task_key(edit_path))
            if task is None:
                task = task_store.load_task(Path(edit_path).parent)
        if task is None:
            task = task_store.make_task(
                self._video, self._video_info, cfg.roi, cfg, sport=sport
            )
        # 选区可能被改过：以界面上的为准；运动项目沿用任务标识，一起记进 task.json。
        task["sport"] = sport
        task["roi"] = [[float(x), float(y)] for x, y in cfg.roi]
        task["roi_frame"] = self.roi_editor.frame_state()
        # 和详情页的「开始任务」一致：重跑前清掉失败/取消/中断阶段留下的半成品。
        retry = self._clean_unfinished_stages(cfg, task)
        self._exit_edit_mode()
        self.start_hint.setText("")
        self._launch_task(cfg, task, go_list=True)
        if retry:
            self._append_log("重跑阶段: " + "、".join(retry))
        # 退出配置页后直接进详情页，实时看阶段和日志。
        if self._current_task_path:
            self._open_task_detail(self._current_task_path)

    def _persist_config_draft(self) -> None:
        """退出时把已落盘任务的配置改动写回；新建草稿未点开始任务则不保存 task.json。"""
        path = self._edit_task_path
        if not path or self.worker.is_running():
            return
        task_path = Path(path)
        if not task_path.is_file():
            return
        task = task_store.load_task(task_path.parent)
        if task is None:
            return
        task["sport"] = self._current_sport()
        task["roi"] = self.roi_editor.points()
        task["roi_frame"] = self.roi_editor.frame_state()
        try:
            task["config"] = PipelineConfig.from_dict(self.task_params.values()).to_dict()
        except (TypeError, ValueError):
            pass
        try:
            task_store.save_task(task_path.parent, task)
        except OSError:
            pass

