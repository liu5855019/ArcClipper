# codes/ui/widgets/params_panel.py
# 参数面板：所有可调参数集中在这里，读写 PipelineConfig 的 dict 形式。
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline.config import (
    LEGACY_BADMINTON_CLIP_FIELDS,
    BadmintonClipParams,
    ClipParams,
    default_pipeline_config,
)
from codes.pipeline.task import SPORT_BADMINTON, SPORT_TABLE_TENNIS, normalize_sport
from codes.ui.core.common import _make_selectable


class ParamsPanel(QScrollArea):
    changed = Signal()

    def __init__(
        self,
        parent=None,
        sport: str = SPORT_TABLE_TENNIS,
        *,
        show_reset: bool = True,
    ) -> None:
        super().__init__(parent)
        self._default_sport = normalize_sport(sport)
        self.setWidgetResizable(True)
        self.widgets: dict[str, QWidget] = {}
        # 配置项标题 -> QLabel；用来统一挂悬停注释。
        self.labels: dict[str, QLabel] = {}
        self._editable = True
        self.reset_btn: QPushButton | None = None

        body = QWidget()
        outer = QVBoxLayout(body)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)

        outer.addWidget(self._build_basic())
        outer.addWidget(self._build_clip())
        outer.addWidget(self._build_run())
        outer.addStretch(1)

        if show_reset:
            self.reset_btn = QPushButton("恢复默认参数")
            self.reset_btn.clicked.connect(self.reset)
            outer.addWidget(self.reset_btn)

        self.setWidget(body)
        self.reset()

    # ------------------------------------------------------------------
    def _build_basic(self) -> QGroupBox:
        box = QGroupBox("基础")
        form = QFormLayout(box)

        self.widgets["frame_interval"] = self._spin(1, 120, 10, suffix=" 帧")
        self.widgets["frame_interval"].setToolTip("每隔 N 帧取一帧。越小越准，但推理时间成倍增加。")
        self._add_row(form, "frame_interval", "抽帧间隔", self.widgets["frame_interval"])

        self.widgets["imgsz"] = self._spin(
            320, 1920, default_pipeline_config().imgsz, step=32, suffix=" px"
        )
        self.widgets["imgsz"].setToolTip("YOLO 推理尺寸。640 为默认值，降低可提速。")
        self._add_row(form, "imgsz", "推理尺寸", self.widgets["imgsz"])

        self.widgets["conf"] = self._dspin(0.05, 0.95, 0.30, step=0.05, decimals=2)
        self.widgets["conf"].setToolTip("检测框置信度阈值，低于它的框会被丢弃。")
        self._add_row(form, "conf", "置信度阈值", self.widgets["conf"])

        self.widgets["vote_window"] = self._spin(1, 31, 7, suffix=" 帧")
        self.widgets["vote_window"].setToolTip("帧状态滑动投票窗口，越大越平滑但反应越慢。")
        self._add_row(form, "vote_window", "投票窗口", self.widgets["vote_window"])

        self.widgets["resize_width"] = self._spin(
            160, 1920, default_pipeline_config().resize_width, step=80, suffix=" px"
        )
        self.widgets["resize_width"].setToolTip("生成标注视频时的缩放宽度。")
        self._add_row(form, "resize_width", "标注视频宽度", self.widgets["resize_width"])

        return box

    def _default_config_dict(self) -> dict:
        defaults = default_pipeline_config(self._default_sport).to_dict()
        defaults["annotate"] = False
        return defaults

    def set_default_sport(self, sport: str | None) -> None:
        """切换运动项目对应的参数默认值与回合切分字段。"""
        normalized = normalize_sport(sport)
        if normalized == self._default_sport:
            return
        self._default_sport = normalized
        if hasattr(self, "_clip_outer"):
            self._populate_clip()

    def _clip_spec(self):
        if self._default_sport == SPORT_BADMINTON:
            return "badminton_clip", BadmintonClipParams, [
                ("play_min_seconds", "有效回合最短时长",
                 "合并后回合内至少有一段连续打球达到该时长，否则整组丢弃。"),
                ("play_gap_seconds", "回合内最大中断",
                 "相邻打球段之间的站立间隔不超过该时长时合并为同一回合。"),
                ("play_head_seconds", "回合前保留", "第一个打球段开始前额外保留的秒数。"),
                ("play_tail_seconds", "回合后保留", "最后一个打球段结束后额外保留的秒数。"),
            ]
        return "clip", ClipParams, [
            ("serve_head_seconds", "发球前额外保留", "发球开始前再多留的秒数。"),
            ("no_fire_head_seconds", "无发球时提前量", "没检测到发球时，从打球开始前保留的秒数。"),
            ("play_tail_seconds", "打球后保留", "打球结束后再多留的秒数。"),
            ("max_fire_seconds", "最大发球时长", "从打球开始往前，发球段最多保留多长。"),
            ("play_min_seconds", "有效回合最短时长", "连续打球短于这个时长会被当成误检丢掉。"),
            ("fire_play_gap_seconds", "发球→击球最大间隔", "发球结束到打球开始超过这个间隔，就不算同一回合。"),
            ("pre_min_seconds", "前奏段最短时长", "没检测到发球时，紧邻的『准备打球』至少持续多久才并进回合。"),
        ]

    def _build_clip(self) -> QGroupBox:
        box = QGroupBox("回合切分")
        self._clip_outer = QVBoxLayout(box)
        self._clip_outer.setContentsMargins(0, 0, 0, 0)
        self._clip_container = None
        self._clip_field_names: list[str] = []
        self._populate_clip()
        return box

    def _populate_clip(self) -> None:
        if self._clip_container is not None:
            self._clip_outer.removeWidget(self._clip_container)
            self._clip_container.setParent(None)
            self._clip_container.deleteLater()
        for name in self._clip_field_names:
            self.widgets.pop(name, None)
            self.labels.pop(name, None)

        container = QWidget()
        form = QFormLayout(container)
        form.setContentsMargins(0, 0, 0, 0)
        clip_key, _, fields = self._clip_spec()
        default_clip = getattr(default_pipeline_config(self._default_sport), clip_key)
        self._clip_field_names = []
        for name, label, tip in fields:
            widget = self._dspin(0.0, 60.0, getattr(default_clip, name), step=0.5, decimals=1, suffix=" s")
            widget.setToolTip(tip)
            self.widgets[name] = widget
            self._add_row(form, name, label, widget)
            self._clip_field_names.append(name)
        self._clip_container = container
        self._clip_outer.addWidget(container)
        if self.reset_btn is not None:
            self.set_editable(self._editable)

    def _build_run(self) -> QGroupBox:
        box = QGroupBox("运行")
        form = QFormLayout(box)

        self.widgets["annotate"] = QCheckBox("生成标注视频（人物框 / 选区 / 动作，较慢）")
        self.widgets["annotate"].setToolTip("勾选后生成带人物框、选区、动作标签的标注视频，速度较慢。")
        form.addRow(self.widgets["annotate"])

        return box

    # ------------------------------------------------------------------
    def _add_row(self, form: QFormLayout, name: str, text: str, widget: QWidget,
                 tip: str | None = None) -> None:
        """加一行配置：标题也要能悬停看注释（默认复用控件上的 tooltip）。"""
        label = _make_selectable(QLabel(text))
        tip = widget.toolTip() if tip is None else tip
        if tip:
            label.setToolTip(tip)
        self.labels[name] = label
        form.addRow(label, widget)

    def set_editable(self, editable: bool) -> None:
        """只读 / 编辑切换：只读时数值仍可选中复制，滚动和标题仍然可用。"""
        self._editable = bool(editable)
        for widget in self.widgets.values():
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                # 用 readOnly 而不是 disable，避免只读状态下无法选中复制数值。
                widget.setReadOnly(not self._editable)
                widget.setEnabled(True)
            else:
                widget.setEnabled(self._editable)
        if self.reset_btn is not None:
            self.reset_btn.setEnabled(self._editable)

    def _spin(self, minimum: int, maximum: int, value: int, step: int = 1, suffix: str = "") -> QSpinBox:
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setValue(value)
        if suffix:
            widget.setSuffix(suffix)
        widget.valueChanged.connect(self.changed)
        return widget

    def _dspin(self, minimum: float, maximum: float, value: float, step: float,
               decimals: int, suffix: str = "") -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setDecimals(decimals)
        widget.setValue(value)
        if suffix:
            widget.setSuffix(suffix)
        widget.valueChanged.connect(self.changed)
        return widget

    # ------------------------------------------------------------------
    def values(self) -> dict:
        data: dict = {}
        for name, widget in self.widgets.items():
            if isinstance(widget, QCheckBox):
                data[name] = widget.isChecked()
            elif isinstance(widget, QDoubleSpinBox):
                data[name] = round(widget.value(), 3)
            elif isinstance(widget, QSpinBox):
                data[name] = widget.value()

        clip_key, clip_cls, _ = self._clip_spec()
        clip_fields = {
            name: data.pop(name) for name in clip_cls.__dataclass_fields__ if name in data
        }
        data[clip_key] = clip_fields
        return data

    def apply(self, data: dict) -> None:
        data = {key: value for key, value in dict(data or {}).items() if value is not None}
        clip_key, _, _ = self._clip_spec()
        legacy_clip = data.pop("clip", None)
        badminton_clip = data.pop("badminton_clip", None)
        if clip_key == "badminton_clip":
            clip = dict(badminton_clip or {})
            if not badminton_clip and isinstance(legacy_clip, dict):
                # 兼容旧羽毛球模板/任务：旧参数保存在 clip 里。
                for old_name, new_name in LEGACY_BADMINTON_CLIP_FIELDS.items():
                    if old_name in legacy_clip:
                        clip[new_name] = legacy_clip[old_name]
        else:
            clip = dict(legacy_clip or {})
        # 旧任务可能把模型路径写在参数里；模型现在由设置页统一管理，直接忽略。
        data.pop("detect_model", None)
        data.pop("action_model", None)
        # 分段文件现在始终保留，旧配置里的开关不再使用。
        data.pop("save_segments", None)
        # 没写进任务配置的字段回退到默认值，避免切换视频时残留上一个视频的参数。
        defaults = self._default_config_dict()
        merged = {
            **(defaults.get(clip_key) or {}),
            **clip,
            **defaults,
            **data,
        }
        for name, value in merged.items():
            widget = self.widgets.get(name)
            if widget is None or value is None:
                continue
            widget.blockSignals(True)
            try:
                if isinstance(widget, QCheckBox):
                    widget.setChecked(bool(value))
                elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                    widget.setValue(value)
            finally:
                widget.blockSignals(False)

    def reset(self) -> None:
        self.apply(self._default_config_dict())
