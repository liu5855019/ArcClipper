# codes/ui/params_panel.py
# 参数面板：所有可调参数集中在这里，读写 PipelineConfig 的 dict 形式。
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline.config import ClipParams, PipelineConfig
from codes.pipeline.paths import default_action_model, default_detect_model


class ParamsPanel(QScrollArea):
    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.widgets: dict[str, QWidget] = {}
        # 配置项标题 -> QLabel；用来统一挂悬停注释。
        self.labels: dict[str, QLabel] = {}
        # 需要跟着「编辑 / 只读」一起切换的额外按钮（模型浏览…）。
        self._browse_buttons: list[QPushButton] = []
        self._editable = True

        body = QWidget()
        outer = QVBoxLayout(body)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)

        outer.addWidget(self._build_basic())
        outer.addWidget(self._build_clip())
        outer.addWidget(self._build_models())
        outer.addStretch(1)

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

        self.widgets["imgsz"] = self._spin(320, 1920, 1280, step=32, suffix=" px")
        self.widgets["imgsz"].setToolTip("YOLO 推理尺寸。1280 为默认值，降低可提速。")
        self._add_row(form, "imgsz", "推理尺寸", self.widgets["imgsz"])

        self.widgets["conf"] = self._dspin(0.05, 0.95, 0.30, step=0.05, decimals=2)
        self.widgets["conf"].setToolTip("检测框置信度阈值，低于它的框会被丢弃。")
        self._add_row(form, "conf", "置信度阈值", self.widgets["conf"])

        self.widgets["vote_window"] = self._spin(1, 31, 7, suffix=" 帧")
        self.widgets["vote_window"].setToolTip("帧状态滑动投票窗口，越大越平滑但反应越慢。")
        self._add_row(form, "vote_window", "投票窗口", self.widgets["vote_window"])

        self.widgets["resize_width"] = self._spin(160, 1920, 640, step=80, suffix=" px")
        self.widgets["resize_width"].setToolTip("生成标注视频时的缩放宽度。")
        self._add_row(form, "resize_width", "标注视频宽度", self.widgets["resize_width"])

        return box

    def _build_clip(self) -> QGroupBox:
        box = QGroupBox("回合切分")
        form = QFormLayout(box)

        fields = [
            ("serve_head_seconds", "发球前额外保留", "发球开始前再多留的秒数。"),
            ("no_fire_head_seconds", "无发球时提前量", "没检测到发球时，从打球开始前保留的秒数。"),
            ("play_tail_seconds", "打球后保留", "打球结束后再多留的秒数。"),
            ("max_fire_seconds", "最大发球时长", "从打球开始往前，发球段最多保留多长。"),
            ("play_min_seconds", "有效回合最短时长", "连续打球短于这个时长会被当成误检丢掉。"),
            ("fire_play_gap_seconds", "发球→击球最大间隔", "发球结束到打球开始超过这个间隔，就不算同一回合。"),
            ("pre_min_seconds", "前奏段最短时长", "没检测到发球时，紧邻的『准备打球』至少持续多久才并进回合。"),
        ]
        for name, label, tip in fields:
            widget = self._dspin(0.0, 60.0, getattr(ClipParams(), name), step=0.5, decimals=1, suffix=" s")
            widget.setToolTip(tip)
            self.widgets[name] = widget
            self._add_row(form, name, label, widget)

        return box

    def _build_models(self) -> QGroupBox:
        box = QGroupBox("模型与运行")
        form = QFormLayout(box)

        self.widgets["detect_model"] = QLineEdit()
        self.widgets["detect_model"].setToolTip("yolo26n.pt 人物检测模型；只检测 person，再按选区筛选运动员。")
        self._add_row(
            form, "detect_model", "检测模型",
            self._file_row(self.widgets["detect_model"], "选择检测模型"),
            self.widgets["detect_model"].toolTip(),
        )

        self.widgets["action_model"] = QLineEdit()
        self.widgets["action_model"].setToolTip("球员动作分类模型（乒乓球左推右攻等动作标签）。")
        self._add_row(
            form, "action_model", "动作模型",
            self._file_row(self.widgets["action_model"], "选择动作模型"),
            self.widgets["action_model"].toolTip(),
        )

        self.widgets["annotate"] = QCheckBox("生成标注视频（人物框 / 选区 / 动作，较慢）")
        self.widgets["annotate"].setToolTip("勾选后生成带人物框、选区、动作标签的标注视频，速度较慢。")
        form.addRow(self.widgets["annotate"])

        self.widgets["save_segments"] = QCheckBox("保留每个回合的分段文件")
        self.widgets["save_segments"].setToolTip(
            "勾选：合成后保留 segments 里的分段，可在任务详情里逐段播放/删除；"
            "不勾选：合成成片后删除分段。"
        )
        form.addRow(self.widgets["save_segments"])

        return box

    # ------------------------------------------------------------------
    def _add_row(self, form: QFormLayout, name: str, text: str, widget: QWidget,
                 tip: str | None = None) -> None:
        """加一行配置：标题也要能悬停看注释（默认复用控件上的 tooltip）。"""
        label = QLabel(text)
        tip = widget.toolTip() if tip is None else tip
        if tip:
            label.setToolTip(tip)
        self.labels[name] = label
        form.addRow(label, widget)

    def set_editable(self, editable: bool) -> None:
        """只读 / 编辑切换：只灰掉输入控件，滚动和标题仍然可用。"""
        self._editable = bool(editable)
        for widget in self.widgets.values():
            widget.setEnabled(self._editable)
        for button in self._browse_buttons:
            button.setEnabled(self._editable)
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

    def _file_row(self, edit: QLineEdit, title: str) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(edit, 1)

        button = QPushButton("浏览…")
        button.setAutoDefault(False)
        button.clicked.connect(lambda: self._browse(edit, title))
        layout.addWidget(button)
        self._browse_buttons.append(button)
        edit.textChanged.connect(self.changed)
        return container

    def _browse(self, edit: QLineEdit, title: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, title, edit.text() or "", "PyTorch 模型 (*.pt *.pth);;所有文件 (*.*)"
        )
        if path:
            edit.setText(path)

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
            elif isinstance(widget, QLineEdit):
                data[name] = widget.text().strip()

        clip_fields = {name: data.pop(name) for name in ClipParams.__dataclass_fields__}
        data["clip"] = clip_fields
        return data

    def apply(self, data: dict) -> None:
        data = {key: value for key, value in dict(data or {}).items() if value is not None}
        clip = dict(data.pop("clip", {}) or {})
        # 没写进任务配置的字段回退到默认值，避免切换视频时残留上一个视频的参数。
        defaults = PipelineConfig().to_dict()
        defaults["detect_model"] = str(default_detect_model())
        defaults["action_model"] = str(default_action_model())
        defaults["annotate"] = False
        defaults["save_segments"] = True
        merged = {
            **(defaults.get("clip") or {}),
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
                elif isinstance(widget, QLineEdit):
                    widget.setText(str(value))
            finally:
                widget.blockSignals(False)

    def reset(self) -> None:
        defaults = PipelineConfig().to_dict()
        defaults["detect_model"] = str(default_detect_model())
        defaults["action_model"] = str(default_action_model())
        defaults["annotate"] = False
        defaults["save_segments"] = True
        self.apply(defaults)
