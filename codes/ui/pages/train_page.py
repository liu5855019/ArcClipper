# codes/ui/pages/train_page.py
# 训练页按运动项目分成两套独立页面：「乒乓球训练」「羽毛球训练」。
# 每套页面内部保留两个标签页：
# 1) 训练数据集：乒乓球只扫描 {输出目录}/tt_datasets/*_dataset，
#    羽毛球只扫描 {输出目录}/bmt_datasets/*_dataset，指定哪些视频作为验证集，
#    一次性生成对应项目持久化的 {输出目录}/training/<sport>/dataset；
#    生成后编辑器隐藏，只展示只读摘要；
# 2) 训练参数与日志：设置训练参数、启动/取消训练、查看结果和详细日志；
#    点击「开始训练」并通过校验后按项目保存到 settings.json，下次启动自动加载。
# 每个项目统一在 {输出目录}/training/<sport>/ 下：dataset/、prepare/<时间>/、<训练时间>/；
# 旧版 training_data / training_prepare / training 根目录数据会复制到乒乓球目录；
# 两个项目的数据集、参数、日志、训练结果互相独立，同一时间只允许一套训练运行；
# 训练保留 best.pt（Top-1 最佳）与 best_macro_f1.pt（Macro-F1 最佳），
# 不会自动替换 models/tt_action.pt 或 models/badminton_action.pt。

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.pipeline.export_dataset import (
    ACTION_ZH,
    dataset_root,
)
from codes.pipeline.paths import (
    default_badminton_action_model,
    default_train_base_model,
    default_tt_action_model,
)
from codes.pipeline.task import (
    SPORT_BADMINTON,
    SPORT_TABLE_TENNIS,
    SPORTS,
    normalize_sport,
    sport_label,
)
from codes.pipeline.train_action import (
    DEFAULT_ACCUMULATE,
    DEFAULT_BATCH,
    DEFAULT_COS_LR,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_IMGSZ,
    DEFAULT_LR0,
    DEFAULT_PATIENCE,
    DEFAULT_WEIGHT_DECAY,
    DEFAULT_WORKERS,
    MAX_AUGMENT_PER_IMAGE,
    MAX_REDUCE_RATIO,
    actions_for_sport,
    delete_prepared_dataset,
    ensure_training_layout,
    fmt_percent,
    load_prepared_dataset,
    new_prepare_dir,
    new_run_dir,
    plan_problem,
    plan_split,
    prepared_dataset_dir,
    recommended_ratios_for_sport,
    scan_datasets,
)
from codes.ui.core.common import STATUS_COLORS, _fmt_duration, _page_header
from codes.ui.core.worker_client import PipelineProcess

# 训练参数按运动项目分别保存在 settings.json 中。
TRAIN_PARAMS_SETTING_KEYS = {
    SPORT_TABLE_TENNIS: "train_params",
    SPORT_BADMINTON: "badminton_train_params",
}
DEFAULT_TRAIN_DEVICE = "auto"
_TRAIN_DEVICE_VALUES = {"auto", "cpu", "gpu"}


def _coerce_train_int(
    value: object, default: int, minimum: int, maximum: int
) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, min(maximum, number))


def _coerce_train_float(
    value: object, default: float, minimum: float, maximum: float
) -> float:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(number):
        return default
    return max(minimum, min(maximum, number))


def _coerce_train_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off", ""}:
            return False
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _normalize_train_device(value: object) -> str:
    text = str(value or "").strip().lower()
    return text if text in _TRAIN_DEVICE_VALUES else DEFAULT_TRAIN_DEVICE


# 与数据集统计弹窗一致：占训练集比例高于/低于推荐 5 个百分点以上分别标红/标蓝，
# 差值在 5 个百分点以内标绿。
_RATIO_GAP = 0.05
_RATIO_STYLES = {
    "high": ("#cf222e", "#ffebe9"),
    "low": ("#0969da", "#ddf4ff"),
    "ok": ("#1a7f37", "#dafbe1"),
}


def _ratio_label_style(ratio: float, recommended: float) -> str:
    diff = ratio - recommended
    if diff > _RATIO_GAP:
        state = "high"
    elif diff < -_RATIO_GAP:
        state = "low"
    else:
        state = "ok"
    color, background = _RATIO_STYLES[state]
    return (
        f"color:{color}; background:{background}; "
        "font-weight:bold; padding:1px 3px;"
    )


def _format_counts(
    counts: dict | None, sport: str = SPORT_TABLE_TENNIS
) -> str:
    counts = counts or {}
    total = sum(int(value or 0) for value in counts.values())
    parts = []
    for action in actions_for_sport(sport):
        count = int(counts.get(action) or 0)
        if count > 0:
            percent = f"{count * 100.0 / total:.1f}%" if total > 0 else "0.0%"
            parts.append(f"{ACTION_ZH.get(action, action)} {count}（{percent}）")
    return " · ".join(parts) if parts else "无"


_TRAIN_SPORT_TITLES = {
    SPORT_TABLE_TENNIS: "乒乓球训练",
    SPORT_BADMINTON: "羽毛球训练",
}


def _sport_action_model_text(sport: str) -> str:
    """训练结果手动替换时对应的动作模型相对路径。"""
    target = (
        default_badminton_action_model()
        if normalize_sport(sport) == SPORT_BADMINTON
        else default_tt_action_model()
    )
    return f"models/{target.name}"


class TrainSportPanel(QWidget):
    """单个运动项目的训练页面：独立的数据集、参数、日志与结果。"""

    def __init__(self, owner: TrainPageMixin, sport: str) -> None:
        super().__init__(owner)
        self.owner = owner
        self.sport = normalize_sport(sport)
        self._init_train_state()
        self._build_ui()

    # ------------------------------------------------------------------
    # 与主窗口共享的接口
    # ------------------------------------------------------------------
    def _out_root(self) -> str:
        return self.owner._out_root()

    def _actions(self) -> tuple[str, ...]:
        return actions_for_sport(self.sport)

    def _recommended_ratios(self) -> dict[str, float]:
        return recommended_ratios_for_sport(self.sport)

    @property
    def worker(self):
        return self.owner.worker

    @property
    def train_worker(self):
        return self.owner.train_worker

    @property
    def progress(self):
        return self.owner.progress

    @property
    def _closing(self) -> bool:
        return self.owner._closing

    def _update_actions(self) -> None:
        self.owner._update_actions()

    def _update_train_actions(self) -> None:
        self.owner._update_train_actions()

    def _set_footer_status(self, text: str, color: str | None = None) -> None:
        self.owner._set_footer_status(text, color)

    def is_training_running(self) -> bool:
        return self.owner.is_training_running()

    def _is_active_job(self) -> bool:
        return self.owner._train_active_panel is self

    def refresh_datasets(self) -> None:
        self._refresh_train_datasets()

    def update_actions(self) -> None:
        self._update_train_actions()

    def handle_event(self, event: dict) -> None:
        self._on_train_event(event)

    def handle_finished(self, code: int) -> None:
        self._refresh_train_log_view()
        if self._train_job_kind == "prepare":
            self._on_prepare_finished(code)
        else:
            self._on_training_finished(code)

    def _init_train_state(self) -> None:
        """单个运动项目训练页的界面状态；训练进程由主窗口共享。"""
        self._train_datasets: list[dict] = []
        self._train_plan: dict | None = None
        self._train_scan_error = ""
        self._prepared_meta: dict | None = None
        self._train_table_updating = False
        self._augment_ratios_custom: dict[str, float] | None = None
        self._augment_updating = False
        self._train_job_kind: str | None = None
        self._train_job_root: Path | None = None
        self._prepare_result: dict | None = None
        self._train_cancel_requested = False
        self._train_run_dir: Path | None = None
        self._train_log_path: Path | None = None
        self._train_best: Path | None = None
        self._train_best_macro: Path | None = None
        self._train_result: dict | None = None
        self._train_error: str | None = None
        self._train_error_traceback = ""
        self._train_started_at = 0.0
        self._train_build_mark: tuple[float, int] | None = None
        self._train_epoch_mark: tuple[float, int] | None = None
        self._train_epoch_current = 0
        self._train_epoch_total = DEFAULT_EPOCHS
        self._train_footer_text = ""
        self._train_footer_color: str | None = None
        self._train_progress_value = 0

    # ==================================================================
    # 页面
    # ==================================================================
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)

        self.train_tabs = QTabWidget()
        self.train_tabs.addTab(self._build_train_dataset_tab(), "训练数据集")
        self.train_tabs.addTab(self._build_train_params_tab(), "训练参数与日志")
        layout.addWidget(self.train_tabs, 1)

    def _build_train_dataset_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)

        self.train_dataset_stack = QStackedWidget()
        self.train_editor_widget = self._build_train_dataset_editor()
        self.train_prepared_widget = self._build_train_prepared_summary()
        self.train_dataset_stack.addWidget(self.train_editor_widget)
        self.train_dataset_stack.addWidget(self.train_prepared_widget)
        layout.addWidget(self.train_dataset_stack, 1)
        return tab

    def _build_train_dataset_editor(self) -> QWidget:
        box = QGroupBox("选择验证视频")
        layout = QVBoxLayout(box)

        top = QHBoxLayout()
        self.train_dir_label = QLabel("")
        self.train_dir_label.setStyleSheet("color:#6e7781;")
        self.train_dir_label.setWordWrap(True)
        self.train_dir_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.train_dir_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        top.addWidget(self.train_dir_label, 1)
        self.train_select_all_btn = QPushButton("全选验证")
        self.train_select_all_btn.setToolTip("把所有可训练视频都勾选为验证视频（还需至少取消一个作为训练视频）。")
        self.train_select_all_btn.clicked.connect(self._select_all_validation)
        top.addWidget(self.train_select_all_btn)
        self.train_clear_btn = QPushButton("清空验证")
        self.train_clear_btn.clicked.connect(self._clear_validation_selection)
        top.addWidget(self.train_clear_btn)
        self.train_refresh_btn = QPushButton("刷新列表")
        self.train_refresh_btn.clicked.connect(self._refresh_train_datasets)
        top.addWidget(self.train_refresh_btn)
        layout.addLayout(top)

        self.train_table = QTableWidget(0, 5)
        self.train_table.setHorizontalHeaderLabels(["验证", "数据集", "图片", "类别分布", "状态"])
        self.train_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.train_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.train_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.train_table.verticalHeader().setVisible(False)
        self.train_table.verticalHeader().setDefaultSectionSize(28)
        self.train_table.setAlternatingRowColors(True)
        self.train_table.setShowGrid(False)
        self.train_table.setMinimumHeight(180)
        header = self.train_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.train_table.setColumnWidth(0, 50)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        self.train_table.setColumnWidth(3, 420)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        header.setToolTip(
            "勾选「验证」列的视频整体作为验证集，其余可训练视频进入训练集；"
            "拖动表头分隔线可以调整「类别分布」列的宽度。"
        )
        self.train_table.itemChanged.connect(self._on_train_item_changed)
        layout.addWidget(self.train_table, 1)

        self.train_preview = QLabel("")
        self.train_preview.setWordWrap(True)
        self.train_preview.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.train_preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.train_preview.setStyleSheet("color:#57606a;")
        layout.addWidget(self.train_preview)

        layout.addWidget(self._build_train_augment_box())

        bottom = QHBoxLayout()
        note = QLabel(
            "所有可训练的视频数据集都会合并进整理结果：勾选「验证」的视频进入验证集，"
            "其余进入训练集；只有一个可训练视频时按类别自动划分验证集。"
        )
        note.setStyleSheet("color:#8c959f; font-size:11px;")
        note.setWordWrap(True)
        note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bottom.addWidget(note, 1)
        self.train_build_btn = QPushButton("生成训练数据集")
        self.train_build_btn.setMinimumHeight(34)
        self.train_build_btn.clicked.connect(self._start_prepare_dataset)
        bottom.addWidget(self.train_build_btn)
        layout.addLayout(bottom)
        return box

    def _build_train_augment_box(self) -> QGroupBox:
        box = QGroupBox()
        layout = QVBoxLayout(box)
        layout.setSpacing(8)

        title = QLabel("训练集类别平衡（属性增强 / 减少图片）")
        title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        title.setToolTip(
            "1. 只写入整理后的训练集，不改动 tt_datasets / bmt_datasets 源图；验证集保留全量。\n"
            "2. 增强只做亮度/对比度/饱和度/色相/轻微模糊噪点等属性变化。\n"
            "3. 生成时按固定随机种子均匀分给不同原图。"
        )
        title.setStyleSheet("font-weight:600;")
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        headers = ("类别", "当前", "调整比例", "调整后", "占训练集", "推荐比例")
        for column, text in enumerate(headers):
            header = QLabel(text)
            header.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            header.setStyleSheet("color:#8c959f; font-size:11px;")
            header.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                if column == 0
                else Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            grid.addWidget(header, 0, column)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Plain)
        line.setStyleSheet("color:#d8dee4;")
        grid.addWidget(line, 1, 0, 1, len(headers) + 1)

        self.train_augment_current_labels: dict[str, QLabel] = {}
        self.train_augment_after_labels: dict[str, QLabel] = {}
        self.train_augment_percent_labels: dict[str, QLabel] = {}
        self.train_augment_spinboxes: dict[str, QDoubleSpinBox] = {}
        actions = self._actions()
        recommended_ratios = self._recommended_ratios()
        for row, action in enumerate(actions, start=2):
            name = QLabel(ACTION_ZH.get(action, action))
            name.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            name.setStyleSheet("font-weight:600; color:#24292f;")
            current = QLabel("-")
            current.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            current.setStyleSheet("color:#57606a;")
            current.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            spin = QDoubleSpinBox()
            spin.setDecimals(1)
            spin.setRange(
                -float(MAX_REDUCE_RATIO * 100),
                float(MAX_AUGMENT_PER_IMAGE * 100),
            )
            spin.setSingleStep(3.0)
            spin.setSuffix("%")
            spin.setKeyboardTracking(False)
            spin.setValue(0.0)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            spin.setMinimumWidth(92)
            spin.setToolTip(
                "正数：生成属性增强副本，最多 +100%（每张原图 +1 个变体），"
                "50% 表示约一半原图各 +1 个；负数：减少该类别训练图片，"
                "例如 -20% 表示删除约 20%，最多 -100%，且至少保留 1 张。"
            )
            spin.valueChanged.connect(self._on_augment_ratio_changed)
            after = QLabel("-")
            after.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            after.setStyleSheet("color:#57606a;")
            after.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            percent = QLabel("-")
            percent.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            percent.setStyleSheet("color:#57606a;")
            percent.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            recommended = QLabel(
                fmt_percent(recommended_ratios.get(action, 0.0))
            )
            recommended.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            recommended.setStyleSheet("color:#57606a;")
            recommended.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self.train_augment_current_labels[action] = current
            self.train_augment_after_labels[action] = after
            self.train_augment_percent_labels[action] = percent
            self.train_augment_spinboxes[action] = spin
            grid.addWidget(name, row, 0)
            grid.addWidget(current, row, 1)
            grid.addWidget(spin, row, 2)
            grid.addWidget(after, row, 3)
            grid.addWidget(percent, row, 4)
            grid.addWidget(recommended, row, 5)
        # 前面的列保持紧凑靠左，多余宽度放到最后一列右侧的空白列。
        grid.setColumnStretch(len(headers), 1)
        self.train_augment_reset_btn = QPushButton("重置调整比例")
        self.train_augment_reset_btn.setToolTip(
            "把所有类别的调整比例恢复为当前推荐比例。"
        )
        self.train_augment_reset_btn.clicked.connect(self._reset_augment_ratios)
        grid.addWidget(
            self.train_augment_reset_btn,
            len(actions) + 1,
            len(headers),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        layout.addLayout(grid)
        return box

    def _build_train_prepared_summary(self) -> QWidget:
        box = QGroupBox("训练数据集（已整理）")
        layout = QVBoxLayout(box)

        top = QHBoxLayout()
        self.train_prepared_dir_label = QLabel("")
        self.train_prepared_dir_label.setStyleSheet("color:#6e7781;")
        self.train_prepared_dir_label.setWordWrap(True)
        self.train_prepared_dir_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.train_prepared_dir_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        top.addWidget(self.train_prepared_dir_label, 1)
        self.train_open_dataset_btn = QPushButton("打开数据集目录")
        self.train_open_dataset_btn.clicked.connect(self._open_train_dataset_dir)
        top.addWidget(self.train_open_dataset_btn)
        layout.addLayout(top)

        self.train_prepared_summary = QLabel("")
        self.train_prepared_summary.setWordWrap(True)
        self.train_prepared_summary.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.train_prepared_summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.train_prepared_summary.setStyleSheet("color:#57606a;")
        layout.addWidget(self.train_prepared_summary, 1)

        bottom = QHBoxLayout()
        note = QLabel(
            "已整理的训练数据集会持久保存，后续训练直接复用，不再重复整理。"
            "加入新导出的数据集或更改验证视频时，可重新整理（只删除整理结果，不影响导出数据集里的源图片）。"
        )
        note.setStyleSheet("color:#8c959f; font-size:11px;")
        note.setWordWrap(True)
        note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bottom.addWidget(note, 1)
        self.train_reset_dataset_btn = QPushButton("重新整理数据集…")
        self.train_reset_dataset_btn.clicked.connect(self._reset_train_dataset)
        bottom.addWidget(self.train_reset_dataset_btn)
        layout.addLayout(bottom)
        return box

    def _build_train_params_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)

        self.train_prepared_hint = QLabel("")
        self.train_prepared_hint.setWordWrap(True)
        self.train_prepared_hint.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.train_prepared_hint.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.train_prepared_hint.setStyleSheet("color:#9a6700;")
        layout.addWidget(self.train_prepared_hint)

        layout.addLayout(self._build_train_bottom(), 1)
        return tab

    def _build_train_bottom(self) -> QHBoxLayout:
        bottom = QHBoxLayout()
        bottom.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(self._build_train_params_box())

        actions = QHBoxLayout()
        self.train_start_btn = QPushButton("开始训练")
        self.train_start_btn.setMinimumHeight(36)
        self.train_start_btn.clicked.connect(self._start_training)
        actions.addWidget(self.train_start_btn)
        self.train_cancel_btn = QPushButton("取消")
        self.train_cancel_btn.clicked.connect(self._cancel_training)
        self.train_cancel_btn.setEnabled(False)
        actions.addWidget(self.train_cancel_btn)
        actions.addStretch(1)
        left.addLayout(actions)

        left.addWidget(self._build_train_result_box())
        left.addStretch(1)
        bottom.addLayout(left, 1)

        bottom.addWidget(self._build_train_log_box(), 1)
        return bottom

    def _build_train_params_box(self) -> QGroupBox:
        box = QGroupBox("训练参数")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        self.train_epochs = QSpinBox()
        self.train_epochs.setRange(1, 1000)
        self.train_epochs.setValue(DEFAULT_EPOCHS)
        self.train_epochs.setToolTip("训练总轮数。")

        self.train_imgsz = QSpinBox()
        self.train_imgsz.setRange(160, 1920)
        self.train_imgsz.setSingleStep(32)
        self.train_imgsz.setValue(DEFAULT_IMGSZ)
        self.train_imgsz.setToolTip("输入图像边长。")

        self.train_batch = QSpinBox()
        self.train_batch.setRange(1, 512)
        self.train_batch.setValue(DEFAULT_BATCH)
        self.train_batch.setToolTip(
            "批大小；与梯度累积相乘得到有效批大小；显存/内存不足时调小。"
        )

        self.train_accumulate = QSpinBox()
        self.train_accumulate.setRange(1, 64)
        self.train_accumulate.setValue(DEFAULT_ACCUMULATE)
        self.train_accumulate.setToolTip(
            "梯度累积步数；有效批大小 = 批大小 × 梯度累积（默认 16 × 2 = 32）。"
        )

        self.train_dropout = QDoubleSpinBox()
        self.train_dropout.setDecimals(2)
        self.train_dropout.setRange(0.0, 0.9)
        self.train_dropout.setSingleStep(0.05)
        self.train_dropout.setValue(DEFAULT_DROPOUT)
        self.train_dropout.setKeyboardTracking(False)
        self.train_dropout.setToolTip(
            "分类头 Dropout 概率；默认 0.1，用于抑制当前训练集上的过拟合。"
        )

        self.train_weight_decay = QDoubleSpinBox()
        self.train_weight_decay.setDecimals(5)
        self.train_weight_decay.setRange(0.0, 1.0)
        self.train_weight_decay.setSingleStep(0.0005)
        self.train_weight_decay.setValue(DEFAULT_WEIGHT_DECAY)
        self.train_weight_decay.setKeyboardTracking(False)
        self.train_weight_decay.setToolTip(
            "AdamW 权重衰减；默认 0.001，配合 Dropout 抑制过拟合。"
        )

        self.train_lr0 = QDoubleSpinBox()
        self.train_lr0.setDecimals(4)
        self.train_lr0.setRange(0.0001, 1.0)
        self.train_lr0.setSingleStep(0.001)
        self.train_lr0.setValue(DEFAULT_LR0)
        self.train_lr0.setKeyboardTracking(False)
        self.train_lr0.setToolTip(
            "初始学习率；默认 0.001，对齐 run.py 在 optimizer=auto 下的实际生效学习率。"
        )

        self.train_patience = QSpinBox()
        self.train_patience.setRange(0, 1000)
        self.train_patience.setValue(DEFAULT_PATIENCE)
        self.train_patience.setToolTip("连续多少轮验证指标没有提升就提前停止；0 表示不早停。")

        self.train_workers = QSpinBox()
        self.train_workers.setRange(0, 32)
        self.train_workers.setValue(DEFAULT_WORKERS)
        self.train_workers.setToolTip("数据加载线程数；Windows 下如遇问题可调为 0。")

        self.train_cos_lr = QCheckBox("开启")
        self.train_cos_lr.setChecked(DEFAULT_COS_LR)
        self.train_cos_lr.setToolTip("开启余弦学习率衰减，让后期训练更稳定。")

        self.train_device = QComboBox()
        self.train_device.addItem("自动（GPU 优先）", "auto")
        self.train_device.addItem("CPU", "cpu")
        self.train_device.addItem("GPU 0（需 CUDA）", "gpu")
        self.train_device.setToolTip("自动：当前 torch 支持 CUDA 时用 GPU，否则用 CPU。")

        fields = [
            ("训练轮数", self.train_epochs, 0, 0),
            ("图像尺寸", self.train_imgsz, 0, 1),
            ("批大小", self.train_batch, 1, 0),
            ("学习率 lr0", self.train_lr0, 1, 1),
            ("早停耐心", self.train_patience, 2, 0),
            ("工作线程", self.train_workers, 2, 1),
            ("设备", self.train_device, 3, 0),
            ("余弦学习率", self.train_cos_lr, 3, 1),
            ("梯度累积", self.train_accumulate, 4, 0),
            ("Dropout", self.train_dropout, 4, 1),
            ("权重衰减", self.train_weight_decay, 5, 0),
        ]
        for label_text, widget, row, col in fields:
            grid.addWidget(QLabel(label_text), row, col * 2)
            grid.addWidget(widget, row, col * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        grid.addWidget(QLabel("基础模型"), 6, 0)
        self.train_model_label = QLabel(str(default_train_base_model()))
        self.train_model_label.setWordWrap(True)
        self.train_model_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.train_model_label.setStyleSheet("color:#57606a;")
        self.train_model_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.train_model_label.setToolTip(
            f"{default_train_base_model()}\n"
            "固定使用 yolo26n-cls.pt 作为训练起点；训练结果只输出到当前项目的训练目录，"
            f"不会覆盖 {_sport_action_model_text(self.sport)}。"
        )
        grid.addWidget(self.train_model_label, 6, 1, 1, 3)

        note = QLabel(
            "基础模型固定为 yolo26n-cls.pt，不可修改；训练保留 Top-1 最佳 best.pt "
            "与 Macro-F1 最佳 best_macro_f1.pt。"
            "优化器固定 AdamW；数据增强固定为 run.py 预设。"
        )
        note.setStyleSheet("color:#8c959f; font-size:11px;")
        note.setWordWrap(True)
        note.setToolTip(
            "优化器：AdamW（使学习率 lr0 生效；参考 run.py 实际有效学习率约 0.0011）\n"
            "数据增强：randaugment，translate 0.1，scale 0.2，degrees 5°，"
            "shear 1，erasing 0，perspective 0，fliplr 0.5，flipud 0，"
            "hsv_h 0.015，hsv_s 0.7，hsv_v 0.4"
        )
        grid.addWidget(note, 7, 0, 1, 4)
        return box

    # ==================================================================
    # 训练参数持久化
    # ==================================================================
    def train_params_setting_key(self) -> str:
        return TRAIN_PARAMS_SETTING_KEYS[self.sport]

    def _collect_train_params(self) -> dict:
        return {
            "epochs": int(self.train_epochs.value()),
            "imgsz": int(self.train_imgsz.value()),
            "batch": int(self.train_batch.value()),
            "accumulate": int(self.train_accumulate.value()),
            "dropout": float(self.train_dropout.value()),
            "weight_decay": float(self.train_weight_decay.value()),
            "lr0": float(self.train_lr0.value()),
            "patience": int(self.train_patience.value()),
            "workers": int(self.train_workers.value()),
            "cos_lr": bool(self.train_cos_lr.isChecked()),
            "device": str(
                self.train_device.currentData() or DEFAULT_TRAIN_DEVICE
            ),
        }

    def apply_train_params(self, stored: object) -> None:
        if isinstance(stored, str):
            try:
                stored = json.loads(stored)
            except (TypeError, ValueError):
                stored = {}
        if not isinstance(stored, dict):
            stored = {}

        int_fields = (
            ("epochs", self.train_epochs, DEFAULT_EPOCHS),
            ("imgsz", self.train_imgsz, DEFAULT_IMGSZ),
            ("batch", self.train_batch, DEFAULT_BATCH),
            ("accumulate", self.train_accumulate, DEFAULT_ACCUMULATE),
            ("patience", self.train_patience, DEFAULT_PATIENCE),
            ("workers", self.train_workers, DEFAULT_WORKERS),
        )
        for name, widget, default in int_fields:
            widget.setValue(
                _coerce_train_int(
                    stored.get(name),
                    default,
                    widget.minimum(),
                    widget.maximum(),
                )
            )

        float_fields = (
            ("dropout", self.train_dropout, DEFAULT_DROPOUT),
            ("weight_decay", self.train_weight_decay, DEFAULT_WEIGHT_DECAY),
            ("lr0", self.train_lr0, DEFAULT_LR0),
        )
        for name, widget, default in float_fields:
            widget.setValue(
                _coerce_train_float(
                    stored.get(name),
                    default,
                    widget.minimum(),
                    widget.maximum(),
                )
            )

        self.train_cos_lr.setChecked(
            _coerce_train_bool(stored.get("cos_lr"), DEFAULT_COS_LR)
        )
        device = _normalize_train_device(
            stored.get("device", DEFAULT_TRAIN_DEVICE)
        )
        index = self.train_device.findData(device)
        self.train_device.setCurrentIndex(max(index, 0))

    def _build_train_result_box(self) -> QGroupBox:
        box = QGroupBox("训练结果")
        layout = QVBoxLayout(box)
        self.train_result_label = QLabel(
            "训练完成后在这里显示 best.pt（Top-1 最佳）与 best_macro_f1.pt（Macro-F1 最佳）；"
            f"需要时手动复制到 {_sport_action_model_text(self.sport)}。"
        )
        self.train_result_label.setWordWrap(True)
        self.train_result_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.train_result_label.setStyleSheet("color:#57606a;")
        self.train_result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.train_result_label)

        row = QHBoxLayout()
        self.train_open_dir_btn = QPushButton("打开训练目录")
        self.train_open_dir_btn.clicked.connect(self._open_train_dir)
        row.addWidget(self.train_open_dir_btn)
        row.addStretch(1)
        self.train_copy_model_btn = QPushButton("复制 Top-1 路径")
        self.train_copy_model_btn.setToolTip("复制 best.pt（Top-1 最佳）的完整路径到剪贴板。")
        self.train_copy_model_btn.clicked.connect(self._copy_train_model_path)
        row.addWidget(self.train_copy_model_btn)
        self.train_copy_macro_model_btn = QPushButton("复制 Macro-F1 路径")
        self.train_copy_macro_model_btn.setToolTip(
            "复制 best_macro_f1.pt（Macro-F1 最佳）的完整路径到剪贴板。"
        )
        self.train_copy_macro_model_btn.clicked.connect(
            self._copy_train_macro_model_path
        )
        row.addWidget(self.train_copy_macro_model_btn)
        layout.addLayout(row)
        return box

    def _build_train_log_box(self) -> QGroupBox:
        box = QGroupBox("训练日志")
        layout = QVBoxLayout(box)
        self.train_log_path_label = QLabel("")
        self.train_log_path_label.setStyleSheet("color:#8c959f; font-size:11px;")
        self.train_log_path_label.setWordWrap(True)
        self.train_log_path_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        layout.addWidget(self.train_log_path_label)
        self.train_log = QPlainTextEdit()
        self.train_log.setReadOnly(True)
        self.train_log.setFont(QFont("Consolas", 9))
        self.train_log.setPlaceholderText("整理训练数据集或开始训练后，日志会写入对应目录并显示在这里。")
        layout.addWidget(self.train_log, 1)
        return box

    # ==================================================================
    # 数据集列表与验证视频选择
    # ==================================================================
    def _train_root_dir(self) -> Path:
        root = Path(self._out_root()).expanduser()
        try:
            return root.resolve()
        except OSError:
            return root

    def _usable_train_datasets(self) -> list[dict]:
        return [dataset for dataset in self._train_datasets if dataset.get("usable")]

    def _augment_ratio_override(self) -> dict[str, float] | None:
        if self._augment_ratios_custom is None:
            return None
        return {
            action: max(
                -float(MAX_REDUCE_RATIO),
                min(
                    float(MAX_AUGMENT_PER_IMAGE),
                    float(self._augment_ratios_custom.get(action, 0.0)),
                ),
            )
            for action in self._actions()
        }

    def _on_augment_ratio_changed(self, _value: float) -> None:
        if self._augment_updating:
            return
        if self.is_training_running() or self._prepared_meta is not None:
            return
        self._augment_ratios_custom = {
            action: self.train_augment_spinboxes[action].value() / 100.0
            for action in self._actions()
        }
        self._update_train_preview()

    def _reset_augment_ratios(self) -> None:
        if self.is_training_running() or self._prepared_meta is not None:
            return
        self._augment_ratios_custom = None
        self._update_train_preview()

    def _sync_augment_controls(self, augment: dict | None) -> None:
        if not hasattr(self, "train_augment_spinboxes"):
            return
        actions = self._actions()
        recommended_ratios = self._recommended_ratios()
        self._augment_updating = True
        try:
            if not isinstance(augment, dict):
                for action in actions:
                    self.train_augment_current_labels[action].setText("-")
                    self.train_augment_after_labels[action].setText("-")
                    self.train_augment_after_labels[action].setStyleSheet(
                        "color:#57606a;"
                    )
                    self.train_augment_percent_labels[action].setText("-")
                    self.train_augment_percent_labels[action].setStyleSheet(
                        "color:#57606a;"
                    )
                    self.train_augment_spinboxes[action].setEnabled(False)
                if hasattr(self, "train_augment_reset_btn"):
                    self.train_augment_reset_btn.setEnabled(False)
                return
            ratios = augment.get("ratios") or {}
            before = augment.get("before") or {}
            after = augment.get("after") or {}
            total_after = sum(
                max(0, int(after.get(action) or 0)) for action in actions
            )
            editable = not self.is_training_running() and self._prepared_meta is None
            for action in actions:
                count = int(before.get(action) or 0)
                ratio = float(ratios.get(action) or 0.0)
                after_count = int(after.get(action) or count)
                delta = after_count - count
                percent = (
                    round(after_count * 100.0 / total_after) if total_after > 0 else 0
                )
                self.train_augment_current_labels[action].setText(
                    str(count) if count > 0 else "-"
                )
                after_text = str(after_count) if count > 0 else "-"
                if delta > 0:
                    after_text += f" (+{delta})"
                    color = "#1a7f37"
                elif delta < 0:
                    after_text += f" (-{abs(delta)})"
                    color = "#cf222e"
                else:
                    color = "#57606a"
                self.train_augment_after_labels[action].setText(after_text)
                self.train_augment_after_labels[action].setStyleSheet(
                    f"color:{color};"
                )
                percent_label = self.train_augment_percent_labels[action]
                if total_after > 0 and count > 0:
                    percent_label.setText(f"{percent}%")
                    percent_label.setStyleSheet(
                        _ratio_label_style(
                            after_count / total_after,
                            float(recommended_ratios.get(action, 0.0)),
                        )
                    )
                else:
                    percent_label.setText("-")
                    percent_label.setStyleSheet("color:#57606a;")
                spin = self.train_augment_spinboxes[action]
                spin.setValue(round(ratio * 100.0, 1))
                spin.setEnabled(editable and count > 0)
            if hasattr(self, "train_augment_reset_btn"):
                self.train_augment_reset_btn.setEnabled(editable)
        finally:
            self._augment_updating = False

    def _selected_validation_paths(self) -> set[str]:
        if not hasattr(self, "train_table"):
            return set()
        selected: set[str] = set()
        for row in range(self.train_table.rowCount()):
            item = self.train_table.item(row, 0)
            if item is None:
                continue
            if not (item.flags() & Qt.ItemFlag.ItemIsEnabled):
                continue
            if item.checkState() != Qt.CheckState.Checked:
                continue
            path = item.data(Qt.ItemDataRole.UserRole)
            if path:
                selected.add(str(path))
        return selected

    def _refresh_train_datasets(self) -> None:
        if not hasattr(self, "train_table"):
            return
        previous = self._selected_validation_paths()
        root = self._train_root_dir()
        try:
            ensure_training_layout(root)
        except Exception:  # noqa: BLE001, S110 - 迁移失败不应阻止训练页显示
            pass
        self.train_dir_label.setText(
            f"数据集目录：{dataset_root(root, self.sport)}（{sport_label(self.sport)}）"
        )
        self._train_scan_error = ""
        try:
            datasets = scan_datasets(root, self.sport)
        except OSError as exc:
            datasets = []
            self._train_scan_error = str(exc)
        self._train_datasets = datasets
        usable_count = sum(1 for dataset in datasets if dataset.get("usable"))

        self._train_table_updating = True
        self.train_table.blockSignals(True)
        try:
            self.train_table.setRowCount(0)
            for row, dataset in enumerate(datasets):
                self.train_table.insertRow(row)
                path = str(dataset.get("path") or "")
                usable = bool(dataset.get("usable"))
                counts = dataset.get("counts") or {}
                pending = int(dataset.get("pending") or 0)
                tooltip = path
                if pending:
                    tooltip += f"\n未整理图片：{pending} 张（不计入训练）"

                check = QTableWidgetItem()
                check.setData(Qt.ItemDataRole.UserRole, path)
                if usable and usable_count > 1:
                    check.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                    check.setCheckState(
                        Qt.CheckState.Checked
                        if path in previous
                        else Qt.CheckState.Unchecked
                    )
                    check.setToolTip(
                        "勾选后这个视频的数据进入验证集；不勾选则进入训练集。"
                    )
                else:
                    check.setFlags(Qt.ItemFlag.ItemIsUserCheckable)
                    check.setCheckState(Qt.CheckState.Unchecked)
                    if usable:
                        check.setToolTip(
                            "只有一个可训练数据集，无法按视频留出验证集，将按类别自动划分。"
                        )
                    else:
                        check.setToolTip(f"不可用：{dataset.get('reason') or '无法训练'}")
                self.train_table.setItem(row, 0, check)

                name_item = QTableWidgetItem(str(dataset.get("name") or Path(path).name))
                name_item.setToolTip(tooltip)
                self.train_table.setItem(row, 1, name_item)

                total_item = QTableWidgetItem(str(int(dataset.get("total") or 0)))
                total_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                total_item.setToolTip(tooltip)
                self.train_table.setItem(row, 2, total_item)

                distribution = " · ".join(
                    f"{ACTION_ZH.get(action, action)} {int(counts.get(action) or 0)}"
                    for action in self._actions()
                    if int(counts.get(action) or 0) > 0
                )
                dist_item = QTableWidgetItem(distribution or "-")
                dist_item.setToolTip(tooltip)
                self.train_table.setItem(row, 3, dist_item)

                reason = str(dataset.get("reason") or ("可训练" if usable else "不可用"))
                status_item = QTableWidgetItem(reason)
                if usable:
                    status_item.setForeground(QColor("#1a7f37"))
                else:
                    status_item.setForeground(QColor("#cf222e"))
                    status_item.setToolTip(f"不可用：{reason}")
                    for item in (name_item, total_item, dist_item):
                        item.setForeground(QColor("#8c959f"))
                self.train_table.setItem(row, 4, status_item)
        finally:
            self.train_table.blockSignals(False)
            self._train_table_updating = False

        self._prepared_meta = load_prepared_dataset(root, self.sport)
        self._update_train_prepared_view()
        self._update_train_preview()

    def _on_train_item_changed(self, item: QTableWidgetItem) -> None:
        if self._train_table_updating or item is None or item.column() != 0:
            return
        self._update_train_preview()

    def _select_all_validation(self) -> None:
        self._set_all_validation_checks(True)

    def _clear_validation_selection(self) -> None:
        self._set_all_validation_checks(False)

    def _set_all_validation_checks(self, checked: bool) -> None:
        if self.is_training_running():
            return
        usable = self._usable_train_datasets()
        if len(usable) <= 1:
            return
        self._train_table_updating = True
        self.train_table.blockSignals(True)
        try:
            for row, dataset in enumerate(self._train_datasets):
                item = self.train_table.item(row, 0)
                if item is None:
                    continue
                if not dataset.get("usable"):
                    item.setCheckState(Qt.CheckState.Unchecked)
                    continue
                item.setCheckState(
                    Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                )
        finally:
            self.train_table.blockSignals(False)
            self._train_table_updating = False
        self._update_train_preview()

    def _update_train_preview(self, *_args) -> None:
        if not hasattr(self, "train_preview"):
            return
        if self._train_scan_error:
            self._train_plan = None
            self.train_preview.setText(f"扫描数据集失败：{self._train_scan_error}")
            self.train_preview.setStyleSheet("color:#cf222e;")
            self._sync_augment_controls(None)
            self._update_train_actions()
            return
        usable = self._usable_train_datasets()
        if not self._train_datasets:
            self._train_plan = None
            root = self._train_root_dir()
            self.train_preview.setText(
                "没有找到 *_dataset 数据集。请先在任务详情里点『导出数据集』，"
                f"导出到 {dataset_root(root, self.sport)}（{sport_label(self.sport)}）。"
            )
            self.train_preview.setStyleSheet("color:#6e7781;")
            self._sync_augment_controls(None)
            self._update_train_actions()
            return
        if not usable:
            self._train_plan = None
            reasons = "；".join(
                f"{dataset.get('name')}：{dataset.get('reason')}"
                for dataset in self._train_datasets
            )
            self.train_preview.setText(
                "没有可训练的数据集（至少需要 2 个类别且每类 ≥ 2 张图片）：\n" + reasons
            )
            self.train_preview.setStyleSheet("color:#cf222e;")
            self._sync_augment_controls(None)
            self._update_train_actions()
            return

        try:
            plan = plan_split(
                usable,
                validation_paths=self._selected_validation_paths(),
                augment_ratios=self._augment_ratio_override(),
                sport=self.sport,
            )
        except Exception as exc:  # noqa: BLE001 - 预览不应让界面崩掉
            self._train_plan = None
            self.train_preview.setText(f"划分预览失败：{exc}")
            self.train_preview.setStyleSheet("color:#cf222e;")
            self._sync_augment_controls(None)
            self._update_train_actions()
            return

        self._train_plan = plan
        self._sync_augment_controls(plan.get("augment"))
        dataset_info = plan.get("dataset_info") or []
        counts = plan.get("counts") or {}
        train_counts = counts.get("train") or {}
        val_counts = counts.get("val") or {}
        train_total = sum(int(value or 0) for value in train_counts.values())
        val_total = sum(int(value or 0) for value in val_counts.values())
        total = train_total + val_total
        lines: list[str] = []
        if plan.get("mode") == "random":
            name = dataset_info[0]["name"] if dataset_info else usable[0]["name"]
            lines.append(
                f"划分方式：只有 1 个可训练视频（{name}），按类别自动划分验证集"
            )
        else:
            val_names = [
                str(item.get("name") or "")
                for item in dataset_info
                if item.get("role") == "val"
            ]
            lines.append(
                "验证视频：" + ("、".join(val_names) if val_names else "未选择（请勾选至少一个视频）")
            )
        lines.append(
            f"共 {len(dataset_info)} 个数据集 · {total} 张"
            f"（训练 {train_total} / 验证 {val_total}）"
        )
        lines.append(f"验证集：{_format_counts(val_counts, self.sport)}")
        for warning in plan.get("warnings") or []:
            lines.append(f"提示：{warning}")
        problem = plan_problem(plan)
        if problem and problem != "请至少勾选一个验证视频":
            lines.append(f"无法生成：{problem}")
        self.train_preview.setText("\n".join(lines))
        self.train_preview.setStyleSheet(
            "color:#cf222e;" if problem else "color:#57606a;"
        )
        self._update_train_actions()

    def _update_train_prepared_view(self) -> None:
        if not hasattr(self, "train_dataset_stack"):
            return
        meta = self._prepared_meta
        if meta:
            self.train_dataset_stack.setCurrentWidget(self.train_prepared_widget)
            dataset_dir = str(
                meta.get("dataset_dir")
                or prepared_dataset_dir(self._train_root_dir(), self.sport)
            )
            self.train_prepared_dir_label.setText(f"训练数据集目录：{dataset_dir}")
            lines: list[str] = []
            if meta.get("created_at"):
                lines.append(f"整理时间：{meta['created_at']}")
            datasets = meta.get("datasets") or []
            if meta.get("mode") == "random":
                names = [
                    str(item.get("name") or "")
                    for item in datasets
                    if item.get("name")
                ]
                lines.append(
                    "验证集划分：只有 1 个视频数据集"
                    + (f"（{'、'.join(names)}）" if names else "")
                    + "，按类别自动划分"
                )
            else:
                val_names = [
                    str(item.get("name") or "")
                    for item in datasets
                    if item.get("role") == "val" and item.get("name")
                ]
                train_names = [
                    str(item.get("name") or "")
                    for item in datasets
                    if item.get("role") == "train" and item.get("name")
                ]
                lines.append("验证视频：" + ("、".join(val_names) if val_names else "无"))
                lines.append("训练视频：" + ("、".join(train_names) if train_names else "无"))
            train_counts = meta.get("train") or {}
            val_counts = meta.get("val") or {}
            train_total = sum(int(value or 0) for value in train_counts.values())
            val_total = sum(int(value or 0) for value in val_counts.values())
            lines.append(
                f"训练集 {train_total} 张：{_format_counts(train_counts, self.sport)}"
            )
            lines.append(
                f"验证集 {val_total} 张：{_format_counts(val_counts, self.sport)}"
            )
            if meta.get("warnings"):
                lines.append("提示：" + "；".join(str(item) for item in meta["warnings"]))
            self.train_prepared_summary.setText("\n".join(lines))
        else:
            self.train_dataset_stack.setCurrentWidget(self.train_editor_widget)
            self.train_prepared_dir_label.clear()
            self.train_prepared_summary.clear()

        if hasattr(self, "train_prepared_hint"):
            if meta:
                train_total = sum(int(value or 0) for value in (meta.get("train") or {}).values())
                val_total = sum(int(value or 0) for value in (meta.get("val") or {}).values())
                dataset_dir = str(
                    meta.get("dataset_dir")
                    or prepared_dataset_dir(self._train_root_dir(), self.sport)
                )
                self.train_prepared_hint.setText(
                    f"已整理训练数据集：{dataset_dir} · 训练 {train_total} 张 / 验证 {val_total} 张。"
                    "训练会直接复用这份数据，不再重复整理。"
                )
                self.train_prepared_hint.setStyleSheet("color:#1a7f37;")
            else:
                self.train_prepared_hint.setText(
                    "还没有整理训练数据集。请先切换到『训练数据集』页生成，之后才能开始训练。"
                )
                self.train_prepared_hint.setStyleSheet("color:#9a6700;")

    # ==================================================================
    # 按钮状态 / 运行状态
    # ==================================================================
    def _update_train_actions(self) -> None:
        if not hasattr(self, "train_start_btn"):
            return
        running = self.is_training_running()
        my_job = self._is_active_job()
        pipeline = self.worker.is_running()
        prepared = self._prepared_meta is not None
        usable = self._usable_train_datasets()
        problem = plan_problem(self._train_plan) if self._train_plan else None
        plan_ok = bool(self._train_plan) and problem is None

        other_panel = self.owner._train_active_panel
        if running and not my_job and other_panel is not None:
            other_title = _TRAIN_SPORT_TITLES.get(other_panel.sport, "另一套训练")
            other_action = (
                "正在整理训练数据集"
                if other_panel._train_job_kind == "prepare"
                else "正在训练"
            )
            busy_tip = f"{other_title}{other_action}，等结束或取消后再操作。"
        else:
            busy_tip = ""

        # 整理训练数据集
        build_ok = bool(usable) and plan_ok and not prepared
        self.train_build_btn.setEnabled(not running and not pipeline and build_ok)
        if running:
            if my_job:
                build_tip = (
                    "正在整理训练数据集。" if self._train_job_kind == "prepare" else "训练正在进行。"
                )
            else:
                build_tip = busy_tip
        elif prepared:
            build_tip = "训练数据集已整理，无需重复生成；如需修改请先重新整理数据集。"
        elif pipeline:
            build_tip = "还有任务在处理，等任务完成或取消后才能生成训练数据集。"
        elif not self._train_datasets:
            build_tip = "没有找到数据集。"
        elif not usable:
            build_tip = "没有可训练的数据集。"
        elif not plan_ok:
            build_tip = problem or "请先完成验证视频选择。"
        else:
            build_tip = ""
        self.train_build_btn.setToolTip(build_tip)

        # 开始训练
        self.train_start_btn.setEnabled(not running and not pipeline and prepared)
        if running:
            if my_job:
                start_tip = (
                    "正在整理训练数据集。" if self._train_job_kind == "prepare" else "训练正在进行。"
                )
            else:
                start_tip = busy_tip
        elif pipeline:
            start_tip = "还有任务在处理，等任务完成或取消后才能开始训练。"
        elif not prepared:
            start_tip = "请先在『训练数据集』页生成训练数据集。"
        else:
            start_tip = ""
        self.train_start_btn.setToolTip(start_tip)

        self.train_cancel_btn.setEnabled(
            my_job
            and self.train_worker.is_running()
            and not self._train_cancel_requested
        )
        enabled = not running
        self.train_refresh_btn.setEnabled(enabled)
        can_pick = enabled and len(usable) > 1 and not prepared
        self.train_select_all_btn.setEnabled(can_pick)
        self.train_clear_btn.setEnabled(can_pick)
        self.train_table.setEnabled(enabled and not prepared)
        augment_editable = enabled and not prepared
        augment_before = (
            ((self._train_plan or {}).get("augment") or {}).get("before") or {}
        )
        for action, spin in getattr(self, "train_augment_spinboxes", {}).items():
            spin.setEnabled(
                augment_editable and int(augment_before.get(action) or 0) > 0
            )
        if hasattr(self, "train_augment_reset_btn"):
            self.train_augment_reset_btn.setEnabled(
                augment_editable and bool(self._train_plan)
            )
        for widget in (
            self.train_epochs,
            self.train_imgsz,
            self.train_batch,
            self.train_accumulate,
            self.train_dropout,
            self.train_weight_decay,
            self.train_lr0,
            self.train_patience,
            self.train_workers,
            self.train_cos_lr,
            self.train_device,
        ):
            widget.setEnabled(enabled)

        self.train_open_dataset_btn.setEnabled(
            prepared
            and prepared_dataset_dir(self._train_root_dir(), self.sport).is_dir()
        )
        self.train_reset_dataset_btn.setEnabled(enabled and prepared)

        self.train_open_dir_btn.setEnabled(
            bool(self._train_run_dir and Path(self._train_run_dir).is_dir())
        )
        self.train_copy_model_btn.setEnabled(
            bool(self._train_best and Path(self._train_best).is_file())
        )
        self.train_copy_macro_model_btn.setEnabled(
            bool(self._train_best_macro and Path(self._train_best_macro).is_file())
        )

    def _set_train_progress(self, value: int) -> None:
        """训练有独立的进度状态，不能写到当前任务的 task.json。"""
        value = max(0, min(int(value), 100))
        self._train_progress_value = value
        self.progress.setRange(0, 100)
        self.progress.setValue(value)

    def _set_train_footer(self, text: str, color: str | None = None) -> None:
        self._train_footer_text = text
        self._train_footer_color = color
        self._set_footer_status(text, color)

    # ==================================================================
    # 生成训练数据集 / 重新整理
    # ==================================================================
    def _start_prepare_dataset(self) -> None:
        if self.is_training_running():
            return
        if self._prepared_meta is not None:
            QMessageBox.information(
                self, "训练数据集已整理", "训练数据集已经整理完成，无需重复生成。"
            )
            return
        if self.worker.is_running():
            QMessageBox.information(
                self, "还有任务在处理", "等任务完成或取消后再整理训练数据集。"
            )
            return

        usable = self._usable_train_datasets()
        if not usable:
            QMessageBox.information(self, "没有可用数据集", "没有找到可训练的数据集。")
            return

        augment_ratios = self._augment_ratio_override()
        plan = plan_split(
            usable,
            validation_paths=self._selected_validation_paths(),
            augment_ratios=augment_ratios,
            sport=self.sport,
        )
        problem = plan_problem(plan)
        if problem:
            QMessageBox.warning(self, "无法生成训练数据集", problem)
            return

        root = self._train_root_dir()
        build_dir = new_prepare_dir(root, self.sport)
        try:
            build_dir = build_dir.resolve()
            build_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(
                self, "无法创建整理目录", f"{build_dir}\n\n{exc}"
            )
            return

        events_path = build_dir / "events.jsonl"
        log_path = build_dir / "prepare.log"
        job_path = build_dir / "job.json"
        job = {
            "sport": self.sport,
            "output_root": str(root),
            "validation_videos": [
                str(Path(path).resolve()) for path in (plan.get("validation_videos") or [])
            ],
            "augment_ratios": (plan.get("augment") or {}).get("ratios"),
            "events": str(events_path),
            "log": str(log_path),
        }
        try:
            events_path.unlink(missing_ok=True)
            job_path.write_text(
                json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            QMessageBox.warning(
                self, "无法写入整理配置", f"{job_path}\n\n{exc}"
            )
            return

        self._train_plan = plan
        self._train_job_kind = "prepare"
        self._train_job_root = root
        self._prepare_result = None
        self._train_run_dir = None
        self._train_log_path = log_path
        self._train_best = None
        self._train_best_macro = None
        self._train_result = None
        self._train_error = None
        self._train_error_traceback = ""
        self._train_cancel_requested = False
        self._train_epoch_current = 0
        self._train_epoch_total = 0
        self._train_epoch_mark = None
        self._train_build_mark = None
        self._train_started_at = time.monotonic()
        self.owner._train_active_panel = self

        self.train_log_path_label.setText(f"日志：{log_path}")
        self.train_log.clear()
        self._set_train_progress(0)
        self._set_train_footer(
            "整理训练数据集中 · 准备启动…", STATUS_COLORS.get(task_store.STATUS_RUNNING)
        )
        self._update_train_actions()
        self._update_actions()

        try:
            self.train_worker.start(
                job_path=job_path,
                events_path=events_path,
                bootstrap_path=build_dir / "bootstrap.log",
                cwd=build_dir,
                mode="prepare",
            )
        except OSError as exc:
            if self.owner._train_active_panel is self:
                self.owner._train_active_panel = None
            self._train_error = f"无法启动整理进程：{exc}"
            self._set_train_footer(
                "整理训练数据集失败", STATUS_COLORS.get(task_store.STATUS_FAILED)
            )
            self._update_train_actions()
            self._update_actions()
            QMessageBox.warning(self, "无法生成训练数据集", self._train_error)

    def _reset_train_dataset(self) -> None:
        if self.is_training_running():
            QMessageBox.information(
                self, "正在训练", "等训练或整理结束、取消后再重新整理训练数据集。"
            )
            return
        root = self._train_root_dir()
        if (
            self._prepared_meta is None
            and not prepared_dataset_dir(root, self.sport).exists()
        ):
            self._refresh_train_datasets()
            return
        answer = QMessageBox.question(
            self,
            "重新整理训练数据集",
            "将删除已整理的训练数据集（不会删除导出数据集目录里的源图片），"
            "之后需要重新选择验证视频并生成。\n\n确定重新整理吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            delete_prepared_dataset(root, self.sport)
        except OSError as exc:
            QMessageBox.warning(
                self,
                "无法删除训练数据集",
                f"{prepared_dataset_dir(root, self.sport)}\n\n{exc}",
            )
            return
        self._prepared_meta = None
        self._train_plan = None
        self._set_train_footer("已清除训练数据集，请重新整理", None)
        self._refresh_train_datasets()

    def _open_train_dataset_dir(self) -> None:
        path = prepared_dataset_dir(self._train_root_dir(), self.sport)
        if not path.is_dir():
            QMessageBox.information(self, "还没有训练数据集", "还没有可打开的训练数据集目录。")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # ==================================================================
    # 启动 / 取消训练
    # ==================================================================
    def _start_training(self) -> None:
        if self.is_training_running():
            return
        if self.worker.is_running():
            QMessageBox.information(
                self, "还有任务在处理", "等任务完成或取消后再开始训练。"
            )
            return

        root = self._train_root_dir()
        meta = self._prepared_meta
        if meta is None:
            QMessageBox.information(
                self,
                "还没有训练数据集",
                "请先在『训练数据集』页生成训练数据集。",
            )
            return
        dataset_dir = prepared_dataset_dir(root, self.sport)
        if not dataset_dir.is_dir() or load_prepared_dataset(root, self.sport) is None:
            self._refresh_train_datasets()
            QMessageBox.warning(
                self,
                "训练数据集不可用",
                f"训练数据集不存在或不完整：\n{dataset_dir}\n请重新整理训练数据集。",
            )
            return

        model_path = default_train_base_model()
        if not model_path.is_file():
            QMessageBox.warning(self, "缺少基础模型", f"找不到基础模型：\n{model_path}")
            return

        run_dir = new_run_dir(root, self.sport)
        try:
            run_dir = run_dir.resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "无法创建训练目录", f"{run_dir}\n\n{exc}")
            return

        events_path = run_dir / "events.jsonl"
        log_path = run_dir / "train.log"
        job_path = run_dir / "job.json"
        train_params = self._collect_train_params()
        job = {
            "sport": self.sport,
            "dataset_dir": str(dataset_dir),
            "output_root": str(root),
            "run_dir": str(run_dir),
            "events": str(events_path),
            "log": str(log_path),
            "model": str(model_path),
            **train_params,
        }
        try:
            events_path.unlink(missing_ok=True)
            job_path.write_text(
                json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            QMessageBox.warning(self, "无法写入训练配置", f"{job_path}\n\n{exc}")
            return

        # 只在通过校验、训练配置成功写入后保存参数；未开始训练的改动不持久化。
        self.owner.settings.setValue(
            self.train_params_setting_key(), train_params
        )
        settings_saved = self.owner.settings.sync()
        if not settings_saved:
            self.owner._warn_settings_not_saved()

        self._train_job_kind = "train"
        self._prepare_result = None
        self._train_run_dir = run_dir
        self._train_log_path = log_path
        self._train_best = None
        self._train_best_macro = None
        self._train_result = None
        self._train_error = None
        self._train_error_traceback = ""
        self._train_cancel_requested = False
        self._train_epoch_current = 0
        self._train_epoch_total = int(job["epochs"])
        self._train_epoch_mark = None
        self._train_build_mark = None
        self._train_started_at = time.monotonic()
        self.owner._train_active_panel = self

        self.train_log_path_label.setText(f"日志：{log_path}")
        self.train_log.clear()
        self.train_result_label.setText(
            "训练进行中，完成后在这里显示 best.pt 与 best_macro_f1.pt 路径。"
        )
        self.train_result_label.setStyleSheet("color:#57606a;")
        self._set_train_progress(0)
        self._set_train_footer(
            "训练中 · 准备启动…", STATUS_COLORS.get(task_store.STATUS_RUNNING)
        )
        self._update_train_actions()
        self._update_actions()

        try:
            self.train_worker.start(
                job_path=job_path,
                events_path=events_path,
                bootstrap_path=run_dir / "bootstrap.log",
                cwd=run_dir,
                mode="train",
            )
        except OSError as exc:
            if self.owner._train_active_panel is self:
                self.owner._train_active_panel = None
            self._train_error = f"无法启动训练进程：{exc}"
            self._set_train_footer(
                "训练启动失败", STATUS_COLORS.get(task_store.STATUS_FAILED)
            )
            self.train_result_label.setText(self._train_error)
            self.train_result_label.setStyleSheet("color:#cf222e;")
            self._update_train_actions()
            self._update_actions()
            QMessageBox.warning(self, "无法开始训练", self._train_error)

    def _cancel_training(self) -> None:
        if not self._is_active_job() or not self.train_worker.is_running():
            return
        if self._train_cancel_requested:
            return
        self._train_cancel_requested = True
        if self._train_job_kind == "prepare":
            self._set_train_footer(
                "整理训练数据集 · 正在取消…", STATUS_COLORS.get(task_store.STATUS_RUNNING)
            )
        else:
            self._set_train_footer(
                "训练中 · 正在取消…", STATUS_COLORS.get(task_store.STATUS_RUNNING)
            )
        self._update_train_actions()
        self.train_worker.cancel()

    # ==================================================================
    # 子进程事件
    # ==================================================================
    def _on_train_event(self, event: dict) -> None:
        kind = event.get("type")
        job_kind = self._train_job_kind
        if kind == "run_start":
            if job_kind == "prepare" or event.get("kind") == "prepare":
                self._train_job_kind = "prepare"
                self._train_build_mark = None
                self._train_epoch_current = 0
                self._train_epoch_total = 0
                self._train_epoch_mark = None
                self._set_train_progress(0)
                self._set_train_footer(
                    "整理训练数据集中 · 准备中…",
                    STATUS_COLORS.get(task_store.STATUS_RUNNING),
                )
            else:
                self._train_job_kind = "train"
                self._train_epoch_current = 0
                self._train_epoch_mark = None
                self._train_epoch_total = int(
                    event.get("epochs") or self._train_epoch_total or DEFAULT_EPOCHS
                )
                self._set_train_progress(0)
                self._set_train_footer(
                    "训练中 · 准备训练…", STATUS_COLORS.get(task_store.STATUS_RUNNING)
                )
        elif kind == "progress":
            self._on_train_progress_event(event)
        elif kind == "epoch":
            current = int(event.get("epoch") or 0)
            total = int(event.get("total") or self._train_epoch_total or 0)
            if total > 0:
                self._update_train_epoch_status(current, total)
        elif kind == "log":
            self._refresh_train_log_view()
        elif kind == "result":
            if job_kind == "prepare" or event.get("kind") == "prepare":
                self._prepare_result = event
                self._refresh_train_log_view()
            else:
                self._train_result = event
                self._show_train_result(event)
                self._update_train_actions()
        elif kind == "error":
            self._train_error = str(event.get("message") or "未知错误")
            self._train_error_traceback = str(event.get("traceback") or "")
            self._refresh_train_log_view()
        elif kind == "cancelled":
            self._train_cancel_requested = True

    def _on_train_progress_event(self, event: dict) -> None:
        key = str(event.get("key") or "")
        current = int(event.get("current") or 0)
        total = int(event.get("total") or 0)
        if total <= 0:
            return
        if key == "build" or self._train_job_kind == "prepare":
            now = time.monotonic()
            mark = self._train_build_mark
            eta_text = ""
            if mark is None or current < mark[1]:
                self._train_build_mark = (now, current)
            else:
                started, started_current = mark
                elapsed = now - started
                done = current - started_current
                if elapsed >= 0.5 and done > 0 and current < total:
                    remaining = (total - current) * (elapsed / done)
                    eta_text = f" · 剩余约 {_fmt_duration(remaining)}"
            fraction = min(current / total, 1.0)
            self._set_train_progress(int(100 * fraction))
            tail = " · 正在收尾…" if current >= total else eta_text
            self._set_train_footer(
                f"整理训练数据集 {current}/{total}{tail}",
                STATUS_COLORS.get(task_store.STATUS_RUNNING),
            )
        elif key == "train":
            self._update_train_epoch_status(current, total)

    def _update_train_epoch_status(self, current: int, total: int) -> None:
        total = int(total or 0)
        if total <= 0:
            return
        current = max(0, min(int(current or 0), total))
        self._train_epoch_total = total
        self._train_epoch_current = max(self._train_epoch_current, current)
        done = self._train_epoch_current
        now = time.monotonic()
        mark = self._train_epoch_mark
        eta_text = ""
        if mark is None or done < mark[1]:
            self._train_epoch_mark = (now, done)
        else:
            started, started_done = mark
            elapsed = now - started
            delta = done - started_done
            if elapsed >= 0.5 and delta > 0 and done < total:
                remaining = (total - done) * (elapsed / delta)
                eta_text = f" · 剩余约 {_fmt_duration(remaining)}"
        fraction = min(done / total, 1.0)
        self._set_train_progress(int(100 * fraction))
        tail = " · 正在收尾…" if done >= total else eta_text
        self._set_train_footer(
            f"训练中 · Epoch {done}/{total}{tail}",
            STATUS_COLORS.get(task_store.STATUS_RUNNING),
        )

    def _on_prepare_finished(self, code: int) -> None:
        prepare_result = self._prepare_result
        canceled = self._train_cancel_requested and not (
            code == 0 and prepare_result is not None
        )
        self._train_cancel_requested = False
        self._prepare_result = None
        failed_detail: str | None = None

        if canceled:
            self._set_train_progress(0)
            self._set_train_footer(
                "整理训练数据集已取消", STATUS_COLORS.get(task_store.STATUS_CANCELLED)
            )
        elif code == 0 and prepare_result is not None:
            job_root = self._train_job_root or self._train_root_dir()
            meta = load_prepared_dataset(job_root, self.sport)
            if meta is None and isinstance(prepare_result.get("meta"), dict):
                meta = dict(prepare_result["meta"])
            if self._train_root_dir() == job_root:
                self._prepared_meta = meta
            self._update_train_prepared_view()
            self._update_train_preview()
            if hasattr(self.owner, "train_sport_tabs"):
                self.owner.train_sport_tabs.setCurrentWidget(self)
            if hasattr(self, "train_tabs"):
                self.train_tabs.setCurrentIndex(1)
            self._set_train_progress(100)
            elapsed = prepare_result.get("elapsed")
            suffix = f" · 用时 {elapsed} 秒" if elapsed is not None else ""
            self._set_train_footer(
                f"训练数据集已整理{suffix}", STATUS_COLORS.get(task_store.STATUS_DONE)
            )
        else:
            if self._train_error:
                message = self._train_error
            elif code == 0:
                message = "整理进程已结束，但没有返回训练数据集信息。"
            else:
                message = f"整理训练数据集进程退出码 {code}"
            if not self._train_error:
                tail = self.train_worker.bootstrap_tail()
                if tail:
                    message += "\n\n[子进程启动日志]\n" + tail
            failed_detail = message
            self._train_error = message
            self._set_train_progress(0)
            self._set_train_footer(
                "整理训练数据集失败", STATUS_COLORS.get(task_store.STATUS_FAILED)
            )
            self._refresh_train_log_view()

        self._update_train_actions()
        self._update_actions()
        if failed_detail:
            QMessageBox.warning(self, "整理训练数据集失败", failed_detail)

    def _on_training_finished(self, code: int) -> None:
        result = self._train_result
        canceled = self._train_cancel_requested and not (code == 0 and result is not None)
        self._train_cancel_requested = False
        failed_detail: str | None = None

        if canceled:
            self._set_train_progress(0)
            self._set_train_footer(
                "训练已取消", STATUS_COLORS.get(task_store.STATUS_CANCELLED)
            )
            if self._train_result is None:
                self.train_result_label.setText("训练已取消。")
                self.train_result_label.setStyleSheet("color:#6e7781;")
        elif code == 0 and result is not None:
            self._show_train_result(result)
            self._set_train_progress(100)
            elapsed = result.get("elapsed")
            suffix = f" · 用时 {elapsed} 秒" if elapsed is not None else ""
            self._set_train_footer(
                f"训练完成{suffix}", STATUS_COLORS.get(task_store.STATUS_DONE)
            )
        else:
            if self._train_error:
                message = self._train_error
            elif code == 0:
                message = "训练进程已结束，但没有返回训练结果。"
            else:
                message = f"训练进程退出码 {code}"
            if not self._train_error:
                tail = self.train_worker.bootstrap_tail()
                if tail:
                    message += "\n\n[子进程启动日志]\n" + tail
            failed_detail = message
            self._train_error = message
            self._set_train_progress(0)
            self._set_train_footer(
                "训练失败", STATUS_COLORS.get(task_store.STATUS_FAILED)
            )
            self.train_result_label.setText(f"训练失败：{message}")
            self.train_result_label.setStyleSheet("color:#cf222e;")
            self._refresh_train_log_view()

        self._update_train_actions()
        self._update_actions()
        if failed_detail:
            QMessageBox.warning(self, "训练失败", failed_detail)

    def _refresh_train_log_view(self) -> None:
        if not hasattr(self, "train_log"):
            return
        if self._train_log_path is None:
            self.train_log.clear()
            return
        try:
            text = (
                self._train_log_path.read_text(encoding="utf-8", errors="replace")
                if self._train_log_path.is_file()
                else ""
            )
        except OSError:
            return
        if self._train_error_traceback and self._train_error_traceback not in text:
            if text.strip():
                text = text.rstrip() + "\n" + self._train_error_traceback + "\n"
            else:
                text = self._train_error_traceback + "\n"
        self.train_log.setPlainText(text)
        scrollbar = self.train_log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    @staticmethod
    def _train_metric_parts(metrics: dict | None, epoch: object = None) -> list[str]:
        metrics = metrics if isinstance(metrics, dict) else {}
        parts: list[str] = []
        top1 = metrics.get("metrics/accuracy_top1")
        if isinstance(top1, (int, float)):
            parts.append(f"Top-1 {float(top1) * 100:.2f}%")
        macro_f1 = metrics.get("metrics/macro_f1")
        if isinstance(macro_f1, (int, float)):
            parts.append(f"Macro-F1 {float(macro_f1) * 100:.2f}%")
        top5 = metrics.get("metrics/accuracy_top5")
        if isinstance(top5, (int, float)):
            parts.append(f"Top-5 {float(top5) * 100:.2f}%")
        if isinstance(epoch, (int, float)) and int(epoch) > 0:
            parts.append(f"第 {int(epoch)} 轮")
        return parts

    def _show_train_result(self, event: dict) -> None:
        best = str(event.get("best") or "")
        macro_best = str(event.get("best_macro_f1") or "")
        self._train_best = Path(best) if best else None
        self._train_best_macro = Path(macro_best) if macro_best else None
        if not best:
            self.train_result_label.setText("训练完成，但没有返回模型权重路径。")
            self.train_result_label.setStyleSheet("color:#9a6700;")
            return
        lines = [f"best.pt（Top-1 最佳）：{best}"]
        top1_metrics = event.get("best_top1_metrics") or event.get("metrics") or {}
        top1_parts = self._train_metric_parts(
            top1_metrics, event.get("best_top1_epoch")
        )
        if top1_parts:
            lines.append("  " + " · ".join(top1_parts))
        if macro_best:
            lines.append(f"best_macro_f1.pt（Macro-F1 最佳）：{macro_best}")
            macro_parts = self._train_metric_parts(
                event.get("best_macro_f1_metrics"), event.get("best_macro_f1_epoch")
            )
            if macro_parts:
                lines.append("  " + " · ".join(macro_parts))
        parts: list[str] = []
        elapsed = event.get("elapsed")
        if elapsed is not None:
            parts.append(f"用时 {elapsed} 秒")
        completed = event.get("completed_epochs")
        epochs = event.get("epochs")
        if completed is not None and epochs:
            parts.append(f"完成 {int(completed)}/{int(epochs)} 轮")
        if parts:
            lines.append(" · ".join(parts))
        datasets = event.get("datasets") or []
        if event.get("mode") == "video":
            val_names = [
                str(item.get("name") or "")
                for item in datasets
                if isinstance(item, dict) and item.get("role") == "val" and item.get("name")
            ]
            if val_names:
                lines.append("验证视频：" + "、".join(val_names))
        lines.append(
            f"未自动替换 {_sport_action_model_text(self.sport)}；"
            "需要时手动复制上面的模型权重。"
        )
        self.train_result_label.setText("\n".join(lines))
        self.train_result_label.setStyleSheet("color:#1a7f37;")

    # ==================================================================
    # 结果区按钮
    # ==================================================================
    def _open_train_dir(self) -> None:
        run_dir = self._train_run_dir
        if run_dir is None or not Path(run_dir).is_dir():
            QMessageBox.information(self, "还没有训练目录", "还没有可打开的训练目录。")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(run_dir)))

    def _copy_train_path(
        self, path: Path | None, button: QPushButton, default_text: str
    ) -> None:
        if not path or not Path(path).is_file():
            return
        QApplication.clipboard().setText(str(path))
        button.setText("已复制模型路径")
        QTimer.singleShot(
            1200, lambda: self._reset_train_copy_text(button, default_text)
        )

    def _copy_train_model_path(self) -> None:
        self._copy_train_path(
            self._train_best, self.train_copy_model_btn, "复制 Top-1 路径"
        )

    def _copy_train_macro_model_path(self) -> None:
        self._copy_train_path(
            self._train_best_macro,
            self.train_copy_macro_model_btn,
            "复制 Macro-F1 路径",
        )

    def _reset_train_copy_text(self, button: QPushButton, default_text: str) -> None:
        try:
            button.setText(default_text)
        except RuntimeError:  # 窗口已经关掉了
            pass


class TrainPageMixin:
    """训练页入口：两套运动项目子页 + 共享的训练子进程。"""

    def _init_train_state(self) -> None:
        """在主窗口搭建页面前创建训练进程和共享状态。"""
        self.train_worker = PipelineProcess(self)
        self.train_worker.event.connect(self._on_train_event)
        self.train_worker.finished.connect(self._on_train_finished)
        self.train_worker.started.connect(self._update_train_actions)

        self.train_panels: dict[str, TrainSportPanel] = {}
        self._train_active_panel: TrainSportPanel | None = None

    # ==================================================================
    # 页面
    # ==================================================================
    def _build_train_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(_page_header(
            "训练",
            "按运动项目分成两套独立的训练页：『乒乓球训练』只使用 tt_datasets，"
            "『羽毛球训练』只使用 bmt_datasets；每套分别整理训练数据集、设置训练参数、"
            "查看日志与结果。同一时间只能运行一套训练。训练会保留 best.pt（Top-1 最佳）"
            "与 best_macro_f1.pt（Macro-F1 最佳），不会自动替换 models/tt_action.pt "
            "或 models/badminton_action.pt。",
        ))

        self.train_sport_tabs = QTabWidget()
        for sport in SPORTS:
            panel = TrainSportPanel(self, sport)
            self.train_panels[sport] = panel
            self.train_sport_tabs.addTab(panel, _TRAIN_SPORT_TITLES[sport])
        layout.addWidget(self.train_sport_tabs, 1)

        self._refresh_train_datasets()
        return page

    # ==================================================================
    # 两个训练页共享的刷新 / 事件路由
    # ==================================================================
    def _load_train_params(self) -> None:
        for panel in getattr(self, "train_panels", {}).values():
            panel.apply_train_params(
                self.settings.value(panel.train_params_setting_key(), {})
            )

    def _refresh_train_datasets(self) -> None:
        for panel in getattr(self, "train_panels", {}).values():
            panel.refresh_datasets()

    def _update_train_actions(self) -> None:
        for panel in getattr(self, "train_panels", {}).values():
            panel.update_actions()

    def is_training_running(self) -> bool:
        worker = getattr(self, "train_worker", None)
        return bool(getattr(self, "_train_active_panel", None)) or bool(
            worker is not None and worker.is_running()
        )

    def _mark_train_cancelled(self) -> None:
        panel = getattr(self, "_train_active_panel", None)
        if panel is not None:
            panel._train_cancel_requested = True

    def _on_train_event(self, event: dict) -> None:
        panel = getattr(self, "_train_active_panel", None)
        if panel is not None:
            panel.handle_event(event)

    def _on_train_finished(self, code: int) -> None:
        panel = getattr(self, "_train_active_panel", None)
        self._train_active_panel = None
        if panel is None:
            self._update_train_actions()
            return
        if self._closing:
            panel._train_cancel_requested = False
            return
        panel.handle_finished(code)
        self._update_train_actions()
        self._update_actions()
