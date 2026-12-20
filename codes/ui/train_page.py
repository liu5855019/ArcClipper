# codes/ui/train_page.py
# 训练页：扫描 {输出目录}/datasets/*_dataset，勾选要合并的数据集，
# 预览训练/验证划分并启动独立的训练子进程；只输出 best.pt，不自动替换 models/player_action.pt。

from __future__ import annotations

import json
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
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.pipeline.export_dataset import ACTION_ZH, ACTIONS
from codes.pipeline.paths import default_train_base_model
from codes.pipeline.train_action import (
    DEFAULT_BATCH,
    DEFAULT_COS_LR,
    DEFAULT_EPOCHS,
    DEFAULT_IMGSZ,
    DEFAULT_LR0,
    DEFAULT_PATIENCE,
    DEFAULT_VAL_RATIO,
    DEFAULT_WORKERS,
    new_run_dir,
    plan_problem,
    plan_split,
    scan_datasets,
)
from codes.ui.common import STATUS_COLORS, _fmt_duration, _page_header
from codes.ui.worker_client import PipelineProcess

# 进度条大致分成两段：整理数据集快照占 5%，训练 epoch 占其余 95%。
_BUILD_WEIGHT = 5
_TRAIN_WEIGHT = 100 - _BUILD_WEIGHT


def _format_counts(counts: dict | None) -> str:
    counts = counts or {}
    parts = []
    for action in ACTIONS:
        count = int(counts.get(action) or 0)
        if count > 0:
            parts.append(f"{ACTION_ZH.get(action, action)} {count}")
    return " · ".join(parts) if parts else "无"


class TrainPageMixin:
    def _init_train_state(self) -> None:
        """在主窗口搭建页面前创建训练进程和共享状态。"""
        self.train_worker = PipelineProcess(self)
        self.train_worker.event.connect(self._on_train_event)
        self.train_worker.finished.connect(self._on_train_finished)

        self._train_datasets: list[dict] = []
        self._train_plan: dict | None = None
        self._train_table_updating = False
        self._train_active = False
        self._train_cancel_requested = False
        self._train_run_dir: Path | None = None
        self._train_log_path: Path | None = None
        self._train_best: Path | None = None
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
    def _build_train_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(_page_header(
            "训练",
            "合并 datasets 下已整理的动作数据集来训练动作分类模型；"
            "训练只输出 best.pt，不会自动替换 models/player_action.pt。",
        ))

        layout.addWidget(self._build_train_dataset_box(), 2)
        layout.addLayout(self._build_train_bottom(), 3)

        self._refresh_train_datasets()
        return page

    def _build_train_dataset_box(self) -> QGroupBox:
        box = QGroupBox("训练数据集")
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
        self.train_select_all_btn = QPushButton("全选可用")
        self.train_select_all_btn.clicked.connect(self._select_all_train_datasets)
        top.addWidget(self.train_select_all_btn)
        self.train_clear_btn = QPushButton("清空选择")
        self.train_clear_btn.clicked.connect(self._clear_train_selection)
        top.addWidget(self.train_clear_btn)
        self.train_refresh_btn = QPushButton("刷新列表")
        self.train_refresh_btn.clicked.connect(self._refresh_train_datasets)
        top.addWidget(self.train_refresh_btn)
        layout.addLayout(top)

        self.train_table = QTableWidget(0, 5)
        self.train_table.setHorizontalHeaderLabels(["选择", "数据集", "图片", "类别分布", "状态"])
        self.train_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.train_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.train_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.train_table.verticalHeader().setVisible(False)
        self.train_table.verticalHeader().setDefaultSectionSize(28)
        self.train_table.setAlternatingRowColors(True)
        self.train_table.setShowGrid(False)
        self.train_table.setMinimumHeight(150)
        header = self.train_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.train_table.setColumnWidth(0, 44)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        self.train_table.setColumnWidth(3, 420)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        header.setToolTip("拖动表头分隔线可以调整「类别分布」列的宽度。")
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
        return box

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
        self.train_cancel_btn = QPushButton("取消训练")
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
        self.train_batch.setToolTip("批大小；显存/内存不足时调小。")

        self.train_lr0 = QDoubleSpinBox()
        self.train_lr0.setDecimals(4)
        self.train_lr0.setRange(0.0001, 1.0)
        self.train_lr0.setSingleStep(0.001)
        self.train_lr0.setValue(DEFAULT_LR0)
        self.train_lr0.setKeyboardTracking(False)
        self.train_lr0.setToolTip("初始学习率（参考 run.py 为 0.005）。")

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

        self.train_val_ratio = QDoubleSpinBox()
        self.train_val_ratio.setDecimals(2)
        self.train_val_ratio.setRange(0.01, 0.90)
        self.train_val_ratio.setSingleStep(0.05)
        self.train_val_ratio.setValue(DEFAULT_VAL_RATIO)
        self.train_val_ratio.setKeyboardTracking(False)
        self.train_val_ratio.setToolTip(
            "验证集比例，默认 0.20（20%）；多个数据集按视频划分，"
            "只选一个数据集时按类别随机划分。"
        )
        self.train_val_ratio.valueChanged.connect(self._update_train_preview)

        self.train_seed = QSpinBox()
        self.train_seed.setRange(0, 999999)
        self.train_seed.setValue(0)
        self.train_seed.setKeyboardTracking(False)
        self.train_seed.setToolTip("随机划分与训练种子。")
        self.train_seed.valueChanged.connect(self._update_train_preview)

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
            ("验证比例", self.train_val_ratio, 3, 0),
            ("随机种子", self.train_seed, 3, 1),
            ("设备", self.train_device, 4, 0),
            ("余弦学习率", self.train_cos_lr, 4, 1),
        ]
        for label_text, widget, row, col in fields:
            grid.addWidget(QLabel(label_text), row, col * 2)
            grid.addWidget(widget, row, col * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        grid.addWidget(QLabel("基础模型"), 5, 0)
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
            "固定使用 yolo26n-cls.pt 作为训练起点；训练结果只输出到训练目录，"
            "不会覆盖 models/player_action.pt。"
        )
        grid.addWidget(self.train_model_label, 5, 1, 1, 3)

        note = QLabel(
            "基础模型固定为 yolo26n-cls.pt，不可修改；训练只输出 best.pt。"
            "优化器固定 AdamW；数据增强固定为 run.py 预设。"
        )
        note.setStyleSheet("color:#8c959f; font-size:11px;")
        note.setWordWrap(True)
        note.setToolTip(
            "优化器：AdamW（使学习率 lr0 生效）\n"
            "数据增强：randaugment，translate 0.1，scale 0.2，degrees 5°，"
            "shear 1，erasing 0，perspective 0，fliplr 0.5，flipud 0，"
            "hsv_h 0.015，hsv_s 0.7，hsv_v 0.4"
        )
        grid.addWidget(note, 6, 0, 1, 4)
        return box

    def _build_train_result_box(self) -> QGroupBox:
        box = QGroupBox("训练结果")
        layout = QVBoxLayout(box)
        self.train_result_label = QLabel(
            "训练完成后在这里显示 best.pt 路径；需要时手动复制到 models/player_action.pt。"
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
        self.train_copy_model_btn = QPushButton("复制模型路径")
        self.train_copy_model_btn.setToolTip("复制 best.pt 的完整路径到剪贴板。")
        self.train_copy_model_btn.clicked.connect(self._copy_train_model_path)
        row.addWidget(self.train_copy_model_btn)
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
        self.train_log.setPlaceholderText("开始训练后，日志会写入训练目录并显示在这里。")
        layout.addWidget(self.train_log, 1)
        return box

    # ==================================================================
    # 数据集列表与划分预览
    # ==================================================================
    def _train_root_dir(self) -> Path:
        root = Path(self._out_root()).expanduser()
        try:
            return root.resolve()
        except OSError:
            return root

    def _selected_train_paths(self) -> set[str]:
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

    def _selected_train_datasets(self) -> list[dict]:
        selected = self._selected_train_paths()
        return [
            dataset
            for dataset in self._train_datasets
            if dataset.get("usable") and str(dataset.get("path")) in selected
        ]

    def _refresh_train_datasets(self) -> None:
        if not hasattr(self, "train_table"):
            return
        previous = self._selected_train_paths()
        root = self._train_root_dir()
        datasets_dir = root / "datasets"
        self.train_dir_label.setText(f"数据集目录：{datasets_dir}")
        try:
            datasets = scan_datasets(root)
        except OSError as exc:
            datasets = []
            self.train_preview.setText(f"扫描数据集失败：{exc}")
            self.train_preview.setStyleSheet("color:#cf222e;")
        self._train_datasets = datasets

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
                check.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                check.setCheckState(
                    Qt.CheckState.Checked
                    if usable and path in previous
                    else Qt.CheckState.Unchecked
                )
                if usable:
                    check.setToolTip("勾选后参与本次训练合并。")
                else:
                    check.setFlags(Qt.ItemFlag.ItemIsUserCheckable)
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
                    for action in ACTIONS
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

        self._update_train_preview()

    def _on_train_item_changed(self, item: QTableWidgetItem) -> None:
        if self._train_table_updating or item is None or item.column() != 0:
            return
        self._update_train_preview()

    def _select_all_train_datasets(self) -> None:
        self._set_all_train_checks(True)

    def _clear_train_selection(self) -> None:
        self._set_all_train_checks(False)

    def _set_all_train_checks(self, checked: bool) -> None:
        if self.is_training_running():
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
        if not self._train_datasets:
            self._train_plan = None
            self.train_preview.setText(
                "没有找到 *_dataset 数据集。请先在任务详情里点『导出数据集』，"
                f"导出到 {self._train_root_dir() / 'datasets'}。"
            )
            self.train_preview.setStyleSheet("color:#6e7781;")
            self._update_train_actions()
            return

        selected = self._selected_train_datasets()
        if not selected:
            self._train_plan = None
            self.train_preview.setText(
                "未选择数据集：勾选上方可用的数据集后会预览训练/验证划分；"
                "根目录未整理图片、todo 和 _duplicates 不计入。"
            )
            self.train_preview.setStyleSheet("color:#6e7781;")
            self._update_train_actions()
            return

        try:
            plan = plan_split(
                selected,
                val_ratio=float(self.train_val_ratio.value()),
                seed=int(self.train_seed.value()),
            )
        except Exception as exc:  # noqa: BLE001 - 预览不应让界面崩掉
            self._train_plan = None
            self.train_preview.setText(f"划分预览失败：{exc}")
            self.train_preview.setStyleSheet("color:#cf222e;")
            self._update_train_actions()
            return

        self._train_plan = plan
        counts = plan.get("counts") or {}
        train_counts = counts.get("train") or {}
        val_counts = counts.get("val") or {}
        train_total = sum(int(value or 0) for value in train_counts.values())
        val_total = sum(int(value or 0) for value in val_counts.values())
        total = train_total + val_total
        mode_text = (
            "按视频划分" if plan.get("mode") == "video" else "只有一个数据集，按类别随机划分"
        )
        lines = [
            (
                f"划分方式：{mode_text} · 验证比例 {float(plan.get('val_ratio', 0)):.0%}"
                f" · 随机种子 {plan.get('seed', 0)}"
            ),
            (
                f"已选 {len(selected)} 个数据集 · 共 {total} 张"
                f"（训练 {train_total} / 验证 {val_total}）"
            ),
            f"训练集：{_format_counts(train_counts)}",
            f"验证集：{_format_counts(val_counts)}",
        ]
        for warning in plan.get("warnings") or []:
            lines.append(f"提示：{warning}")
        problem = plan_problem(plan)
        if problem:
            lines.append(f"无法训练：{problem}")
        self.train_preview.setText("\n".join(lines))
        self.train_preview.setStyleSheet("color:#cf222e;" if problem else "color:#57606a;")
        self._update_train_actions()

    # ==================================================================
    # 按钮状态 / 运行状态
    # ==================================================================
    def is_training_running(self) -> bool:
        worker = getattr(self, "train_worker", None)
        return bool(getattr(self, "_train_active", False)) or bool(
            worker is not None and worker.is_running()
        )

    def _update_train_actions(self) -> None:
        if not hasattr(self, "train_start_btn"):
            return
        running = self.is_training_running()
        pipeline = self.worker.is_running()
        selected = self._selected_train_datasets()
        problem = plan_problem(self._train_plan) if self._train_plan else None
        plan_ok = bool(self._train_plan) and problem is None and bool(selected)

        self.train_start_btn.setEnabled(not running and not pipeline and plan_ok)
        if running:
            start_tip = "训练正在进行。"
        elif pipeline:
            start_tip = "还有任务在处理，等任务完成或取消后才能开始训练。"
        elif not self._train_datasets:
            start_tip = "没有找到可训练的数据集。"
        elif not selected:
            start_tip = "先勾选要参与训练的数据集。"
        elif problem:
            start_tip = problem
        else:
            start_tip = ""
        self.train_start_btn.setToolTip(start_tip)

        self.train_cancel_btn.setEnabled(running and not self._train_cancel_requested)
        enabled = not running
        self.train_refresh_btn.setEnabled(enabled)
        self.train_select_all_btn.setEnabled(enabled)
        self.train_clear_btn.setEnabled(enabled)
        self.train_table.setEnabled(enabled)
        for widget in (
            self.train_epochs,
            self.train_imgsz,
            self.train_batch,
            self.train_lr0,
            self.train_patience,
            self.train_workers,
            self.train_cos_lr,
            self.train_val_ratio,
            self.train_seed,
            self.train_device,
        ):
            widget.setEnabled(enabled)

        self.train_open_dir_btn.setEnabled(
            bool(self._train_run_dir and Path(self._train_run_dir).is_dir())
        )
        self.train_copy_model_btn.setEnabled(
            bool(self._train_best and Path(self._train_best).is_file())
        )

    def _set_train_progress(self, value: int) -> None:
        """训练有独立的进度状态，不能写法到当前任务的 task.json。"""
        value = max(0, min(int(value), 100))
        self._train_progress_value = value
        self.progress.setRange(0, 100)
        self.progress.setValue(value)

    def _set_train_footer(self, text: str, color: str | None = None) -> None:
        self._train_footer_text = text
        self._train_footer_color = color
        self._set_footer_status(text, color)

    # ==================================================================
    # 启动 / 取消
    # ==================================================================
    def _start_training(self) -> None:
        if self.is_training_running():
            return
        if self.worker.is_running():
            QMessageBox.information(
                self, "还有任务在处理", "等任务完成或取消后再开始训练。"
            )
            return

        selected = self._selected_train_datasets()
        if not selected:
            QMessageBox.information(self, "没有选择数据集", "先勾选至少一个可训练的数据集。")
            return

        plan = plan_split(
            selected,
            val_ratio=float(self.train_val_ratio.value()),
            seed=int(self.train_seed.value()),
        )
        problem = plan_problem(plan)
        if problem:
            QMessageBox.warning(self, "无法开始训练", problem)
            return

        model_path = default_train_base_model()
        if not model_path.is_file():
            QMessageBox.warning(self, "缺少基础模型", f"找不到基础模型：\n{model_path}")
            return

        run_dir = new_run_dir(self._train_root_dir())
        try:
            run_dir = run_dir.resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "无法创建训练目录", f"{run_dir}\n\n{exc}")
            return

        events_path = run_dir / "events.jsonl"
        log_path = run_dir / "train.log"
        job_path = run_dir / "job.json"
        job = {
            "datasets": [str(Path(dataset["path"]).resolve()) for dataset in selected],
            "run_dir": str(run_dir),
            "events": str(events_path),
            "log": str(log_path),
            "model": str(model_path),
            "epochs": int(self.train_epochs.value()),
            "imgsz": int(self.train_imgsz.value()),
            "batch": int(self.train_batch.value()),
            "lr0": float(self.train_lr0.value()),
            "patience": int(self.train_patience.value()),
            "workers": int(self.train_workers.value()),
            "cos_lr": bool(self.train_cos_lr.isChecked()),
            "device": str(self.train_device.currentData()),
            "val_ratio": float(self.train_val_ratio.value()),
            "seed": int(self.train_seed.value()),
        }
        try:
            events_path.unlink(missing_ok=True)
            job_path.write_text(
                json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            QMessageBox.warning(self, "无法写入训练配置", f"{job_path}\n\n{exc}")
            return

        self._train_plan = plan
        self._train_run_dir = run_dir
        self._train_log_path = log_path
        self._train_best = None
        self._train_result = None
        self._train_error = None
        self._train_error_traceback = ""
        self._train_cancel_requested = False
        self._train_epoch_current = 0
        self._train_epoch_total = int(job["epochs"])
        self._train_epoch_mark = None
        self._train_build_mark = None
        self._train_started_at = time.monotonic()
        self._train_active = True

        self.train_log_path_label.setText(f"日志：{log_path}")
        self.train_log.clear()
        self.train_result_label.setText("训练进行中，完成后在这里显示 best.pt 路径。")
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
            self._train_active = False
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
        if not self.is_training_running() or not self.train_worker.is_running():
            return
        self._train_cancel_requested = True
        self._set_train_footer(
            "训练中 · 正在取消…", STATUS_COLORS.get(task_store.STATUS_RUNNING)
        )
        self._update_train_actions()
        self.train_worker.cancel()

    # ==================================================================
    # 训练子进程事件
    # ==================================================================
    def _on_train_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "run_start":
            self._train_build_mark = (time.monotonic(), 0)
            self._train_epoch_current = 0
            self._train_epoch_mark = None
            self._train_epoch_total = int(
                event.get("epochs") or self._train_epoch_total or DEFAULT_EPOCHS
            )
            self._set_train_progress(0)
            self._set_train_footer(
                "训练中 · 正在整理数据集快照", STATUS_COLORS.get(task_store.STATUS_RUNNING)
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
            self._train_result = event
            best = str(event.get("best") or "")
            self._train_best = Path(best) if best else None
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
        if key == "build":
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
            self._set_train_progress(int(_BUILD_WEIGHT * fraction))
            if current >= total:
                tail = " · 准备训练…"
            else:
                tail = eta_text
            self._set_train_footer(
                f"训练中 · 整理数据集 {current}/{total}{tail}",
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
        self._set_train_progress(int(_BUILD_WEIGHT + _TRAIN_WEIGHT * fraction))
        tail = " · 正在收尾…" if done >= total else eta_text
        self._set_train_footer(
            f"训练中 · Epoch {done}/{total}{tail}",
            STATUS_COLORS.get(task_store.STATUS_RUNNING),
        )

    def _on_train_finished(self, code: int) -> None:
        if self._closing:
            self._train_active = False
            return
        self._train_active = False
        self._refresh_train_log_view()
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

    def _show_train_result(self, event: dict) -> None:
        best = str(event.get("best") or "")
        self._train_best = Path(best) if best else None
        if not best:
            self.train_result_label.setText("训练完成，但没有返回 best.pt 路径。")
            self.train_result_label.setStyleSheet("color:#9a6700;")
            return
        lines = [f"best.pt：{best}"]
        metrics = event.get("metrics") or {}
        parts: list[str] = []
        top1 = metrics.get("metrics/accuracy_top1")
        top5 = metrics.get("metrics/accuracy_top5")
        if isinstance(top1, (int, float)):
            parts.append(f"Top-1 {float(top1) * 100:.2f}%")
        if isinstance(top5, (int, float)):
            parts.append(f"Top-5 {float(top5) * 100:.2f}%")
        elapsed = event.get("elapsed")
        if elapsed is not None:
            parts.append(f"用时 {elapsed} 秒")
        completed = event.get("completed_epochs")
        epochs = event.get("epochs")
        if completed is not None and epochs:
            parts.append(f"完成 {int(completed)}/{int(epochs)} 轮")
        if parts:
            lines.append(" · ".join(parts))
        lines.append("未自动替换 models/player_action.pt；需要时手动复制上面的 best.pt。")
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

    def _copy_train_model_path(self) -> None:
        if not self._train_best or not Path(self._train_best).is_file():
            return
        QApplication.clipboard().setText(str(self._train_best))
        self.train_copy_model_btn.setText("已复制模型路径")
        QTimer.singleShot(1200, self._reset_train_copy_text)

    def _reset_train_copy_text(self) -> None:
        try:
            self.train_copy_model_btn.setText("复制模型路径")
        except RuntimeError:  # 窗口已经关掉了
            pass
