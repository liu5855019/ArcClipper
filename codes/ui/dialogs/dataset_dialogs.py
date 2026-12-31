# codes/ui/dialogs/dataset_dialogs.py
# 数据集分类统计对话框；去重预览在 dedupe_dialog.py，按分类浏览/编辑在 players_editor.py。
# 这里保留 DedupeReviewDialog 与 DatasetActionBrowserDialog 的模块级导入，方便测试替换。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline.export_dataset import (
    ACTION_ZH,
    DEDUPE_THRESHOLD,
    DUPLICATES_DIR,
    TODO_DIR,
    action_label,
    dataset_sport_from_path,
    todo_image_count,
)
from codes.pipeline.task import SPORT_BADMINTON, normalize_sport
from codes.pipeline.train_action import (
    actions_for_sport,
    dataset_summary_counts,
    recommended_ratios_for_sport,
)
from codes.ui.core.common import _make_selectable
from codes.ui.dialogs.dataset_ratio import RATIO_GAP, style_ratio_item
from codes.ui.dialogs.dedupe_dialog import DedupeReviewDialog
from codes.ui.dialogs.players_editor import DatasetActionBrowserDialog
from codes.ui.widgets.controls import _CopyableTableWidget


class DatasetSummaryDialog(QDialog):
    """数据集全部分类后的分布统计；可按分类浏览/编辑或打开去重预览。"""

    def __init__(
        self,
        export_dir: Path,
        parent=None,
        sport: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._export_dir = Path(export_dir)
        self._sport = normalize_sport(
            sport if sport else dataset_sport_from_path(self._export_dir)
        )

        self.setWindowTitle("数据集分类总览")
        self.resize(800, 500)
        layout = QVBoxLayout(self)

        self.tip = _make_selectable(QLabel())
        layout.addWidget(self.tip)

        self.table = _CopyableTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(
            ["分类", "数量", "实际比例", "推荐比例", "操作"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 5):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
            header_item = self.table.horizontalHeaderItem(column)
            if header_item is not None:
                align = (
                    Qt.AlignmentFlag.AlignCenter
                    if column == 4
                    else Qt.AlignmentFlag.AlignRight
                )
                header_item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        bottom.addWidget(_make_selectable(QLabel("相似阈值")))
        self.threshold = QSpinBox()
        self.threshold.setRange(0, 16)
        self.threshold.setValue(DEDUPE_THRESHOLD)
        self.threshold.setToolTip(
            "查重时使用的感知哈希阈值：0 只找几乎完全相同的图，越大找出的相似图越多（推荐 5）"
        )
        bottom.addWidget(self.threshold)
        self.status = _make_selectable(QLabel(""))
        self.status.setStyleSheet("color:#8c959f;")
        bottom.addWidget(self.status, 1)
        open_btn = QPushButton("打开目录")
        open_btn.clicked.connect(self._open_dir)
        bottom.addWidget(open_btn)
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        layout.addLayout(bottom)

        self._refresh()

    def _refresh(self) -> None:
        actions = actions_for_sport(self._sport)
        counts = dataset_summary_counts(self._export_dir, self._sport)
        recommended_ratios = recommended_ratios_for_sport(self._sport)
        todo_count = todo_image_count(self._export_dir)
        total = sum(int(counts.get(action, 0) or 0) for action in actions)
        merge_note = ""
        if self._sport == SPORT_BADMINTON:
            merge_note = (
                "按羽毛球训练 3 类统计（发球并入打球，准备打球/捡球并入站立）；"
            )
        self.tip.setText(
            f"{merge_note}共 {total} 张；todo 未分类 {todo_count} 张"
            f"（不计入合计和比例）；"
            f"实际比例高于推荐 {RATIO_GAP:.0%} 以上标红，"
            f"低于推荐 {RATIO_GAP:.0%} 以上标蓝，差值在 {RATIO_GAP:.0%} 内标绿。"
        )
        table = self.table
        table.setRowCount(len(actions) + 2)
        for row, action in enumerate(actions):
            count = int(counts.get(action, 0) or 0)
            ratio = count / total if total else 0.0
            recommended = recommended_ratios.get(action, 0.0)
            values = [
                action_label(action),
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
                if column == 2:
                    style_ratio_item(item, ratio, recommended)
                table.setItem(row, column, item)

            action_widget = QWidget()
            actions_layout = QHBoxLayout(action_widget)
            actions_layout.setContentsMargins(0, 0, 0, 0)
            actions_layout.setSpacing(6)
            browse_btn = QPushButton("浏览")
            browse_btn.setToolTip(f"逐张浏览 {ACTION_ZH.get(action, action)} 分类下的图片")
            browse_btn.setEnabled(count > 0)
            browse_btn.clicked.connect(
                lambda _=False, a=action: self._browse_action(a)
            )
            actions_layout.addWidget(browse_btn)
            dedupe_btn = QPushButton("去重…")
            dedupe_btn.setToolTip(
                f"计算 {action} 中的相似重复图并打开预览，由你决定移走哪些；不会自动移动文件"
            )
            dedupe_btn.setEnabled(count > 1)
            dedupe_btn.clicked.connect(
                lambda _=False, a=action: self._review_dedupe(a)
            )
            actions_layout.addWidget(dedupe_btn)
            table.setCellWidget(row, 4, action_widget)

        todo_row = len(actions)
        for column, text in enumerate(
            [action_label(TODO_DIR), str(todo_count), "—", "—"]
        ):
            item = QTableWidgetItem(text)
            if column > 0:
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            table.setItem(todo_row, column, item)
        todo_actions = QWidget()
        todo_layout = QHBoxLayout(todo_actions)
        todo_layout.setContentsMargins(0, 0, 0, 0)
        todo_layout.setSpacing(6)
        todo_browse_btn = QPushButton("浏览")
        todo_browse_btn.setToolTip("逐张浏览 todo 未分类图片并重新归类")
        todo_browse_btn.setEnabled(todo_count > 0)
        todo_browse_btn.clicked.connect(
            lambda _=False: self._browse_action(TODO_DIR)
        )
        todo_layout.addWidget(todo_browse_btn)
        table.setCellWidget(todo_row, 4, todo_actions)

        total_row = len(actions) + 1
        for column, text in enumerate(["合计", str(total), "100%", "", ""]):
            item = QTableWidgetItem(text)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            if column > 0:
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            table.setItem(total_row, column, item)

    def _browse_action(self, action: str) -> None:
        dialog = DatasetActionBrowserDialog(
            self._export_dir, action, self, sport=self._sport
        )
        dialog.exec()
        dialog.deleteLater()
        self._refresh()

    def _review_dedupe(self, action: str) -> None:
        dialog = DedupeReviewDialog(
            self._export_dir,
            action,
            self.threshold.value(),
            self,
            sport=self._sport,
        )
        dialog.exec()
        moved = dialog.moved_count
        dialog.deleteLater()
        self._refresh()
        if moved:
            self.status.setText(
                f"已把 {moved} 张图片从 {action} 移到 {DUPLICATES_DIR}/{action}"
            )

    def _open_dir(self) -> None:
        if self._export_dir.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._export_dir)))
