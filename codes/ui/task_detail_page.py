# codes/ui/task_detail_page.py
# 任务详情页：阶段表、运行日志、产物查看/删除、阶段可视化、继续与编辑任务。

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.pipeline.config import PipelineConfig
from codes.pipeline.export_dataset import (
    ACTION_ZH,
    CONFIDENCE_THRESHOLD,
    DEDUPE_THRESHOLD,
    DUPLICATES_DIR,
    RECOMMENDED_RATIOS,
    dataset_counts,
    dataset_dir,
    move_to_duplicates,
    players_export_dir,
)
from codes.ui.common import (
    PREVIEW_STAGES,
    STAGE_STATUS_COLORS,
    STATUS_COLORS,
    _annotated_path,
    _detail_meta_text,
    _make_selectable,
    _path_size_text,
    _read_task_log,
    _stage_artifacts,
    _stages_for_task,
    _task_log_path,
    _task_stem,
)
from codes.ui.players_editor import DatasetActionBrowserDialog, PlayersEditorDialog
from codes.ui.widgets import (
    _CopyableListWidget,
    _CopyableTableWidget,
    _DoubleClickFilter,
    _ExportThread,
    _FindDuplicatesThread,
    _ImageView,
    _PreviewThread,
)

_RATIO_GAP = 0.05
_RATIO_STYLES = {
    "high": ("#cf222e", "#ffebe9"),  # 高于推荐 5 个百分点以上：红色
    "low": ("#0969da", "#ddf4ff"),   # 低于推荐 5 个百分点以上：蓝色
    "ok": ("#1a7f37", "#dafbe1"),    # 差值在 5 个百分点以内：绿色
}


def _style_ratio_item(item: QTableWidgetItem, ratio: float, recommended: float) -> None:
    diff = ratio - recommended
    if diff > _RATIO_GAP:
        state = "high"
    elif diff < -_RATIO_GAP:
        state = "low"
    else:
        state = "ok"
    color, background = _RATIO_STYLES[state]
    item.setForeground(QColor(color))
    item.setBackground(QColor(background))
    font = item.font()
    font.setBold(True)
    item.setFont(font)


class DatasetSummaryDialog(QDialog):
    """数据集全部分类后的分布统计；可按分类浏览/编辑或打开去重预览。"""

    def __init__(self, export_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self._export_dir = Path(export_dir)

        self.setWindowTitle("数据集已全部分类")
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
        counts = dataset_counts(self._export_dir)
        total = sum(counts.values())
        self.tip.setText(
            f"共 {total} 张；实际比例高于推荐 {_RATIO_GAP:.0%} 以上标红，"
            f"低于推荐 {_RATIO_GAP:.0%} 以上标蓝，差值在 {_RATIO_GAP:.0%} 内标绿。"
        )
        table = self.table
        table.setRowCount(len(counts) + 1)
        for row, (action, count) in enumerate(counts.items()):
            ratio = count / total if total else 0.0
            recommended = RECOMMENDED_RATIOS.get(action, 0.0)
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
                if column == 2:
                    _style_ratio_item(item, ratio, recommended)
                table.setItem(row, column, item)

            actions = QWidget()
            actions_layout = QHBoxLayout(actions)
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
            table.setCellWidget(row, 4, actions)

        total_row = len(counts)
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
        dialog = DatasetActionBrowserDialog(self._export_dir, action, self)
        dialog.exec()
        dialog.deleteLater()
        self._refresh()

    def _review_dedupe(self, action: str) -> None:
        dialog = DedupeReviewDialog(
            self._export_dir, action, self.threshold.value(), self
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


class DedupeReviewDialog(QDialog):
    """查重结果预览：只计算并展示重复组，由用户勾选要移走的图片。"""

    THUMB_WIDTH = 150
    THUMB_HEIGHT = 190
    GRID_COLUMNS = 4

    def __init__(
        self,
        export_dir: Path,
        action: str,
        threshold: int = DEDUPE_THRESHOLD,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._export_dir = Path(export_dir)
        self._action = action
        self._folder = self._export_dir / action
        self._groups: list[list[str]] = []
        self._selected: set[str] = set()
        self._current_group = -1
        self._thread: _FindDuplicatesThread | None = None
        self._icons: dict[str, QIcon] = {}
        self.moved_count = 0

        self.setWindowTitle(f"去重 - {self._export_dir.name} / {action}")
        self.resize(1100, 800)
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.info_label = _make_selectable(QLabel(""))
        top.addWidget(self.info_label, 1)
        top.addWidget(_make_selectable(QLabel("相似阈值")))
        self.threshold = QSpinBox()
        self.threshold.setRange(0, 16)
        self.threshold.setValue(threshold)
        self.threshold.setToolTip(
            "感知哈希汉明距离阈值：0 只找几乎完全相同的图，越大找出的相似图越多（推荐 5）"
        )
        top.addWidget(self.threshold)
        self.recompute_btn = QPushButton("重新计算")
        self.recompute_btn.clicked.connect(self._start_analysis)
        top.addWidget(self.recompute_btn)
        layout.addLayout(top)

        self.stats_table = _CopyableTableWidget(0, 5, self)
        self.stats_table.setHorizontalHeaderLabels(
            ["分类", "数量", "实际比例", "移走后比例", "推荐比例"]
        )
        self.stats_table.verticalHeader().setVisible(False)
        self.stats_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stats_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.stats_table.setShowGrid(False)
        self.stats_table.setAlternatingRowColors(True)
        self.stats_table.setFixedHeight(90)
        stats_header = self.stats_table.horizontalHeader()
        stats_header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for column in range(1, 5):
            header_item = self.stats_table.horizontalHeaderItem(column)
            if header_item is not None:
                header_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
        layout.addWidget(self.stats_table)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.group_list = _CopyableListWidget()
        self.group_list.setMinimumWidth(280)
        self.group_list.setIconSize(QSize(60, 76))
        self.group_list.setSpacing(4)
        self.group_list.currentRowChanged.connect(self._show_group)
        self.group_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.group_list.customContextMenuRequested.connect(self._show_group_menu)
        splitter.addWidget(self.group_list)

        self.cards_widget = QWidget()
        self.cards_layout = QGridLayout(self.cards_widget)
        self.cards_layout.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )
        self.cards_area = QScrollArea()
        self.cards_area.setWidgetResizable(True)
        self.cards_area.setWidget(self.cards_widget)
        splitter.addWidget(self.cards_area)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        bottom = QHBoxLayout()
        self.status_label = _make_selectable(QLabel(""))
        bottom.addWidget(self.status_label, 1)
        self.select_all_btn = QPushButton("全选建议")
        self.select_all_btn.setToolTip("每组默认只移走除第一张（建议保留）以外的重复图")
        self.select_all_btn.clicked.connect(self._select_suggested)
        bottom.addWidget(self.select_all_btn)
        self.clear_btn = QPushButton("全部不选")
        self.clear_btn.clicked.connect(self._clear_selection)
        bottom.addWidget(self.clear_btn)
        self.move_btn = QPushButton("移走选中")
        self.move_btn.clicked.connect(self._move_selected)
        bottom.addWidget(self.move_btn)
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.reject)
        bottom.addWidget(close_btn)
        layout.addLayout(bottom)

        self._refresh_distribution()
        self._update_selection_ui()
        self._start_analysis()

    def _start_analysis(self) -> None:
        if self._thread is not None:
            return
        self._groups = []
        self._selected.clear()
        self._current_group = -1
        self.group_list.blockSignals(True)
        self.group_list.clear()
        self.group_list.blockSignals(False)
        self._clear_cards()
        self.info_label.setText("正在计算重复图…")
        self.group_list.setEnabled(False)
        self.threshold.setEnabled(False)
        self.recompute_btn.setEnabled(False)
        self._refresh_distribution()
        self._update_selection_ui()

        thread = _FindDuplicatesThread(
            self._export_dir, self._action, self.threshold.value(), self
        )
        self._thread = thread
        thread.progress.connect(self._on_progress)
        thread.done.connect(self._on_groups)
        thread.failed.connect(self._on_failed)
        thread.finished.connect(self._on_finished)
        thread.start()

    def _on_progress(self, current: int, total: int) -> None:
        self.info_label.setText(f"正在计算重复图… {current}/{total}")

    def _on_groups(self, groups: list[list[str]]) -> None:
        # 按重复组里的图片数量从大到小排序，数量相同按代表图文件名排序。
        self._groups = sorted(
            (list(group) for group in groups),
            key=lambda group: (-len(group), group[0]),
        )
        self._selected = {name for group in self._groups for name in group[1:]}
        self._populate_group_list()
        self._refresh_distribution()
        self._update_info_text()
        self._update_selection_ui()

    def _populate_group_list(self, select_row: int = 0) -> None:
        self.group_list.blockSignals(True)
        self.group_list.clear()
        for index, group in enumerate(self._groups):
            item = QListWidgetItem(self._group_item_text(index))
            item.setToolTip(group[0])
            icon = self._group_icon(group[0])
            if not icon.isNull():
                item.setIcon(icon)
            self.group_list.addItem(item)
        self.group_list.blockSignals(False)
        if self._groups:
            row = max(0, min(select_row, len(self._groups) - 1))
            self.group_list.setCurrentRow(row)
            self._show_group(row)
        else:
            self._current_group = -1
            self._clear_cards()

    def _update_info_text(self) -> None:
        if not self._groups:
            self.info_label.setText("没有找到重复图（或已全部处理）；可以调大相似阈值后重新计算。")
            return
        extras = sum(len(group) - 1 for group in self._groups)
        self.info_label.setText(
            f"找到 {len(self._groups)} 组重复，共 {extras} 张重复图（按组大小从大到小）；"
            "右侧勾选要移走的图片（每组第一张默认为建议保留）。"
        )

    def _refresh_distribution(self) -> None:
        """去重页只显示当前分类：数量、实际比例、移走选中后的比例、推荐比例。"""
        counts = dataset_counts(self._export_dir)
        total = sum(counts.values())
        count = counts.get(self._action, 0)
        ratio = count / total if total else 0.0
        recommended = RECOMMENDED_RATIOS.get(self._action, 0.0)
        selected = len(self._selected)
        projected_total = total - selected
        projected_count = count - selected
        projected = projected_count / projected_total if projected_total else 0.0
        values = [
            f"{ACTION_ZH.get(self._action, self._action)}（{self._action}）",
            str(count),
            f"{ratio:.1%}",
            f"{projected:.1%}",
            f"{recommended:.0%}",
        ]
        table = self.stats_table
        table.setRowCount(1)
        for column, text in enumerate(values):
            item = QTableWidgetItem(text)
            if column > 0:
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            if column in (2, 3):
                value = ratio if column == 2 else projected
                _style_ratio_item(item, value, recommended)
            elif column == 0:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            table.setItem(0, column, item)

    def _on_failed(self, message: str) -> None:
        self.info_label.setText("计算失败")
        QMessageBox.warning(self, "计算重复失败", message)

    def _on_finished(self) -> None:
        thread = self._thread
        self._thread = None
        self.group_list.setEnabled(True)
        self.threshold.setEnabled(True)
        self.recompute_btn.setEnabled(True)
        self._update_selection_ui()
        if thread is not None:
            thread.deleteLater()

    def _group_item_text(self, index: int) -> str:
        group = self._groups[index]
        chosen = sum(1 for name in group if name in self._selected)
        return f"共 {len(group)} 张 · 重复 {len(group) - 1}\n已选 {chosen}"

    def _group_icon(self, name: str) -> QIcon:
        icon = self._icons.get(name)
        if icon is not None:
            return icon
        pixmap = QPixmap(str(self._folder / name))
        if pixmap.isNull():
            icon = QIcon()
        else:
            scaled = pixmap.scaled(
                60,
                76,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            icon = QIcon(scaled)
        self._icons[name] = icon
        return icon

    def _update_selection_ui(self) -> None:
        count = len(self._selected)
        self.status_label.setText(
            f"已选 {count} 张，将移到 {DUPLICATES_DIR}/{self._action}"
        )
        self.move_btn.setText(f"移走选中（{count}）")
        idle = self._thread is None
        has_groups = bool(self._groups)
        self.move_btn.setEnabled(count > 0 and idle)
        self.select_all_btn.setEnabled(has_groups and idle)
        self.clear_btn.setEnabled(count > 0 and idle)
        if 0 <= self._current_group < len(self._groups):
            item = self.group_list.item(self._current_group)
            if item is not None:
                item.setText(self._group_item_text(self._current_group))

    def _show_group(self, row: int) -> None:
        if row < 0 or row >= len(self._groups):
            self._current_group = -1
            self._clear_cards()
            return
        self._current_group = row
        self._clear_cards()
        group = self._groups[row]
        for index, name in enumerate(group):
            card = self._make_card(name, is_representative=index == 0)
            self.cards_layout.addWidget(
                card, index // self.GRID_COLUMNS, index % self.GRID_COLUMNS
            )
        self.cards_area.verticalScrollBar().setValue(0)

    def _make_card(self, name: str, is_representative: bool) -> QWidget:
        card = QWidget()
        card.setFixedWidth(self.THUMB_WIDTH + 12)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        thumb = QLabel()
        thumb.setFixedSize(self.THUMB_WIDTH, self.THUMB_HEIGHT)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setStyleSheet("background:#111;")
        pixmap = QPixmap(str(self._folder / name))
        if not pixmap.isNull():
            thumb.setPixmap(
                pixmap.scaled(
                    self.THUMB_WIDTH,
                    self.THUMB_HEIGHT,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        layout.addWidget(thumb)

        label = _make_selectable(QLabel(self._frame_label(name)))
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setToolTip(name)
        layout.addWidget(label)

        text = "移走（建议保留）" if is_representative else "移走"
        box = QCheckBox(text)
        box.setToolTip(name)
        box.setChecked(name in self._selected)
        box.toggled.connect(lambda on, n=name: self._on_toggle(n, on))
        layout.addWidget(box)
        return card

    @staticmethod
    def _frame_label(name: str) -> str:
        parts = Path(name).stem.rsplit("_", 2)
        if len(parts) == 3 and parts[1].isdigit():
            return f"帧 {parts[1]} · {parts[2]}"
        return Path(name).stem

    def _clear_cards(self) -> None:
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _on_toggle(self, name: str, checked: bool) -> None:
        if checked:
            self._selected.add(name)
        else:
            self._selected.discard(name)
        self._refresh_distribution()
        self._update_selection_ui()

    def _refresh_views(self) -> None:
        self._show_group(self._current_group)
        for index in range(len(self._groups)):
            item = self.group_list.item(index)
            if item is not None:
                item.setText(self._group_item_text(index))
        self._refresh_distribution()
        self._update_selection_ui()

    def _select_suggested(self) -> None:
        self._selected = {name for group in self._groups for name in group[1:]}
        self._refresh_views()

    def _show_group_menu(self, pos) -> None:
        if self._thread is not None or not self._groups:
            return
        item = self.group_list.itemAt(pos)
        if item is None:
            return
        row = self.group_list.row(item)
        if row < 0 or row >= len(self._groups):
            return
        self.group_list.setCurrentRow(row)
        menu = QMenu(self)
        recommended = menu.addAction("推荐去重")
        recommended.setToolTip("只保留第一张，移走其余重复图")
        half = menu.addAction("去除一半(隔一去一)")
        half.setToolTip("保留第 1、3、5…张，移走第 2、4、6…张")
        chosen = menu.exec(self.group_list.viewport().mapToGlobal(pos))
        if chosen is recommended:
            self._apply_group_rule(row, recommended=True)
        elif chosen is half:
            self._apply_group_rule(row, recommended=False)

    def _apply_group_rule(self, row: int, recommended: bool) -> None:
        """直接对当前组执行去重：推荐去重保留第一张，去除一半保留奇数位。"""
        if row < 0 or row >= len(self._groups):
            return
        group = self._groups[row]
        chosen = group[1:] if recommended else group[1::2]
        if not chosen:
            return
        self._selected.difference_update(group)
        moved = self._move_chosen(sorted(chosen))
        if moved is None:
            return
        rule = "推荐去重" if recommended else "去除一半(隔一去一)"
        self.status_label.setText(
            f"当前组已按「{rule}」移走 {moved} 张；剩余 {len(self._groups)} 组重复，"
            f"共 {sum(len(g) - 1 for g in self._groups)} 张重复图"
        )

    def _clear_selection(self) -> None:
        self._selected.clear()
        self._refresh_views()

    def _move_selected(self) -> None:
        chosen = sorted(self._selected)
        if not chosen:
            return
        answer = QMessageBox.question(
            self,
            "移走选中",
            f"确定把 {len(chosen)} 张图片移到 {DUPLICATES_DIR}/{self._action}？\n"
            "之后可在该文件夹里找到并手动移回。",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        moved = self._move_chosen(chosen)
        if moved is None:
            return
        self.status_label.setText(
            f"已移走 {moved} 张；剩余 {len(self._groups)} 组重复，"
            f"共 {sum(len(group) - 1 for group in self._groups)} 张重复图"
        )

    def _move_chosen(self, chosen: list[str]) -> int | None:
        """把指定图片移到 _duplicates 并同步刷新重复组；失败返回 None。"""
        try:
            moved = move_to_duplicates(self._export_dir, self._action, chosen)
        except OSError as exc:
            QMessageBox.warning(self, "移走失败", str(exc))
            return None
        self.moved_count += moved
        # 不关闭窗口：从重复组里去掉已移走的图，刷新比例和剩余重复组。
        old_row = self._current_group
        moved_set = set(chosen)
        self._groups = [
            [name for name in group if name not in moved_set]
            for group in self._groups
        ]
        self._groups = [group for group in self._groups if len(group) > 1]
        self._selected.difference_update(moved_set)
        self._populate_group_list(select_row=old_row)
        self._refresh_distribution()
        self._update_info_text()
        self._update_selection_ui()
        return moved

    def done(self, result: int) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.requestInterruption()
            self._thread.wait(5000)
        super().done(result)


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
        self.detail_title = _make_selectable(QLabel("任务详情"))
        self.detail_title.setStyleSheet("font-size:18px; font-weight:bold;")
        header.addWidget(self.detail_title, 1)
        self.detail_start_btn = QPushButton("开始任务")
        self.detail_start_btn.setToolTip("继续这个未完成的任务；已完成阶段会复用。")
        self.detail_start_btn.clicked.connect(self._resume_task)
        header.addWidget(self.detail_start_btn)
        self.detail_edit_btn = QPushButton("编辑任务")
        self.detail_edit_btn.setToolTip(
            "载入这个任务的选区和参数，在任务页修改后重新开始；视频地址和运动项目不可改。"
        )
        self.detail_edit_btn.clicked.connect(self._edit_task)
        header.addWidget(self.detail_edit_btn)
        self.detail_cancel_btn = QPushButton("取消任务")
        self.detail_cancel_btn.clicked.connect(self._cancel_run)
        header.addWidget(self.detail_cancel_btn)
        layout.addLayout(header)

        self.detail_meta = _make_selectable(QLabel(""))
        self.detail_meta.setStyleSheet("color:#6e7781;")
        self.detail_meta.setWordWrap(True)
        layout.addWidget(self.detail_meta)

        splitter = QSplitter(Qt.Orientation.Vertical)

        stages_box = QWidget()
        stages_layout = QVBoxLayout(stages_box)
        stages_layout.setContentsMargins(0, 0, 0, 0)
        stages_layout.setSpacing(6)
        stages_header = QHBoxLayout()
        stages_title = _make_selectable(QLabel("处理阶段"))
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
        self.stage_table = _CopyableTableWidget(0, 4)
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
        hint = _make_selectable(QLabel(
            "双击阶段：人物检测 / 选区找人 / 动作分类会生成可视化图；"
            "回合分段进入分段编辑页；合成成片直接播放成片。"
        ))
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
            "点击后选择导出方式：直接导出 / 按预测结果导出 / "
            f"按大于 {CONFIDENCE_THRESHOLD:g} 可信度导出。\n"
            "读取动作分类结果，把每帧每名运动员裁剪后按运动项目导出到 输出目录\\tt_datasets（乒乓球）"
            "或 dmt_datasets（羽毛球）下的 <视频名>_dataset 文件夹，\n"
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
        self.log_path_label = _make_selectable(QLabel(""))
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
        if self.is_training_running():
            QMessageBox.information(
                self, "正在训练", "模型训练进行中，等训练完成或取消后再开始任务。"
            )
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
        self._apply_global_models(cfg, task_store.task_sport(task))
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
            placeholder = _make_selectable(QLabel("-"))
            placeholder.setStyleSheet("color:#8c959f;")
            layout.addWidget(placeholder)
            outer.addWidget(content)
            return cell
        for path in artifacts:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            name = _make_selectable(QLabel(path.name + ("/" if path.is_dir() else "")))
            name.setToolTip(str(path))
            name.setStyleSheet("font-size:11px;")
            size = _make_selectable(QLabel(_path_size_text(path)))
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
        counter = _make_selectable(QLabel())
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
        listing = _CopyableListWidget()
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
        out_root = self._out_root()
        dataset_name = work.name
        sport = task_store.task_sport(task)
        export_dir = players_export_dir(out_root, dataset_name, sport)
        if export_dir is not None:
            self.detail_players_export_btn.hide()
            self.detail_players_edit_btn.show()
            self.detail_players_edit_btn.setEnabled(not blocked)
            return

        self.detail_players_edit_btn.hide()
        self.detail_players_export_btn.show()
        frames = bool(_stage_artifacts(work, stem, "frames", task.get("config") or {}))
        action_ok = (work / f"{stem}_3_classify_action.json").is_file()
        target_dir = dataset_dir(out_root, dataset_name, sport)
        dataset_exists = target_dir.exists()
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
                "点击后选择导出方式：直接导出 / 按预测结果导出 / "
                f"按大于 {CONFIDENCE_THRESHOLD:g} 可信度导出。\n"
                "读取动作分类结果，把每帧每名运动员裁剪后导出到\n"
                f"{target_dir} 文件夹，\n"
                "同时生成 labels.json；文件名带视频名防重名，bbox 左右扩 20%、上下扩 10%"
            )
        self.detail_players_export_btn.setToolTip(tip)

    def _ask_export_mode(self) -> str | None:
        """点击导出后让用户选择导出方式；关闭或取消返回 None。"""
        box = QMessageBox(self)
        box.setWindowTitle("导出数据集")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("请选择导出方式：")
        box.setInformativeText(
            "直接导出：全部裁剪图放到数据集根目录，逐张手动编辑分类。\n"
            "按预测结果导出：按动作预测结果直接放进对应动作文件夹。\n"
            f"按大于 {CONFIDENCE_THRESHOLD:g} 可信度导出：预测可信度大于 "
            f"{CONFIDENCE_THRESHOLD:g} 的按预测结果放进对应动作文件夹，"
            "其余的留在根目录待编辑。"
        )
        direct_btn = box.addButton("直接导出", QMessageBox.ButtonRole.ActionRole)
        predicted_btn = box.addButton(
            "按预测结果导出", QMessageBox.ButtonRole.ActionRole
        )
        confident_btn = box.addButton(
            f"按大于 {CONFIDENCE_THRESHOLD:g} 可信度导出",
            QMessageBox.ButtonRole.ActionRole,
        )
        cancel_btn = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(direct_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is direct_btn:
            return "direct"
        if clicked is predicted_btn:
            return "predicted"
        if clicked is confident_btn:
            return "confident"
        return None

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
        out_dir = dataset_dir(self._out_root(), work.name, task_store.task_sport(task))
        if out_dir.exists():
            QMessageBox.information(
                self, "导出数据集",
                "数据集文件夹已存在，只能导出一次。\n如需重新导出，请先删除该文件夹。\n\n"
                f"{out_dir}",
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
        mode = self._ask_export_mode()
        if mode is None:
            return

        thread = _ExportThread(action_source, out_dir, stem, self, mode=mode)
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
        mode = str(result.get("mode") or "direct")
        filed = int(result.get("filed") or 0)
        threshold_text = f"{CONFIDENCE_THRESHOLD:g}"
        if mode == "predicted":
            pending = max(saved - filed, 0)
            if pending:
                text = (
                    f"已按预测结果导出 {saved} 张裁剪图（{filed} 张已归入对应动作文件夹，"
                    f"{pending} 张未识别预测、留在根目录待编辑）并生成 labels.json：\n{out_dir}"
                )
            else:
                text = (
                    f"已按预测结果导出 {saved} 张裁剪图（已全部归入对应动作文件夹）"
                    f"并生成 labels.json：\n{out_dir}"
                )
        elif mode == "confident":
            pending = max(saved - filed, 0)
            if pending:
                text = (
                    f"已按可信度大于 {threshold_text} 导出 {saved} 张裁剪图（{filed} 张已归入"
                    f"对应动作文件夹，{pending} 张留在根目录待编辑）并生成 labels.json：\n"
                    f"{out_dir}"
                )
            else:
                text = (
                    f"已按可信度大于 {threshold_text} 导出 {saved} 张裁剪图"
                    f"（已全部归入对应动作文件夹）并生成 labels.json：\n{out_dir}"
                )
        else:
            text = f"已导出 {saved} 张裁剪图并生成 labels.json：\n{out_dir}"
        skipped = []
        if result.get("skipped_no_image"):
            skipped.append(f"读取不到帧图片 {result['skipped_no_image']} 个")
        if result.get("skipped_bad_box"):
            skipped.append(f"bbox 无效 {result['skipped_bad_box']} 个")
        if result.get("skipped_write"):
            skipped.append(f"写入失败 {result['skipped_write']} 个")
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
        task = self._task_by_path.get(self._detail_task_path) or {}
        export_dir = players_export_dir(
            self._out_root(), work.name, task_store.task_sport(task)
        )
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
        if sum(dataset_counts(export_dir).values()) <= 0:
            QMessageBox.information(
                self, "数据集是空的", f"数据集文件夹里还没有图片：\n{export_dir}"
            )
            return
        dialog = DatasetSummaryDialog(export_dir, self)
        dialog.exec()
        dialog.deleteLater()
