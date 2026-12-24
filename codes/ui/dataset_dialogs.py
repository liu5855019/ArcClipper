# codes/ui/dataset_dialogs.py
# 数据集分类统计与去重预览对话框；按分类浏览/编辑复用 players_editor 的浏览窗口。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline.export_dataset import (
    ACTION_ZH,
    DEDUPE_THRESHOLD,
    DUPLICATES_DIR,
    RECOMMENDED_RATIOS,
    dataset_counts,
    move_to_duplicates,
)
from codes.ui.common import _make_selectable
from codes.ui.players_editor import DatasetActionBrowserDialog
from codes.ui.widgets import (
    _CopyableListWidget,
    _CopyableTableWidget,
    _FindDuplicatesThread,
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
