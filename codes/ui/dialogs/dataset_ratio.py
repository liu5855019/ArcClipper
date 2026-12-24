# codes/ui/dialogs/dataset_ratio.py
# 数据集分类比例表格的着色规则：分类统计窗口与去重预览窗口共用。
from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem

RATIO_GAP = 0.05
_RATIO_STYLES = {
    "high": ("#cf222e", "#ffebe9"),  # 高于推荐 5 个百分点以上：红色
    "low": ("#0969da", "#ddf4ff"),   # 低于推荐 5 个百分点以上：蓝色
    "ok": ("#1a7f37", "#dafbe1"),    # 差值在 5 个百分点以内：绿色
}


def style_ratio_item(
    item: QTableWidgetItem, ratio: float, recommended: float
) -> None:
    diff = ratio - recommended
    if diff > RATIO_GAP:
        state = "high"
    elif diff < -RATIO_GAP:
        state = "low"
    else:
        state = "ok"
    color, background = _RATIO_STYLES[state]
    item.setForeground(QColor(color))
    item.setBackground(QColor(background))
    font = item.font()
    font.setBold(True)
    item.setFont(font)
