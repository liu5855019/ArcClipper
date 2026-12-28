# codes/ui/dialogs/players_editor.py
# 数据集裁剪图编辑入口：待确认图片逐张归类（PlayersEditorDialog）与按分类浏览编辑
# （DatasetActionBrowserDialog）。公共界面在 dataset_image_dialog.py，数据准备在
# codes/pipeline/dataset_records.py；labels.json 按文件名保存预测结果，所在分类由
# 文件实际所在文件夹决定。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QLabel, QMessageBox

from codes.pipeline.dataset_records import (
    ensure_action_folders,
    load_action_records_state,
    load_root_records,
)
from codes.pipeline.export_dataset import (
    TODO_DIR,
    action_label,
    has_prediction,
)
from codes.ui.core.common import _make_selectable
from codes.ui.dialogs.dataset_image_dialog import DatasetImageEditorDialog


class DatasetActionBrowserDialog(DatasetImageEditorDialog):
    """浏览某个分类文件夹下的裁剪图，可改分类或删除，布局与编辑数据集一致。"""

    def __init__(self, export_dir: str | Path, action: str, parent=None) -> None:
        self._action = action
        self._folder = Path(export_dir) / action
        super().__init__(export_dir, parent)

    def _load_records(self) -> None:
        self._labels, self._pending, self._dirty = load_action_records_state(
            self._export_dir, self._action
        )

    def _source_folder(self) -> Path:
        return self._folder

    def _window_title(self) -> str:
        return f"浏览数据集 - {self._export_dir.parent.name} / {action_label(self._action)}"

    def _build_summary_label(self) -> QLabel:
        label = _make_selectable(
            QLabel(f"{action_label(self._action)} · 共 {len(self._pending)} 张")
        )
        label.setStyleSheet("color:#57606a;")
        return label

    def _open_dir_tooltip(self) -> str:
        return "打开当前分类图片所在目录"

    def _open_dir(self) -> None:
        if self._folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._folder)))

    def _class_text(self, record: dict | None) -> str:
        current = f"所在分类：{action_label(self._action)}"
        if has_prediction(record):
            predicted = str(record.get("action"))
            return f"{current}\n预测：{action_label(predicted)}"
        return f"{current}\n预测：—"

    def _current_action(self, record: dict) -> str | None:
        return self._action

    def _highlight_action(self, record: dict) -> str | None:
        if has_prediction(record):
            return record.get("action")
        if self._action != TODO_DIR:
            return self._action
        return None

    def _empty_file_text(self) -> str:
        if self._action == TODO_DIR:
            return "todo 文件夹里没有未分类图片"
        return "该分类下没有图片"

    def _can_apply(self, action: str) -> bool:
        return action != self._action


class PlayersEditorDialog(DatasetImageEditorDialog):
    """编辑数据集根目录下待确认的裁剪图，关闭时统一写回 labels.json。"""

    def _load_records(self) -> None:
        try:
            ensure_action_folders(self._export_dir)
        except OSError as exc:
            QMessageBox.warning(self, "创建文件夹失败", str(exc))
        self._labels, self._pending, self._dirty = load_root_records(self._export_dir)

    def is_empty(self) -> bool:
        return not self._pending

    def _window_title(self) -> str:
        return f"编辑数据集 - {self._export_dir.parent.name}"

    def _open_dir_tooltip(self) -> str:
        return "打开数据集所在目录"

    def _open_dir(self) -> None:
        if self._export_dir.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._export_dir)))

    def _class_text(self, record: dict | None) -> str:
        if record is None:
            return "所在分类：无"
        current = "所在分类：未分类"
        if has_prediction(record):
            return f"{current}\n预测：{action_label(str(record.get('action')))}"
        return f"{current}\n预测：—"

    def _empty_file_text(self) -> str:
        return "没有待编辑的图片"
