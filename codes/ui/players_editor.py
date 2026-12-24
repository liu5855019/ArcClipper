# codes/ui/players_editor.py
# 导出的 players 裁剪图编辑界面：逐张查看动作与可信度，可改动作归入对应文件夹或删除。
# 只显示还留在数据集根目录的图片；已放进动作文件夹的图片下次不再显示。
# labels.json 只用于辅助显示分类和置信度；没有时直接读取根目录图片。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from codes.pipeline.export_dataset import (
    ACTION_ZH,
    ACTIONS,
    IMAGE_SUFFIXES,
    delete_label,
    load_labels,
    move_label,
    save_labels,
)
from codes.ui.common import _make_selectable
from codes.ui.widgets import _ImageView


def _record_from_filename(name: str) -> dict:
    """labels.json 缺失时，根据导出文件名补一条待分类记录。"""
    record: dict = {"file": name, "action": None, "action_conf": None}
    parts = Path(name).stem.rsplit("_", 2)
    if (
        len(parts) == 3
        and parts[1].isdigit()
        and parts[2].startswith("p")
        and parts[2][1:].isdigit()
    ):
        record["frame_index"] = int(parts[1])
        record["pn"] = parts[2]
    return record


class DatasetActionBrowserDialog(QDialog):
    """浏览某个分类文件夹下的裁剪图，可改分类或删除，布局与编辑数据集一致。"""

    def __init__(self, export_dir: str | Path, action: str, parent=None) -> None:
        super().__init__(parent)
        self._export_dir = Path(export_dir)
        self._action = action
        self._folder = self._export_dir / action
        self._labels = load_labels(self._export_dir)
        by_file = {
            str(record.get("file") or "").replace("\\", "/"): record
            for record in self._labels
        }
        try:
            files = sorted(
                path for path in self._folder.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        except OSError:
            files = []
        self._pending: list[dict] = []
        for path in files:
            relative = f"{action}/{path.name}"
            record = by_file.get(relative)
            if record is None:
                record = _record_from_filename(path.name)
                record["file"] = relative
                record["action"] = action
                self._labels.append(record)
            self._pending.append(record)
        self._index = 0
        self._dirty = False
        self._action_buttons: dict[str, QPushButton] = {}

        zh = ACTION_ZH.get(action, action)
        self.setWindowTitle(
            f"浏览数据集 - {self._export_dir.parent.name} / {action}"
        )
        self.resize(900, 900)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        top_row = QHBoxLayout()
        self.summary_label = _make_selectable(
            QLabel(f"{zh}（{action}）· 共 {len(self._pending)} 张")
        )
        self.summary_label.setStyleSheet("color:#57606a;")
        top_row.addWidget(self.summary_label, 1)
        self.open_dir_btn = QPushButton("打开目录")
        self.open_dir_btn.setToolTip("打开当前分类图片所在目录")
        self.open_dir_btn.clicked.connect(self._open_dir)
        top_row.addWidget(self.open_dir_btn)
        layout.addLayout(top_row)

        content_row = QHBoxLayout()
        content_row.setSpacing(12)
        left_col = QVBoxLayout()
        left_col.setSpacing(6)

        self.view = _ImageView()
        left_col.addWidget(self.view, 1)

        self.file_label = _make_selectable(QLabel(""))
        self.file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_label.setStyleSheet("color:#6e7781; font-size:11px;")
        left_col.addWidget(self.file_label)

        nav_row = QHBoxLayout()
        self.prev_btn = QPushButton("← 上一张")
        self.prev_btn.setToolTip("快捷键：←")
        self.prev_btn.clicked.connect(lambda: self._go(-1))
        nav_row.addWidget(self.prev_btn)
        self.counter_label = _make_selectable(QLabel(""))
        self.counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.counter_label.setStyleSheet("font-weight:bold;")
        nav_row.addWidget(self.counter_label, 1)
        self.next_btn = QPushButton("下一张 →")
        self.next_btn.setToolTip("快捷键：→")
        self.next_btn.clicked.connect(lambda: self._go(1))
        nav_row.addWidget(self.next_btn)
        left_col.addLayout(nav_row)

        action_col = QVBoxLayout()
        action_col.setSpacing(10)
        action_col.addStretch(1)
        self.class_label = _make_selectable(QLabel(""))
        self.class_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.class_label.setStyleSheet("font-weight:bold; font-size:15px;")
        action_col.addWidget(self.class_label)
        self.conf_label = _make_selectable(QLabel(""))
        self.conf_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.conf_label.setStyleSheet("font-size:13px;")
        action_col.addWidget(self.conf_label)
        action_col.addSpacing(8)
        for index, option in enumerate(ACTIONS, start=1):
            button = QPushButton(f"{index} {ACTION_ZH.get(option, option)}")
            button.setToolTip(f"{option}（快捷键 {index}）")
            button.setMinimumSize(150, 50)
            button.clicked.connect(
                lambda _=False, a=option: self._apply_action(a)
            )
            self._action_buttons[option] = button
            action_col.addWidget(button)
        self.delete_btn = QPushButton("删除 (Del)")
        self.delete_btn.setMinimumSize(150, 50)
        self.delete_btn.setStyleSheet("color:#cf222e;")
        self.delete_btn.clicked.connect(self._delete_current)
        action_col.addWidget(self.delete_btn)
        action_col.addStretch(1)

        content_row.addLayout(left_col, 1)
        content_row.addLayout(action_col, 0)
        layout.addLayout(content_row, 1)

        self._shortcuts: list[QShortcut] = []
        self._bind("Left", lambda: self._go(-1))
        self._bind("Right", lambda: self._go(1))
        for index, option in enumerate(ACTIONS, start=1):
            self._bind(str(index), lambda a=option: self._apply_action(a))
        self._bind("Delete", self._delete_current)

        self._render()

    def _bind(self, sequence: str, callback) -> None:
        shortcut = QShortcut(QKeySequence(sequence), self)
        shortcut.activated.connect(callback)
        self._shortcuts.append(shortcut)

    def _open_dir(self) -> None:
        if self._folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._folder)))

    def done(self, result: int) -> None:
        self._save_if_dirty()
        super().done(result)

    def _save_if_dirty(self) -> None:
        if not self._dirty:
            return
        try:
            save_labels(self._export_dir, self._labels)
            self._dirty = False
        except OSError as exc:
            QMessageBox.warning(self, "保存失败", str(exc))

    def _go(self, delta: int) -> None:
        if not self._pending:
            return
        index = max(0, min(self._index + delta, len(self._pending) - 1))
        if index != self._index:
            self._index = index
            self._render()

    def _render(self) -> None:
        zh = ACTION_ZH.get(self._action, self._action)
        self.class_label.setText(f"当前分类：{zh}（{self._action}）")
        if not self._pending:
            self.counter_label.setText("0 / 0")
            self.conf_label.setText("可信度：—")
            self.file_label.setText("该分类下没有图片")
            self.view.clear()
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
            for button in self._action_buttons.values():
                button.setEnabled(False)
                button.setStyleSheet("")
            return

        record = self._pending[self._index]
        path = self._export_dir / str(record.get("file") or "")
        self.view.set_image(path)
        self.counter_label.setText(f"{self._index + 1} / {len(self._pending)}")
        self.file_label.setText(str(record.get("file") or ""))
        conf = record.get("action_conf")
        if isinstance(conf, (int, float)):
            self.conf_label.setText(f"可信度：{conf:.4f}")
        else:
            self.conf_label.setText("可信度：—")
        self.prev_btn.setEnabled(self._index > 0)
        self.next_btn.setEnabled(self._index < len(self._pending) - 1)
        self.delete_btn.setEnabled(True)
        for key, button in self._action_buttons.items():
            button.setEnabled(True)
            if key == self._action:
                button.setStyleSheet(
                    "QPushButton{background:#ddf4ff; color:#0969da; font-weight:bold;}"
                )
            else:
                button.setStyleSheet("")

    def _after_removed(self) -> None:
        if not self._pending:
            self.accept()
            return
        if self._index >= len(self._pending):
            self._index = len(self._pending) - 1
        self._render()

    def _apply_action(self, action: str) -> None:
        if not self._pending or action == self._action:
            return
        record = self._pending[self._index]
        try:
            move_label(self._export_dir, record, action, clear_conf=True)
        except OSError as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self._pending.pop(self._index)
        self._dirty = True
        self._after_removed()

    def _delete_current(self) -> None:
        if not self._pending:
            return
        record = self._pending[self._index]
        try:
            delete_label(self._export_dir, record)
        except OSError as exc:
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        self._pending.pop(self._index)
        self._labels = [item for item in self._labels if item is not record]
        self._dirty = True
        self._after_removed()


class PlayersEditorDialog(QDialog):
    """编辑数据集根目录下待确认的裁剪图，关闭时统一写回 labels.json。"""

    def __init__(self, export_dir: str | Path, parent=None) -> None:
        super().__init__(parent)
        self._export_dir = Path(export_dir)
        # 打开编辑界面时先把五个动作文件夹建好，归类时直接往里放。
        try:
            for action in ACTIONS:
                (self._export_dir / action).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "创建文件夹失败", str(exc))
        self.setWindowTitle(f"编辑数据集 - {self._export_dir.parent.name}")
        self.resize(900, 900)

        labels = load_labels(self._export_dir)
        self._labels = [
            record for record in labels
            if (self._export_dir / str(record.get("file") or "")).is_file()
        ]
        self._dirty = len(self._labels) != len(labels)
        # labels.json 只是辅助信息：缺失或漏记时，直接扫描根目录下尚未归类的图片。
        known = {str(record.get("file") or "") for record in self._labels}
        try:
            root_images = sorted(
                path for path in self._export_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        except OSError:
            root_images = []
        for path in root_images:
            if path.name not in known:
                self._labels.append(_record_from_filename(path.name))
        # 只有还在根目录的图片需要人工确认；已移入动作文件夹的下次不再显示。
        self._pending = [
            record for record in self._labels
            if Path(str(record.get("file") or "")).parent == Path(".")
        ]
        self._index = 0
        self._action_buttons: dict[str, QPushButton] = {}

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.addStretch(1)
        self.open_dir_btn = QPushButton("打开目录")
        self.open_dir_btn.setToolTip("打开数据集所在目录")
        self.open_dir_btn.clicked.connect(self._open_dir)
        top_row.addWidget(self.open_dir_btn)
        layout.addLayout(top_row)

        content_row = QHBoxLayout()
        content_row.setSpacing(12)
        left_col = QVBoxLayout()
        left_col.setSpacing(6)

        self.view = _ImageView()
        left_col.addWidget(self.view, 1)

        self.file_label = _make_selectable(QLabel(""))
        self.file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_label.setStyleSheet("color:#6e7781; font-size:11px;")
        left_col.addWidget(self.file_label)

        nav_row = QHBoxLayout()
        self.prev_btn = QPushButton("← 上一张")
        self.prev_btn.setToolTip("快捷键：←")
        self.prev_btn.clicked.connect(lambda: self._go(-1))
        nav_row.addWidget(self.prev_btn)
        self.counter_label = _make_selectable(QLabel(""))
        self.counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.counter_label.setStyleSheet("font-weight:bold;")
        nav_row.addWidget(self.counter_label, 1)
        self.next_btn = QPushButton("下一张 →")
        self.next_btn.setToolTip("快捷键：→")
        self.next_btn.clicked.connect(lambda: self._go(1))
        nav_row.addWidget(self.next_btn)
        left_col.addLayout(nav_row)

        # 照片是竖图，按钮竖着排在右侧，分类和可信度显示在按钮上方。
        action_col = QVBoxLayout()
        action_col.setSpacing(10)
        action_col.addStretch(1)
        self.class_label = _make_selectable(QLabel(""))
        self.class_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.class_label.setStyleSheet("font-weight:bold; font-size:15px;")
        action_col.addWidget(self.class_label)
        self.conf_label = _make_selectable(QLabel(""))
        self.conf_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.conf_label.setStyleSheet("font-size:13px;")
        action_col.addWidget(self.conf_label)
        action_col.addSpacing(8)
        for index, action in enumerate(ACTIONS, start=1):
            button = QPushButton(f"{index} {ACTION_ZH.get(action, action)}")
            button.setToolTip(f"{action}（快捷键 {index}）")
            button.setMinimumSize(150, 50)
            button.clicked.connect(lambda _=False, a=action: self._apply_action(a))
            self._action_buttons[action] = button
            action_col.addWidget(button)
        self.delete_btn = QPushButton("删除 (Del)")
        self.delete_btn.setMinimumSize(150, 50)
        self.delete_btn.setStyleSheet("color:#cf222e;")
        self.delete_btn.clicked.connect(self._delete_current)
        action_col.addWidget(self.delete_btn)
        action_col.addStretch(1)

        content_row.addLayout(left_col, 1)
        content_row.addLayout(action_col, 0)
        layout.addLayout(content_row, 1)

        self._shortcuts: list[QShortcut] = []
        self._bind("Left", lambda: self._go(-1))
        self._bind("Right", lambda: self._go(1))
        for index, action in enumerate(ACTIONS, start=1):
            self._bind(str(index), lambda a=action: self._apply_action(a))
        self._bind("Delete", self._delete_current)

        self._render()

    def _bind(self, sequence: str, callback) -> None:
        shortcut = QShortcut(QKeySequence(sequence), self)
        shortcut.activated.connect(callback)
        self._shortcuts.append(shortcut)

    def _open_dir(self) -> None:
        if self._export_dir.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._export_dir)))

    def is_empty(self) -> bool:
        return not self._pending

    def done(self, result: int) -> None:
        self._save_if_dirty()
        super().done(result)

    def _save_if_dirty(self) -> None:
        if not self._dirty:
            return
        try:
            save_labels(self._export_dir, self._labels)
            self._dirty = False
        except OSError as exc:
            QMessageBox.warning(self, "保存失败", str(exc))

    def _go(self, delta: int) -> None:
        if not self._pending:
            return
        index = max(0, min(self._index + delta, len(self._pending) - 1))
        if index != self._index:
            self._index = index
            self._render()

    def _render(self) -> None:
        if not self._pending:
            self.counter_label.setText("0 / 0")
            self.class_label.setText("当前分类：无")
            self.conf_label.setText("可信度：—")
            self.file_label.setText("没有待编辑的图片")
            self.view.clear()
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
            for button in self._action_buttons.values():
                button.setEnabled(False)
                button.setStyleSheet("")
            return

        record = self._pending[self._index]
        path = self._export_dir / str(record.get("file") or "")
        self.view.set_image(path)
        self.counter_label.setText(f"{self._index + 1} / {len(self._pending)}")
        action = record.get("action")
        if action:
            zh = ACTION_ZH.get(str(action), str(action))
            self.class_label.setText(f"当前分类：{zh}（{action}）")
        else:
            self.class_label.setText("当前分类：未分类")
        conf = record.get("action_conf")
        if isinstance(conf, (int, float)):
            self.conf_label.setText(f"可信度：{conf:.4f}")
        else:
            self.conf_label.setText("可信度：—")
        self.file_label.setText(str(record.get("file") or ""))
        self.prev_btn.setEnabled(self._index > 0)
        self.next_btn.setEnabled(self._index < len(self._pending) - 1)
        self.delete_btn.setEnabled(True)
        for key, button in self._action_buttons.items():
            button.setEnabled(True)
            if key == action:
                button.setStyleSheet(
                    "QPushButton{background:#ddf4ff; color:#0969da; font-weight:bold;}"
                )
            else:
                button.setStyleSheet("")

    def _after_removed(self) -> None:
        if not self._pending:
            self.accept()
            return
        if self._index >= len(self._pending):
            self._index = len(self._pending) - 1
        self._render()

    def _apply_action(self, action: str) -> None:
        if not self._pending:
            return
        record = self._pending.pop(self._index)
        same = record.get("action") == action
        try:
            move_label(self._export_dir, record, action, clear_conf=not same)
        except OSError as exc:
            self._pending.insert(self._index, record)
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self._dirty = True
        self._after_removed()

    def _delete_current(self) -> None:
        if not self._pending:
            return
        record = self._pending[self._index]
        try:
            delete_label(self._export_dir, record)
        except OSError as exc:
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        self._pending.pop(self._index)
        self._labels = [item for item in self._labels if item is not record]
        self._dirty = True
        self._after_removed()
