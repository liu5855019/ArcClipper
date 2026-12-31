# codes/ui/dialogs/dataset_image_dialog.py
# 数据集图片逐张编辑窗口的公共界面：图片/导航/分类按钮布局、快捷键、labels 写回。
# 待编辑记录的加载在 dataset_records.py，两个具体窗口在 players_editor.py。
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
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
    TODO_DIR,
    actions_for_sport,
    dataset_sport_from_path,
    delete_label,
    has_prediction,
    label_filename,
    move_label,
    save_labels,
)
from codes.pipeline.task import normalize_sport
from codes.ui.core.common import _make_selectable
from codes.ui.widgets.controls import _ImageView

_SELECTED_ACTION_STYLE = (
    "QPushButton{background:#ddf4ff; color:#0969da; font-weight:bold;}"
)
# 所在分类与预测分类不一致时，用橙色提示预测分类。
_MISMATCH_ACTION_STYLE = (
    "QPushButton{background:#ffd8a8; color:#b45309; font-weight:bold;}"
)
# 右侧按钮列固定宽度，避免分类/预测文字长度或高亮加粗导致按钮宽度跳动。
_ACTION_COL_WIDTH = 160
_ACTION_BUTTON_HEIGHT = 50


class DatasetImageEditorDialog(QDialog):
    """逐张查看/编辑数据集图片的公共基类；子类决定记录来源与显示文案。"""

    def __init__(
        self,
        export_dir: str | Path,
        parent=None,
        *,
        sport: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._export_dir = Path(export_dir)
        self._sport = normalize_sport(
            sport if sport else dataset_sport_from_path(self._export_dir)
        )
        self._actions = actions_for_sport(self._sport)
        self._labels: list[dict] = []
        self._pending: list[dict] = []
        self._index = 0
        self._dirty = False
        self._action_buttons: dict[str, QPushButton] = {}
        self._shortcuts: list[QShortcut] = []
        self._load_records()
        self._build_ui()
        self._bind_shortcuts()
        self._render()

    # ---- 子类配置钩子 ----
    def _load_records(self) -> None:
        raise NotImplementedError

    def _window_title(self) -> str:
        raise NotImplementedError

    def _build_summary_label(self) -> QLabel | None:
        return None

    def _source_folder(self) -> Path:
        """当前浏览图片所在文件夹；编辑数据集根目录时就是数据集根目录。"""
        return self._export_dir

    def _open_dir_tooltip(self) -> str:
        return "打开数据集所在目录"

    def _open_dir(self) -> None:
        raise NotImplementedError

    def _class_text(self, record: dict | None) -> str:
        raise NotImplementedError

    def _current_action(self, record: dict) -> str | None:
        """记录当前所在分类；根目录待编辑时没有所在分类按钮。"""
        return None

    def _highlight_action(self, record: dict) -> str | None:
        return record.get("action") if has_prediction(record) else None

    def _highlight_style(self, action: str, record: dict | None) -> str:
        if record is None or not has_prediction(record):
            return _SELECTED_ACTION_STYLE
        predicted = str(record.get("action"))
        current = self._current_action(record)
        if action == predicted and current is not None and current != predicted:
            return _MISMATCH_ACTION_STYLE
        return _SELECTED_ACTION_STYLE

    def _empty_file_text(self) -> str:
        return "没有待编辑的图片"

    def _can_apply(self, action: str) -> bool:
        return True

    # ---- 界面搭建 ----
    def _build_ui(self) -> None:
        self.setWindowTitle(self._window_title())
        self.resize(900, 900)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        top_row = QHBoxLayout()
        summary_label = self._build_summary_label()
        if summary_label is not None:
            self.summary_label = summary_label
            top_row.addWidget(summary_label, 1)
        else:
            top_row.addStretch(1)
        self.open_dir_btn = QPushButton("打开目录")
        self.open_dir_btn.setToolTip(self._open_dir_tooltip())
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
        self.prev_btn.setFixedSize(120, 42)
        self.prev_btn.clicked.connect(lambda: self._go(-1))
        nav_row.addWidget(self.prev_btn)
        self.counter_label = _make_selectable(QLabel(""))
        self.counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.counter_label.setStyleSheet("font-weight:bold;")
        nav_row.addWidget(self.counter_label, 1)
        self.next_btn = QPushButton("下一张 →")
        self.next_btn.setToolTip("快捷键：→")
        self.next_btn.setFixedSize(120, 42)
        self.next_btn.clicked.connect(lambda: self._go(1))
        nav_row.addWidget(self.next_btn)
        left_col.addLayout(nav_row)

        action_col = QVBoxLayout()
        action_col.setSpacing(10)
        action_col.addStretch(1)
        self.class_label = _make_selectable(QLabel(""))
        self.class_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.class_label.setWordWrap(True)
        self.class_label.setFixedWidth(_ACTION_COL_WIDTH)
        self.class_label.setStyleSheet("font-weight:bold; font-size:15px;")
        self._reserve_class_label_height()
        action_col.addWidget(self.class_label)
        self.conf_label = _make_selectable(QLabel(""))
        self.conf_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.conf_label.setWordWrap(True)
        self.conf_label.setFixedWidth(_ACTION_COL_WIDTH)
        self.conf_label.setStyleSheet("font-size:13px;")
        action_col.addWidget(self.conf_label)
        action_col.addSpacing(8)
        for index, action in enumerate(self._actions, start=1):
            button = QPushButton(f"{index} {ACTION_ZH.get(action, action)}")
            button.setToolTip(f"{action}（快捷键 {index}）")
            button.setFixedSize(_ACTION_COL_WIDTH, _ACTION_BUTTON_HEIGHT)
            button.clicked.connect(lambda _=False, a=action: self._apply_action(a))
            self._action_buttons[action] = button
            action_col.addWidget(button)
        self.delete_btn = QPushButton("删除 (Del)")
        self.delete_btn.setFixedSize(_ACTION_COL_WIDTH, _ACTION_BUTTON_HEIGHT)
        self.delete_btn.setStyleSheet("color:#cf222e;")
        self.delete_btn.clicked.connect(self._delete_current)
        action_col.addWidget(self.delete_btn)
        action_col.addStretch(1)

        content_row.addLayout(left_col, 1)
        content_row.addLayout(action_col, 0)
        layout.addLayout(content_row, 1)

    def _reserved_class_texts(self) -> list[str]:
        """估算分类标题区最大高度用的候选文案，避免切换图片时按钮上下跳动。"""
        records: list[dict | None] = [
            {"action": action, "action_conf": 0.0} for action in self._actions
        ]
        records.extend([
            {"action": TODO_DIR, "action_conf": None},
            {"action": None, "action_conf": None},
            None,
        ])
        texts: list[str] = []
        for record in records:
            text = self._class_text(record)
            if text and text not in texts:
                texts.append(text)
        return texts

    def _reserve_class_label_height(self) -> None:
        texts = self._reserved_class_texts()
        if not texts:
            return
        label = self.class_label
        label.ensurePolished()
        height = 0
        for text in texts:
            label.setText(text)
            height = max(
                height,
                label.heightForWidth(_ACTION_COL_WIDTH),
                label.sizeHint().height(),
            )
        label.setText("")
        if height > 0:
            label.setFixedHeight(height)

    def _bind_shortcuts(self) -> None:
        self._bind("Left", lambda: self._go(-1))
        self._bind("Right", lambda: self._go(1))
        for index, action in enumerate(self._actions, start=1):
            self._bind(str(index), lambda a=action: self._apply_action(a))
        self._bind("Delete", self._delete_current)

    def _bind(self, sequence: str, callback) -> None:
        shortcut = QShortcut(QKeySequence(sequence), self)
        shortcut.activated.connect(callback)
        self._shortcuts.append(shortcut)

    # ---- labels 保存 ----
    def done(self, result: int) -> None:
        self.save_if_dirty()
        super().done(result)

    def save_if_dirty(self) -> None:
        if not self._dirty:
            return
        try:
            save_labels(self._export_dir, self._labels)
            self._dirty = False
        except OSError as exc:
            QMessageBox.warning(self, "保存失败", str(exc))

    # ---- 浏览与编辑 ----
    def _go(self, delta: int) -> None:
        if not self._pending:
            return
        index = max(0, min(self._index + delta, len(self._pending) - 1))
        if index != self._index:
            self._index = index
            self._render()

    def _render(self) -> None:
        record = self._pending[self._index] if self._pending else None
        self.class_label.setText(self._class_text(record))
        if record is None:
            self.counter_label.setText("0 / 0")
            self.conf_label.setText("可信度：—")
            self.file_label.setText(self._empty_file_text())
            self.view.clear()
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
            for button in self._action_buttons.values():
                button.setEnabled(False)
                button.setStyleSheet("")
            return

        name = label_filename(record.get("file"))
        folder = self._source_folder()
        path = folder / name
        try:
            display_path = path.relative_to(self._export_dir).as_posix()
        except ValueError:
            display_path = name
        self.view.set_image(path)
        self.counter_label.setText(f"{self._index + 1} / {len(self._pending)}")
        self.file_label.setText(display_path)
        if has_prediction(record):
            conf = float(record.get("action_conf"))
            self.conf_label.setText(f"可信度：{conf:.4f}")
        else:
            self.conf_label.setText("可信度：—")
        self.prev_btn.setEnabled(self._index > 0)
        self.next_btn.setEnabled(self._index < len(self._pending) - 1)
        self.delete_btn.setEnabled(True)
        highlighted = self._highlight_action(record)
        for key, button in self._action_buttons.items():
            button.setEnabled(True)
            button.setStyleSheet(
                self._highlight_style(key, record) if key == highlighted else ""
            )

    def _after_removed(self) -> None:
        if not self._pending:
            self.accept()
            return
        if self._index >= len(self._pending):
            self._index = len(self._pending) - 1
        self._render()

    def _apply_action(self, action: str) -> None:
        if not self._pending or not self._can_apply(action):
            return
        record = self._pending[self._index]
        try:
            move_label(
                self._export_dir,
                record,
                action,
                source_dir=self._source_folder(),
            )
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
            delete_label(
                self._export_dir,
                record,
                source_dir=self._source_folder(),
            )
        except OSError as exc:
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        self._pending.pop(self._index)
        self._labels = [item for item in self._labels if item is not record]
        self._dirty = True
        self._after_removed()
