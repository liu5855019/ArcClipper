# codes/ui/pages/settings_page.py
# 设置页：环境检查 + 路径与模型设置 + 视频 / 羽毛球参数模板。

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline.config import PipelineConfig
from codes.pipeline.paths import (
    default_badminton_action_model,
    default_detect_model,
    default_output_root,
    default_tt_action_model,
    project_root,
)
from codes.pipeline.selfcheck import check_environment
from codes.pipeline.task import SPORT_BADMINTON, normalize_sport
from codes.ui.core.common import _page_header
from codes.ui.widgets.params_panel import ParamsPanel

# 输出根目录在 settings.json 里的键名。
# 旧版本的 out_root 是「视频所在目录」，语义完全不同，不再读取。
OUTPUT_ROOT_KEY = "output_root"
DETECT_MODEL_KEY = "detect_model"
TT_ACTION_MODEL_KEY = "action_model"
BADMINTON_ACTION_MODEL_KEY = "badminton_action_model"
PARAMS_KEY = "params"
BADMINTON_PARAMS_KEY = "badminton_params"

_MODEL_FILE_FILTER = "模型文件 (*.pt *.onnx *.engine);;所有文件 (*.*)"


class SettingsPageMixin:
    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        layout.addWidget(_page_header(
            "设置",
            "输出位置、模型位置和参数模板都在这里配置；"
            "添加视频后可在『任务』第 2 步单独调整参数。",
        ))

        env_row = QHBoxLayout()
        self.env_label = QLabel("正在检测环境…")
        self.env_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.env_label.setWordWrap(True)
        env_row.addWidget(self.env_label, 1)
        self.env_btn = QPushButton("重新检测")
        self.env_btn.clicked.connect(self._refresh_env)
        env_row.addWidget(self.env_btn)
        layout.addLayout(env_row)

        # 路径 / 模型设置：作为下方分页之一，由一个「编辑」按钮统一控制是否可改。
        self._out_root_value = str(default_output_root())
        self._detect_model_value = str(default_detect_model())
        self._tt_action_model_value = str(default_tt_action_model())
        self._badminton_action_model_value = str(default_badminton_action_model())
        self._paths_editing = False

        self.template_tabs = QTabWidget()

        paths_tab = QWidget()
        paths_layout = QVBoxLayout(paths_tab)
        paths_layout.setContentsMargins(8, 8, 8, 8)
        paths_layout.setSpacing(8)

        paths_head = QHBoxLayout()
        paths_hint = QLabel("输出位置和模型路径配置")
        paths_hint.setStyleSheet("color:#8c959f; font-size:11px;")
        paths_head.addWidget(paths_hint)
        paths_head.addStretch(1)
        self.paths_state = QLabel("只读")
        self.paths_state.setStyleSheet("color:#8c959f; font-size:11px;")
        paths_head.addWidget(self.paths_state)
        self.paths_cancel_btn = QPushButton("取消")
        self.paths_cancel_btn.setAutoDefault(False)
        self.paths_cancel_btn.clicked.connect(self._cancel_paths_editing)
        self.paths_cancel_btn.hide()
        paths_head.addWidget(self.paths_cancel_btn)
        self.paths_edit_btn = QPushButton("编辑")
        self.paths_edit_btn.clicked.connect(self._on_paths_edit_clicked)
        paths_head.addWidget(self.paths_edit_btn)
        paths_layout.addLayout(paths_head)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        def add_path_row(row: int, text: str, edit: QLineEdit,
                         button: QPushButton, tip: str) -> None:
            label = QLabel(text)
            label.setToolTip(tip)
            edit.setToolTip(tip)
            button.setText("选择…")
            button.setAutoDefault(False)
            grid.addWidget(label, row, 0)
            grid.addWidget(edit, row, 1)
            grid.addWidget(button, row, 2)

        self.out_root_edit = QLineEdit()
        self.out_root_edit.editingFinished.connect(self._on_out_root_edited)
        self.out_root_edit.textChanged.connect(lambda _text: self._update_out_root_hint())
        self.out_root_btn = QPushButton()
        self.out_root_btn.clicked.connect(self._choose_out_root)
        add_path_row(
            0, "输出位置", self.out_root_edit, self.out_root_btn,
            "所有任务都放在这个目录下面（每条视频一个子目录）。"
            "源码运行默认是项目目录/output，打包后是 exe 同级/output。",
        )

        self.detect_model_edit = QLineEdit()
        self.detect_model_btn = QPushButton()
        self.detect_model_btn.clicked.connect(
            lambda: self._choose_model_file("detect")
        )
        add_path_row(
            1, "人物检测模型", self.detect_model_edit, self.detect_model_btn,
            "用于识别人物的检测模型文件（默认 models/yolo26n.pt）。",
        )

        self.tt_action_model_edit = QLineEdit()
        self.tt_action_model_btn = QPushButton()
        self.tt_action_model_btn.clicked.connect(
            lambda: self._choose_model_file("tt")
        )
        add_path_row(
            2, "乒乓球动作预测模型", self.tt_action_model_edit,
            self.tt_action_model_btn,
            "用于乒乓球动作预测的分类模型文件（默认 models/tt_action.pt）。",
        )

        self.badminton_action_model_edit = QLineEdit()
        self.badminton_action_model_btn = QPushButton()
        self.badminton_action_model_btn.clicked.connect(
            lambda: self._choose_model_file("badminton")
        )
        add_path_row(
            3, "羽毛球动作预测模型", self.badminton_action_model_edit,
            self.badminton_action_model_btn,
            "用于羽毛球动作预测的分类模型文件"
            "（默认 models/badminton_action.pt）。",
        )

        paths_layout.addLayout(grid)

        self.out_root_hint = QLabel("")
        self.out_root_hint.setStyleSheet("color:#8c959f; font-size:11px;")
        self.out_root_hint.setWordWrap(True)
        paths_layout.addWidget(self.out_root_hint)
        paths_layout.addStretch(1)

        self.out_root_edit.setText(self._out_root_value)
        self.detect_model_edit.setText(self._detect_model_value)
        self.tt_action_model_edit.setText(self._tt_action_model_value)
        self.badminton_action_model_edit.setText(self._badminton_action_model_value)
        self._path_edit_widgets = [
            self.out_root_edit,
            self.out_root_btn,
            self.detect_model_edit,
            self.detect_model_btn,
            self.tt_action_model_edit,
            self.tt_action_model_btn,
            self.badminton_action_model_edit,
            self.badminton_action_model_btn,
        ]
        self.template_tabs.addTab(paths_tab, "路径设置")

        # 参数模板：默认只读，点各自页签里的「编辑」后才能改，改完点「保存」落盘。
        self._params_editing = False
        # 最近一次「保存」落盘的内容；编辑中关窗口也不会把未保存的改动写进去。
        self._params_committed: dict = {}
        self._badminton_params_editing = False
        self._badminton_params_committed: dict = {}

        video_tab = QWidget()
        video_layout = QVBoxLayout(video_tab)
        video_layout.setContentsMargins(8, 8, 8, 8)
        video_layout.setSpacing(8)
        video_head = QHBoxLayout()
        video_hint = QLabel("新建乒乓球任务默认使用的参数模板")
        video_hint.setStyleSheet("color:#8c959f; font-size:11px;")
        video_head.addWidget(video_hint)
        video_head.addStretch(1)
        self.params_state = QLabel("只读")
        self.params_state.setStyleSheet("color:#8c959f; font-size:11px;")
        video_head.addWidget(self.params_state)
        self.params_cancel_btn = QPushButton("取消")
        self.params_cancel_btn.setAutoDefault(False)
        self.params_cancel_btn.clicked.connect(self._cancel_params_editing)
        self.params_cancel_btn.hide()
        video_head.addWidget(self.params_cancel_btn)
        self.params_edit_btn = QPushButton("编辑")
        self.params_edit_btn.clicked.connect(self._on_params_edit_clicked)
        video_head.addWidget(self.params_edit_btn)
        video_layout.addLayout(video_head)

        self.params = ParamsPanel()
        self.params.changed.connect(self._env_timer.start)
        self.params.set_editable(False)
        video_layout.addWidget(self.params, 1)
        self.template_tabs.addTab(video_tab, "乒乓球参数模板")

        badminton_tab = QWidget()
        badminton_layout = QVBoxLayout(badminton_tab)
        badminton_layout.setContentsMargins(8, 8, 8, 8)
        badminton_layout.setSpacing(8)
        badminton_head = QHBoxLayout()
        badminton_hint = QLabel("新建羽毛球任务默认使用的参数模板")
        badminton_hint.setStyleSheet("color:#8c959f; font-size:11px;")
        badminton_head.addWidget(badminton_hint)
        badminton_head.addStretch(1)
        self.badminton_params_state = QLabel("只读")
        self.badminton_params_state.setStyleSheet("color:#8c959f; font-size:11px;")
        badminton_head.addWidget(self.badminton_params_state)
        self.badminton_params_cancel_btn = QPushButton("取消")
        self.badminton_params_cancel_btn.setAutoDefault(False)
        self.badminton_params_cancel_btn.clicked.connect(
            self._cancel_badminton_params_editing
        )
        self.badminton_params_cancel_btn.hide()
        badminton_head.addWidget(self.badminton_params_cancel_btn)
        self.badminton_params_edit_btn = QPushButton("编辑")
        self.badminton_params_edit_btn.clicked.connect(
            self._on_badminton_params_edit_clicked
        )
        badminton_head.addWidget(self.badminton_params_edit_btn)
        badminton_layout.addLayout(badminton_head)

        self.badminton_params = ParamsPanel()
        self.badminton_params.set_editable(False)
        badminton_layout.addWidget(self.badminton_params, 1)
        self.template_tabs.addTab(badminton_tab, "羽毛球参数模板")

        layout.addWidget(self.template_tabs, 1)

        self._set_paths_editing(False)
        self._update_out_root_hint()
        self._make_labels_copyable(page)
        return page

    def _make_labels_copyable(self, root: QWidget) -> None:
        """设置页里的文字标签都支持选中复制，右键也能复制。"""
        for label in root.findChildren(QLabel):
            label.setTextInteractionFlags(
                label.textInteractionFlags()
                | Qt.TextInteractionFlag.TextSelectableByMouse
            )
            label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            label.customContextMenuRequested.connect(
                lambda pos, lbl=label: self._show_label_copy_menu(lbl, pos)
            )

    def _show_label_copy_menu(self, label: QLabel, pos) -> None:
        text = label.selectedText()
        if not text:
            raw = label.text()
            if Qt.mightBeRichText(raw):
                doc = QTextDocument()
                doc.setHtml(raw)
                text = doc.toPlainText()
            else:
                text = raw
        if not text:
            return
        menu = QMenu(label)
        action = menu.addAction("复制")
        action.triggered.connect(
            lambda _checked=False, value=text: QApplication.clipboard().setText(value)
        )
        menu.exec(label.mapToGlobal(pos))

    def _apply_global_models(
        self, cfg: PipelineConfig, sport: str | None = None
    ) -> PipelineConfig:
        """把设置页保存的模型路径按运动项目填进本次任务的配置。"""
        cfg.detect_model = self._detect_model()
        if normalize_sport(sport) == SPORT_BADMINTON:
            cfg.action_model = self._badminton_action_model()
        else:
            cfg.action_model = self._tt_action_model()
        return cfg

    # ==================================================================
    # 路径 / 模型设置
    # ==================================================================
    def _normalize_model_path(self, text: str, default: Path) -> Path:
        raw = (text or "").strip()
        if not raw:
            return default
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = project_root() / path
        try:
            return path.resolve()
        except OSError:
            return path

    def _on_paths_edit_clicked(self) -> None:
        if self._paths_editing:
            self._save_paths()
        else:
            self._set_paths_editing(True)

    def _set_paths_editing(self, editing: bool) -> None:
        self._paths_editing = bool(editing)
        if self._paths_editing:
            self.out_root_edit.setText(self._out_root())
            self.detect_model_edit.setText(self._detect_model())
            self.tt_action_model_edit.setText(self._tt_action_model())
            self.badminton_action_model_edit.setText(self._badminton_action_model())
        for widget in self._path_edit_widgets:
            if isinstance(widget, QLineEdit):
                # 只读时保留可选中 / 可复制，不直接禁用输入框。
                widget.setReadOnly(not self._paths_editing)
            else:
                widget.setEnabled(self._paths_editing)
        self.paths_cancel_btn.setVisible(self._paths_editing)
        self.paths_edit_btn.setText("保存" if self._paths_editing else "编辑")
        self.paths_state.setText(
            "编辑中：点「保存」生效，点「取消」放弃修改"
            if self._paths_editing else "只读"
        )
        self._update_out_root_hint()

    def _cancel_paths_editing(self) -> None:
        if not self._paths_editing:
            return
        self.out_root_edit.setText(self._out_root())
        self.detect_model_edit.setText(self._detect_model())
        self.tt_action_model_edit.setText(self._tt_action_model())
        self.badminton_action_model_edit.setText(self._badminton_action_model())
        self._set_paths_editing(False)

    def _save_paths(self) -> None:
        root_text = self.out_root_edit.text().strip() or str(default_output_root())
        root = Path(root_text).expanduser()
        if not root.is_absolute():
            root = project_root() / root
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(
                self, "输出位置不可用",
                f"无法创建或写入这个目录：\n{root}\n\n{exc}",
            )
            return

        detect = self._normalize_model_path(
            self.detect_model_edit.text(), default_detect_model()
        )
        tt_action = self._normalize_model_path(
            self.tt_action_model_edit.text(), default_tt_action_model()
        )
        badminton = self._normalize_model_path(
            self.badminton_action_model_edit.text(),
            default_badminton_action_model(),
        )
        old_root = self._out_root()

        self.settings.setValue(OUTPUT_ROOT_KEY, str(root))
        self.settings.setValue(DETECT_MODEL_KEY, str(detect))
        self.settings.setValue(TT_ACTION_MODEL_KEY, str(tt_action))
        self.settings.setValue(BADMINTON_ACTION_MODEL_KEY, str(badminton))
        saved = self.settings.sync()

        self._out_root_value = str(root)
        self._detect_model_value = str(detect)
        self._tt_action_model_value = str(tt_action)
        self._badminton_action_model_value = str(badminton)
        self.out_root_edit.setText(self._out_root_value)
        self.detect_model_edit.setText(self._detect_model_value)
        self.tt_action_model_edit.setText(self._tt_action_model_value)
        self.badminton_action_model_edit.setText(self._badminton_action_model_value)
        self._set_paths_editing(False)
        self.paths_state.setText("已保存")
        QTimer.singleShot(2500, self._reset_paths_state_text)

        if old_root != self._out_root_value:
            # 输出根变了：重新扫任务、重查磁盘空间，训练页的数据集列表也跟着刷新。
            self._scanned_root = ""
            self._refresh_task_table()
            if hasattr(self, "_refresh_train_datasets"):
                self._refresh_train_datasets()
        self._refresh_env()
        self._update_out_root_hint()
        if not saved:
            self._warn_settings_not_saved()

    def _choose_model_file(self, kind: str) -> None:
        if kind == "detect":
            edit, title, current = (
                self.detect_model_edit, "选择人物检测模型", self._detect_model
            )
        elif kind == "tt":
            edit, title, current = (
                self.tt_action_model_edit, "选择乒乓球动作预测模型",
                self._tt_action_model,
            )
        else:
            edit, title, current = (
                self.badminton_action_model_edit, "选择羽毛球动作预测模型",
                self._badminton_action_model,
            )
        start = current()
        start_dir = str(Path(start).parent) if start else ""
        path, _ = QFileDialog.getOpenFileName(
            self, title, start_dir, _MODEL_FILE_FILTER
        )
        if path:
            edit.setText(path)

    def _reset_paths_state_text(self) -> None:
        try:
            if not self._paths_editing:
                self.paths_state.setText("只读")
        except RuntimeError:  # 窗口已经关掉了
            pass

    def _out_root(self) -> str:
        """所有任务的输出根目录（<根目录>/<视频名> 才是单任务目录）。"""
        if not getattr(self, "_out_root_value", ""):
            self._out_root_value = str(default_output_root())
        return self._out_root_value

    def _detect_model(self) -> str:
        if not getattr(self, "_detect_model_value", ""):
            self._detect_model_value = str(default_detect_model())
        return self._detect_model_value

    def _tt_action_model(self) -> str:
        if not getattr(self, "_tt_action_model_value", ""):
            self._tt_action_model_value = str(default_tt_action_model())
        return self._tt_action_model_value

    def _badminton_action_model(self) -> str:
        if not getattr(self, "_badminton_action_model_value", ""):
            self._badminton_action_model_value = str(default_badminton_action_model())
        return self._badminton_action_model_value

    def _choose_out_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择输出目录", self._out_root())
        if folder:
            self.out_root_edit.setText(folder)
            self._update_out_root_hint()

    def _on_out_root_edited(self) -> None:
        if self._paths_editing:
            self._update_out_root_hint()

    def _update_out_root_hint(self) -> None:
        try:
            root = Path(self.out_root_edit.text().strip() or self._out_root())
            mode = "编辑中，点「保存」生效" if self._paths_editing else "在设置页点「编辑」可修改"
            self.out_root_hint.setText(f"任务目录：{root}\\<视频名>（{mode}）")
        except RuntimeError:  # 窗口已经关掉了
            pass

    # ==================================================================
    # 参数模板
    # ==================================================================
    def _on_params_edit_clicked(self) -> None:
        if self._params_editing:
            self._save_params_template()
        else:
            self._set_params_editing(True)

    def _set_params_editing(self, editing: bool) -> None:
        self._params_editing = bool(editing)
        self.params.set_editable(self._params_editing)
        self.params_cancel_btn.setVisible(self._params_editing)
        self.params_edit_btn.setText("保存" if self._params_editing else "编辑")
        self.params_state.setText(
            "编辑中：点「保存」生效，点「取消」放弃修改"
            if self._params_editing else "只读"
        )

    def _cancel_params_editing(self) -> None:
        if not self._params_editing:
            return
        if self._params_committed:
            self.params.apply(self._params_committed)
        else:
            self.params.reset()
        self._set_params_editing(False)

    def _save_params_template(self) -> None:
        payload = self.params.values()
        self.settings.setValue(PARAMS_KEY, payload)
        saved = self.settings.sync()
        self._params_committed = payload
        self._set_params_editing(False)
        self.params_state.setText("已保存，新建任务时使用")
        QTimer.singleShot(2500, self._reset_params_state_text)
        if not saved:
            self._warn_settings_not_saved()

    def _params_template(self) -> dict:
        """设置页乒乓球参数模板的「已保存」值；编辑中还没点保存的改动不算数。"""
        if self._params_committed:
            return dict(self._params_committed)
        return self.params.values()

    def _reset_params_state_text(self) -> None:
        try:
            if not self._params_editing:
                self.params_state.setText("只读")
        except RuntimeError:  # 窗口已经关掉了
            pass

    def _on_badminton_params_edit_clicked(self) -> None:
        if self._badminton_params_editing:
            self._save_badminton_params_template()
        else:
            self._set_badminton_params_editing(True)

    def _set_badminton_params_editing(self, editing: bool) -> None:
        self._badminton_params_editing = bool(editing)
        self.badminton_params.set_editable(self._badminton_params_editing)
        self.badminton_params_cancel_btn.setVisible(self._badminton_params_editing)
        self.badminton_params_edit_btn.setText(
            "保存" if self._badminton_params_editing else "编辑"
        )
        self.badminton_params_state.setText(
            "编辑中：点「保存」生效，点「取消」放弃修改"
            if self._badminton_params_editing else "只读"
        )

    def _cancel_badminton_params_editing(self) -> None:
        if not self._badminton_params_editing:
            return
        if self._badminton_params_committed:
            self.badminton_params.apply(self._badminton_params_committed)
        else:
            self.badminton_params.reset()
        self._set_badminton_params_editing(False)

    def _save_badminton_params_template(self) -> None:
        payload = self.badminton_params.values()
        self.settings.setValue(BADMINTON_PARAMS_KEY, payload)
        saved = self.settings.sync()
        self._badminton_params_committed = payload
        self._set_badminton_params_editing(False)
        self.badminton_params_state.setText("已保存，新建羽毛球任务时使用")
        QTimer.singleShot(2500, self._reset_badminton_params_state_text)
        if not saved:
            self._warn_settings_not_saved()

    def _badminton_params_template(self) -> dict:
        """羽毛球参数模板的「已保存」值。"""
        if self._badminton_params_committed:
            return dict(self._badminton_params_committed)
        return self.badminton_params.values()

    def _params_template_for_sport(self, sport: str | None = None) -> dict:
        """按运动项目取对应参数模板的「已保存」值。"""
        if normalize_sport(sport) == SPORT_BADMINTON:
            return self._badminton_params_template()
        return self._params_template()

    def _reset_badminton_params_state_text(self) -> None:
        try:
            if not self._badminton_params_editing:
                self.badminton_params_state.setText("只读")
        except RuntimeError:  # 窗口已经关掉了
            pass

    def _warn_settings_not_saved(self) -> None:
        QMessageBox.warning(
            self, "配置没有写入",
            f"settings.json 写不进去（程序目录可能没有写权限）：\n{self.settings.path}\n\n"
            f"{self.settings.last_error}",
        )

    # ==================================================================
    # 环境自检
    # ==================================================================
    def _refresh_env(self) -> None:
        out = self._out_root() or None
        self._env = check_environment(
            out,
            self._detect_model(),
            self._tt_action_model(),
            self._badminton_action_model(),
        )
        self._env_ok = not self._env["problems"]

        def mark(ok: bool, warn: bool = False) -> str:
            if ok:
                return "<span style='color:#1a7f37'>✔</span>"
            return "<span style='color:#9a6700'>!</span>" if warn else "<span style='color:#cf222e'>✖</span>"

        parts = [
            f"{mark(self._env['ffmpeg']['ok'])} ffmpeg",
            f"{mark(self._env['ffprobe']['ok'])} ffprobe",
            f"{mark(self._env['detect_model']['ok'], warn=True)} 人物检测模型",
            f"{mark(self._env['action_model']['ok'])} 乒乓球动作预测模型",
            f"{mark(self._env['badminton_action_model']['ok'], warn=True)} 羽毛球动作预测模型",
        ]
        torch_version = self._env.get("torch", {}).get("version")
        parts.append(f"torch {torch_version or '未安装'}")
        out_info = self._env.get("out_dir")
        if out_info:
            free = out_info.get("free_gb")
            free_text = f"，剩余 {free} GB" if free is not None else ""
            parts.append(f"{mark(out_info['ok'])} 输出目录{free_text}")

        self.env_label.setText("　".join(parts))
        tips = []
        if self._env["ffmpeg"]["path"]:
            tips.append(f"ffmpeg: {self._env['ffmpeg']['path']}")
        if self._env["ffprobe"]["path"]:
            tips.append(f"ffprobe: {self._env['ffprobe']['path']}")
        tips.append(f"人物检测模型: {self._env['detect_model']['path']}")
        tips.append(f"乒乓球动作预测模型: {self._env['action_model']['path']}")
        tips.append(
            f"羽毛球动作预测模型: {self._env['badminton_action_model']['path']}"
        )
        tips.extend(self._env["warnings"])
        if self._env["problems"]:
            tips.append("")
            tips.extend(self._env["problems"])
        self.env_label.setToolTip("\n".join(tips))

        self._refresh_start_hint()
        self._update_actions()

    # ==================================================================
    # 配置持久化
    # ==================================================================
    def _normalize_stored_params(self, stored, key: str) -> dict:
        if isinstance(stored, str):
            # 旧格式把参数模板存成了 JSON 字符串；读出来顺手迁移成对象。
            try:
                stored = json.loads(stored)
            except (ValueError, TypeError):
                stored = {}
            self.settings.setValue(key, stored)
        if not isinstance(stored, dict):
            return {}
        cleaned = dict(stored)
        removed = False
        # 旧版本把模型路径混在参数模板里；模型现在由设置页统一管理。
        # save_segments 已删除：分段文件始终保留。
        for legacy in ("detect_model", "action_model", "save_segments"):
            if legacy in cleaned:
                cleaned.pop(legacy, None)
                removed = True
        if removed:
            self.settings.setValue(key, cleaned)
        return cleaned

    def _load_settings(self) -> None:
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        # 旧版本的 out_root 是「视频所在目录」，和现在统一的 output 目录不是一回事，直接弃用。
        self.settings.remove("out_root")
        stored_root = str(self.settings.value(OUTPUT_ROOT_KEY, "", type=str) or "").strip()
        self._out_root_value = stored_root or str(default_output_root())
        self.out_root_edit.setText(self._out_root_value)

        stored_detect = str(
            self.settings.value(DETECT_MODEL_KEY, "", type=str) or ""
        ).strip()
        self._detect_model_value = stored_detect or str(default_detect_model())
        self.detect_model_edit.setText(self._detect_model_value)

        stored_tt_action = str(
            self.settings.value(TT_ACTION_MODEL_KEY, "", type=str) or ""
        ).strip()
        self._tt_action_model_value = stored_tt_action or str(default_tt_action_model())
        self.tt_action_model_edit.setText(self._tt_action_model_value)

        stored_badminton = str(
            self.settings.value(BADMINTON_ACTION_MODEL_KEY, "", type=str) or ""
        ).strip()
        self._badminton_action_model_value = (
            stored_badminton or str(default_badminton_action_model())
        )
        self.badminton_action_model_edit.setText(self._badminton_action_model_value)
        self._update_out_root_hint()
        self._last_dir = self.settings.value("last_dir", "", type=str)

        stored_params = self._normalize_stored_params(
            self.settings.value(PARAMS_KEY, {}), PARAMS_KEY
        )
        if stored_params:
            self.params.apply(stored_params)
        else:
            self.params.reset()
        self._params_committed = self.params.values()
        if stored_params and stored_params != self._params_committed:
            # 旧模板缺省字段补齐成完整值，复制给羽毛球模板时也保持一致。
            self.settings.setValue(PARAMS_KEY, self._params_committed)

        stored_badminton_params = self._normalize_stored_params(
            self.settings.value(BADMINTON_PARAMS_KEY, {}), BADMINTON_PARAMS_KEY
        )
        if stored_badminton_params:
            self.badminton_params.apply(stored_badminton_params)
            self._badminton_params_committed = self.badminton_params.values()
            if stored_badminton_params != self._badminton_params_committed:
                self.settings.setValue(
                    BADMINTON_PARAMS_KEY, self._badminton_params_committed
                )
        else:
            # 升级时把当前的乒乓球参数模板复制一份作为羽毛球参数模板。
            self.badminton_params.apply(self._params_committed)
            self._badminton_params_committed = self.badminton_params.values()
            self.settings.setValue(
                BADMINTON_PARAMS_KEY, self._badminton_params_committed
            )

        # 任务列表由 _refresh_task_table() 扫描 output_root 得到，不再持久化路径。
        self.settings.remove("recent_tasks")

        try:
            page = int(self.settings.value("page", 0))
        except (TypeError, ValueError):
            page = 0
        self._go_page(page if 0 <= page < self.stack.count() else 0)
        # 训练页可能在读取 settings 之前已经按默认输出目录扫过一次，这里按实际目录刷新。
        if hasattr(self, "_refresh_train_datasets"):
            self._refresh_train_datasets()

    def _save_settings(self) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue(OUTPUT_ROOT_KEY, self._out_root())
        self.settings.setValue(DETECT_MODEL_KEY, self._detect_model())
        self.settings.setValue(TT_ACTION_MODEL_KEY, self._tt_action_model())
        self.settings.setValue(
            BADMINTON_ACTION_MODEL_KEY, self._badminton_action_model()
        )
        self.settings.setValue("last_dir", self._last_dir)
        self.settings.setValue(
            PARAMS_KEY,
            self._params_committed or self.params.values(),
        )
        self.settings.setValue(
            BADMINTON_PARAMS_KEY,
            self._badminton_params_committed or self.badminton_params.values(),
        )
        self.settings.setValue("page", self.stack.currentIndex())
