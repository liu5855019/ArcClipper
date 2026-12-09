# codes/ui/settings_page.py
# 设置页：环境检查 + 参数模板。

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.pipeline.paths import default_output_root
from codes.pipeline.selfcheck import check_environment
from codes.ui.common import _page_header, _task_key
from codes.ui.params_panel import ParamsPanel

# 输出根目录在 settings.json 里的键名。
# 旧版本的 out_root 是「视频所在目录」，语义完全不同，不再读取。
OUTPUT_ROOT_KEY = "output_root"


class SettingsPageMixin:
    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        layout.addWidget(_page_header(
            "设置",
            "输出位置和视频参数模板都在这里配置；添加视频后可在『任务』第 2 步单独调整参数。",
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

        # 输出位置：全项目统一一个根目录，任务目录是 <根目录>/<视频名>。
        self._out_root_value = str(default_output_root())
        out_row = QHBoxLayout()
        out_title = QLabel("输出位置")
        out_title.setStyleSheet("font-size:14px; font-weight:bold;")
        out_row.addWidget(out_title)
        self.out_root_edit = QLineEdit()
        self.out_root_edit.setToolTip(
            "所有任务都放在这个目录下面（每条视频一个子目录）。"
            "源码运行默认是项目目录/output，打包后是 exe 同级/output。"
        )
        self.out_root_edit.editingFinished.connect(self._on_out_root_edited)
        out_row.addWidget(self.out_root_edit, 1)
        self.out_root_btn = QPushButton("选择…")
        self.out_root_btn.setAutoDefault(False)
        self.out_root_btn.clicked.connect(self._choose_out_root)
        out_row.addWidget(self.out_root_btn)
        layout.addLayout(out_row)

        self.out_root_hint = QLabel("")
        self.out_root_hint.setStyleSheet("color:#8c959f; font-size:11px;")
        self.out_root_hint.setWordWrap(True)
        layout.addWidget(self.out_root_hint)
        self.out_root_edit.setText(self._out_root_value)

        # 参数模板：默认只读，点「编辑」后才能改，改完点「保存」落盘。
        self._params_editing = False
        # 最近一次「保存」落盘的内容；编辑中关窗口也不会把未保存的改动写进去。
        self._params_committed = ""
        params_head = QHBoxLayout()
        params_title = QLabel("视频参数模板")
        params_title.setStyleSheet("font-size:14px; font-weight:bold;")
        params_head.addWidget(params_title)
        self.params_state = QLabel("只读")
        self.params_state.setStyleSheet("color:#8c959f; font-size:11px;")
        params_head.addWidget(self.params_state)
        params_head.addStretch(1)
        self.params_edit_btn = QPushButton("编辑")
        self.params_edit_btn.clicked.connect(self._on_params_edit_clicked)
        params_head.addWidget(self.params_edit_btn)
        layout.addLayout(params_head)

        self.params = ParamsPanel()
        self.params.changed.connect(self._env_timer.start)
        self.params.set_editable(False)
        layout.addWidget(self.params, 1)

        self.out_root_edit.setEnabled(False)
        self.out_root_btn.setEnabled(False)
        self._update_out_root_hint()
        return page

    def _on_params_edit_clicked(self) -> None:
        if self._params_editing:
            self._save_params_template()
        else:
            self._set_params_editing(True)

    def _set_params_editing(self, editing: bool) -> None:
        self._params_editing = bool(editing)
        self.params.set_editable(self._params_editing)
        # 输出位置和参数模板一样：只有进入编辑态才能改，点「保存」才生效。
        self.out_root_edit.setEnabled(self._params_editing)
        self.out_root_btn.setEnabled(self._params_editing)
        if self._params_editing:
            self.out_root_edit.setText(self._out_root_value)
        self.params_edit_btn.setText("保存" if self._params_editing else "编辑")
        self.params_state.setText(
            "编辑中：改完点「保存」，点别处不会自动保存" if self._params_editing else "只读"
        )
        self._update_out_root_hint()

    def _save_params_template(self) -> None:
        root_text = self.out_root_edit.text().strip() or str(default_output_root())
        root = Path(root_text).expanduser()
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(
                self, "输出位置不可用",
                f"无法创建或写入这个目录：\n{root}\n\n{exc}",
            )
            return

        payload = json.dumps(self.params.values(), ensure_ascii=False)
        self.settings.setValue("params", payload)
        self.settings.setValue(OUTPUT_ROOT_KEY, str(root))
        saved = self.settings.sync()
        self._params_committed = payload
        self._out_root_value = str(root)
        self._set_params_editing(False)
        self.params_state.setText("已保存，新建任务时使用")
        QTimer.singleShot(2500, self._reset_params_state_text)

        # 输出根变了：重新扫任务、重查磁盘空间。
        self._scanned_root = ""
        self._refresh_task_table()
        self._refresh_env()
        self._update_out_hint()
        if not saved:
            QMessageBox.warning(
                self, "配置没有写入",
                f"settings.json 写不进去（程序目录可能没有写权限）：\n{self.settings.path}\n\n"
                f"{self.settings.last_error}",
            )

    def _out_root(self) -> str:
        """所有任务的输出根目录（<根目录>/<视频名> 才是单任务目录）。"""
        if not getattr(self, "_out_root_value", ""):
            self._out_root_value = str(default_output_root())
        return self._out_root_value

    def _choose_out_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择输出目录", self._out_root())
        if folder:
            self.out_root_edit.setText(folder)
            self._update_out_root_hint()

    def _on_out_root_edited(self) -> None:
        if self._params_editing:
            self._update_out_root_hint()

    def _update_out_root_hint(self) -> None:
        try:
            root = Path(self.out_root_edit.text().strip() or self._out_root())
            mode = "编辑中，点「保存」生效" if self._params_editing else "在设置页点「编辑」可修改"
            self.out_root_hint.setText(f"任务目录：{root}\\<视频名>（{mode}）")
        except RuntimeError:  # 窗口已经关掉了
            pass

    def _params_template(self) -> dict:
        """设置页模板的「已保存」值；编辑中还没点保存的改动不算数。"""
        if self._params_committed:
            try:
                return json.loads(self._params_committed)
            except (ValueError, TypeError):
                pass
        return self.params.values()

    def _reset_params_state_text(self) -> None:
        try:
            if not self._params_editing:
                self.params_state.setText("只读")
        except RuntimeError:  # 窗口已经关掉了
            pass

    # ==================================================================
    # 环境自检
    # ==================================================================
    def _refresh_env(self) -> None:
        # 有视频时以「本视频参数」为准（用户可能只改了这一个视频的模型），
        # 否则用设置页模板。
        if self._video is not None and self._params_seeded_for == str(self._video):
            values = self.task_params.values()
        else:
            values = self.params.values()
        out = self._out_root() or None
        self._env = check_environment(out, values.get("detect_model"), values.get("action_model"))
        self._env_ok = not self._env["problems"]

        def mark(ok: bool, warn: bool = False) -> str:
            if ok:
                return "<span style='color:#1a7f37'>✔</span>"
            return "<span style='color:#9a6700'>!</span>" if warn else "<span style='color:#cf222e'>✖</span>"

        parts = [
            f"{mark(self._env['ffmpeg']['ok'])} ffmpeg",
            f"{mark(self._env['ffprobe']['ok'])} ffprobe",
            f"{mark(self._env['detect_model']['ok'], warn=True)} 检测模型",
            f"{mark(self._env['action_model']['ok'])} 动作模型",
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
        tips.append(f"检测模型: {self._env['detect_model']['path']}")
        tips.append(f"动作模型: {self._env['action_model']['path']}")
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
    def _load_settings(self) -> None:
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        # 旧版本的 out_root 是「视频所在目录」，和现在统一的 output 目录不是一回事，直接弃用。
        self.settings.remove("out_root")
        stored_root = str(self.settings.value(OUTPUT_ROOT_KEY, "", type=str) or "").strip()
        self._out_root_value = stored_root or str(default_output_root())
        self.out_root_edit.setText(self._out_root_value)
        self._update_out_root_hint()
        self._last_dir = self.settings.value("last_dir", "", type=str)

        raw = self.settings.value("params", "", type=str)
        if raw:
            try:
                self.params.apply(json.loads(raw))
            except (ValueError, TypeError):
                self.params.reset()
        else:
            self.params.reset()
        self._params_committed = json.dumps(self.params.values(), ensure_ascii=False)

        raw_tasks = self.settings.value("recent_tasks", "", type=str)
        if raw_tasks:
            try:
                for item in json.loads(raw_tasks):
                    path = Path(str(item))
                    if not path.is_file():
                        continue
                    task = task_store.load_task(path.parent, as_history=True)
                    if task is not None:
                        self._task_by_path[_task_key(path)] = task
            except (ValueError, TypeError):
                pass

        try:
            page = int(self.settings.value("page", 0))
        except (TypeError, ValueError):
            page = 0
        self._go_page(page if 0 <= page < self.stack.count() else 0)

    def _save_settings(self) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue(OUTPUT_ROOT_KEY, self._out_root())
        self.settings.setValue("last_dir", self._last_dir)
        self.settings.setValue(
            "params",
            self._params_committed or json.dumps(self.params.values(), ensure_ascii=False),
        )
        self.settings.setValue("page", self.stack.currentIndex())
        self.settings.setValue(
            "recent_tasks",
            json.dumps(list(self._task_by_path), ensure_ascii=False),
        )

