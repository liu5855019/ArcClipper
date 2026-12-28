# codes/ui/pages/window.py
# 主窗口骨架：侧边栏 + 页面栈 + 底部状态栏；具体页面在 codes/ui/pages/start_page.py、codes/ui/pages/tasks_page.py、codes/ui/pages/settings_page.py。
# 其中 tasks_page.py 由任务列表、任务详情、分段编辑三个子页（task_list_page / task_detail_page / segment_editor_page）组合而成。
# 界面只做协调，实际处理在 codes.pipeline.worker 子进程里。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from codes.ui.core.app_settings import AppSettings
from codes.ui.core.common import _make_selectable
from codes.ui.core.worker_client import PipelineProcess
from codes.ui.pages.settings_page import SettingsPageMixin
from codes.ui.pages.start_page import StartPageMixin
from codes.ui.pages.tasks_page import TasksPageMixin
from codes.ui.pages.train_page import TrainPageMixin
from codes.ui.widgets.controls import _ExportThread, _PreviewThread


class MainWindow(StartPageMixin, TasksPageMixin, TrainPageMixin, SettingsPageMixin, QMainWindow):
    def __init__(self, settings: AppSettings | None = None) -> None:
        super().__init__()
        self.settings = settings if settings is not None else AppSettings()
        self.worker = PipelineProcess(self)
        self.worker.event.connect(self._on_event)
        self.worker.finished.connect(self._on_finished)
        self._init_train_state()

        self._env_ok = False
        self._env: dict = {}
        self._stages: list[dict] = []
        self._stage_index: dict[str, int] = {}
        self._progress_mark: tuple[float, int] | None = None
        self._last_result: dict | None = None
        self._error_message: str | None = None
        self._cancel_all = False
        self._closing = False
        self._preview_thread: _PreviewThread | None = None
        self._export_thread: _ExportThread | None = None
        self._last_dir = ""
        self._current_logs: list[str] = []

        self._video: Path | None = None
        self._video_info: dict = {}
        self._params_seeded_for = ""
        self._roi_problems: list[str] = []

        self._task_by_path: dict[str, dict] = {}
        self._current_task_path: str | None = None
        self._current_work: Path | None = None
        self._scanned_root = ""
        self._detail_task_path: str | None = None
        self._edit_task_path: str | None = None
        self._new_task_editing = False

        self._env_timer = QTimer(self)
        self._env_timer.setSingleShot(True)
        self._env_timer.setInterval(400)
        self._env_timer.timeout.connect(self._refresh_env)

        self._build_ui()
        self._load_settings()
        self._refresh_env()
        self._refresh_task_table()
        # 启动后在后台检查一次乒乓球/羽毛球动作模型，不阻塞窗口显示。
        self._model_check_timer = QTimer(self)
        self._model_check_timer.setSingleShot(True)
        self._model_check_timer.timeout.connect(self._auto_check_models)
        self._model_check_timer.start(0)

    # ==================================================================
    # 界面搭建
    # ==================================================================
    def _build_ui(self) -> None:
        self.setWindowTitle("ArcClipper")
        self.resize(1180, 780)
        self.setStyleSheet(
            """
            QWidget#sidebar { background: #f7f8fa; border-right: 1px solid #d8dee4; }
            QLabel#appTitle { font-size: 16px; font-weight: bold; }
            QPushButton#nav {
                text-align: left; padding: 9px 12px; border: none;
                border-radius: 6px; font-size: 14px; color: #24292f;
            }
            QPushButton#nav:hover { background: #eaeef2; }
            QPushButton#nav:checked { background: #ddf4ff; color: #0969da; font-weight: bold; }
            QPushButton#nav:disabled { color: #8c959f; }
            QFrame#footer { border-top: 1px solid #d8dee4; }
            """
        )

        central = QWidget(self)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_sidebar())

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(18, 16, 18, 10)
        right_layout.setSpacing(12)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_start_page())
        self.stack.addWidget(self._build_tasks_page())
        self.stack.addWidget(self._build_train_page())
        self.stack.addWidget(self._build_settings_page())
        right_layout.addWidget(self.stack, 1)
        right_layout.addWidget(self._build_footer())

        root.addWidget(right, 1)
        self.setCentralWidget(central)
        self.setAcceptDrops(True)

    def _build_sidebar(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("sidebar")
        panel.setFixedWidth(190)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 18, 12, 16)
        layout.setSpacing(6)

        title = QLabel("ArcClipper")
        title.setObjectName("appTitle")
        layout.addWidget(title)
        layout.addSpacing(12)

        nav_items = [("▶", "任务"), ("☰", "任务列表"), ("◈", "训练"), ("⚙", "设置")]
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: list[QPushButton] = []
        for index, (icon, text) in enumerate(nav_items):
            button = QPushButton(f"{icon}  {text}")
            button.setObjectName("nav")
            button.setCheckable(True)
            button.setMinimumHeight(40)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, i=index: self._go_page(i))
            self.nav_group.addButton(button, index)
            self.nav_buttons.append(button)
            layout.addWidget(button)

        layout.addStretch(1)

        # 版本号由 main.py 的 setApplicationVersion 提供，这里只读。
        version = QApplication.applicationVersion()
        if version:
            version_label = QLabel(f"v{version}")
            version_label.setStyleSheet("color:#8c959f; font-size:11px;")
            layout.addWidget(version_label)

        tagline = QLabel("本地处理 · 不上传视频")
        tagline.setStyleSheet("color:#8c959f; font-size:11px;")
        layout.addWidget(tagline)

        return panel

    def _build_footer(self) -> QWidget:
        footer = QFrame()
        footer.setObjectName("footer")
        row = QHBoxLayout(footer)
        row.setContentsMargins(0, 8, 0, 0)
        row.setSpacing(12)
        self.task_label = _make_selectable(QLabel("就绪"))
        self.task_label.setStyleSheet("color:#57606a;")
        row.addWidget(self.task_label, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFixedWidth(260)
        row.addWidget(self.progress)
        return footer

    # ==================================================================
    # 页面 / 步骤
    # ==================================================================
    def _go_page(self, index: int) -> None:
        if not 0 <= index < self.stack.count():
            return
        if index != 1 and self.tasks_stack.currentIndex() == 2:
            # 离开分段编辑页时先把播放器停下，别让声音跟着串到别的页面。
            self._stop_segment_player()
        self.stack.setCurrentIndex(index)
        for i, button in enumerate(self.nav_buttons):
            button.setChecked(i == index)
        if index == 0:
            # 已有正在配置的任务时，回到它的配置页，不重新落回空白页。
            if self._config_task_open():
                self._show_task_wizard()
            else:
                self._show_task_landing()
        elif index == 1:
            if self.tasks_stack.currentIndex() == 2:
                self._stop_segment_player()
            self.tasks_stack.setCurrentIndex(0)
            self._detail_task_path = None
            self._refresh_task_table()
            if self._current_task_path:
                self._select_task(self._current_task_path)
        elif index == 2:
            self._refresh_train_datasets()
            self._update_train_actions()

    def closeEvent(self, event) -> None:
        pipeline_running = self.worker.is_running()
        training_running = self.is_training_running()
        if pipeline_running or training_running:
            if pipeline_running:
                title = "正在处理"
                text = "还有视频在处理，确定退出吗？（当前任务会被中断）"
            else:
                title = "正在训练"
                text = "模型训练还在进行，确定退出吗？（训练会被中断）"
            answer = QMessageBox.question(
                self, title, text,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._closing = True
            if pipeline_running:
                self.worker.cancel()
            if self.train_worker.is_running():
                self._mark_train_cancelled()
                self.train_worker.cancel()
                self.train_worker.wait(5000)
        if self._preview_thread is not None and self._preview_thread.isRunning():
            self._preview_thread.wait(5000)
        if self._merge_thread is not None and self._merge_thread.isRunning():
            self._merge_thread.wait(5000)
        if self._export_thread is not None and self._export_thread.isRunning():
            self._export_thread.requestInterruption()
            self._export_thread.wait(5000)
        timer = getattr(self, "_model_check_timer", None)
        if timer is not None:
            timer.stop()
        self._stop_model_tasks()
        self.segment_player.stop()
        self._mark_current_cancelled()
        self._persist_config_draft()
        self._save_settings()
        super().closeEvent(event)

