# codes/ui/pages/segment_editor_page.py
# 分段编辑页：逐段播放、删除分段、按剩余分段重新合成成片。

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QEventLoop,
    QObject,
    Qt,
    QUrl,
)
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline import task as task_store
from codes.pipeline.clip import delete_segment, segment_span
from codes.pipeline.stage_specs import merged_video_path
from codes.ui.core.common import _make_selectable, _segment_files, _task_stem
from codes.ui.widgets.controls import _MergeThread

_SEGMENT_VOLUME_DEFAULT = 80


class _SegmentWheelScroller(QObject):
    """分段横条：把鼠标滚轮转换成横向滚动。"""

    def __init__(self, scroll_area: QScrollArea, parent=None) -> None:
        super().__init__(parent)
        self._scroll_area = scroll_area

    def eventFilter(self, watched, event) -> bool:
        if event.type() != QEvent.Type.Wheel:
            return False
        pixel = event.pixelDelta()
        angle = event.angleDelta()
        if not pixel.isNull():
            if pixel.y():
                amount = -pixel.y()
            else:
                amount = pixel.x()
        elif angle.y():
            amount = -round(angle.y() / 120 * 200)
        elif angle.x():
            amount = round(angle.x() / 120 * 200)
        else:
            return False
        if amount == 0:
            return False
        bar = self._scroll_area.horizontalScrollBar()
        bar.setValue(bar.value() + amount)
        event.accept()
        return True


class SegmentEditorPageMixin:
    def _build_segment_editor_page(self) -> QWidget:
        """分段编辑页：上面播放当前分段，下面横排列出所有分段。"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        header = QHBoxLayout()
        self.segment_back_btn = QPushButton("← 返回任务详情")
        self.segment_back_btn.clicked.connect(self._close_segment_editor)
        header.addWidget(self.segment_back_btn)
        self.segment_title = _make_selectable(QLabel("分段编辑"))
        self.segment_title.setStyleSheet("font-size:18px; font-weight:bold;")
        header.addWidget(self.segment_title, 1)
        self.segment_merge_btn = QPushButton("重新合成")
        self.segment_merge_btn.setToolTip("按当前剩余的分段重新合成成片。")
        self.segment_merge_btn.clicked.connect(self._remerge_segments)
        header.addWidget(self.segment_merge_btn)
        self.segment_delete_btn = QPushButton("删除该分段")
        self.segment_delete_btn.setToolTip(
            "删除当前选中的分段（Delete 键）；成片需要点「重新合成」才会更新。"
        )
        self.segment_delete_btn.clicked.connect(self._delete_selected_segment)
        self.segment_delete_btn.setEnabled(False)
        header.addWidget(self.segment_delete_btn)
        layout.addLayout(header)

        self.segment_player = QMediaPlayer(self)
        self.segment_audio = QAudioOutput(self)
        self.segment_audio.setVolume(_SEGMENT_VOLUME_DEFAULT / 100.0)
        self.segment_player.setAudioOutput(self.segment_audio)
        self.segment_video = QVideoWidget()
        self.segment_video.setMinimumHeight(260)
        self.segment_player.setVideoOutput(self.segment_video)
        layout.addWidget(self.segment_video, 1)

        controls = QHBoxLayout()
        self.segment_play_btn = QPushButton("播放")
        self.segment_play_btn.setToolTip("播放/暂停（空格键）")
        self.segment_play_btn.clicked.connect(self._toggle_segment_play)
        controls.addWidget(self.segment_play_btn)
        self.segment_continuous_checkbox = QCheckBox("连续播放")
        self.segment_continuous_checkbox.setToolTip("当前分段播放结束后自动播放下一段")
        controls.addWidget(self.segment_continuous_checkbox)
        self.segment_slider = QSlider(Qt.Orientation.Horizontal)
        self.segment_slider.setRange(0, 0)
        self._segment_slider_syncing = False
        self.segment_slider.valueChanged.connect(self._on_segment_slider_value_changed)
        controls.addWidget(self.segment_slider, 1)
        self.segment_time_label = _make_selectable(QLabel("0:00.0 / 0:00.0"))
        self.segment_time_label.setStyleSheet("color:#6e7781;")
        controls.addWidget(self.segment_time_label)
        self.segment_volume_label = QLabel()
        controls.addWidget(self.segment_volume_label)
        self.segment_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.segment_volume_slider.setRange(0, 100)
        self.segment_volume_slider.setValue(_SEGMENT_VOLUME_DEFAULT)
        self.segment_volume_slider.setFixedWidth(96)
        self.segment_volume_slider.setToolTip("调节分段播放音量")
        self.segment_volume_slider.valueChanged.connect(self._on_segment_volume_changed)
        controls.addWidget(self.segment_volume_slider)
        self._on_segment_volume_changed(self.segment_volume_slider.value())
        layout.addLayout(controls)

        self.segment_listing = QGroupBox("所有分段 (0段)")
        listing = self.segment_listing
        listing_layout = QVBoxLayout(listing)
        self.segment_hint = _make_selectable(
            QLabel("点击下面的分段即可在上方播放；选中后按 Delete 键可删除。")
        )
        self.segment_hint.setStyleSheet("color:#8c959f; font-size:11px;")
        listing_layout.addWidget(self.segment_hint)
        self.segment_scroll = QScrollArea()
        self.segment_scroll.setWidgetResizable(True)
        self.segment_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.segment_scroll.setFixedHeight(108)
        self.segment_strip = QWidget()
        self.segment_strip_layout = QHBoxLayout(self.segment_strip)
        self.segment_strip_layout.setContentsMargins(2, 2, 2, 2)
        self.segment_strip_layout.setSpacing(8)
        self.segment_strip_layout.addStretch(1)
        self.segment_scroll.setWidget(self.segment_strip)
        self.segment_wheel_scroller = _SegmentWheelScroller(self.segment_scroll, self)
        self.segment_scroll.installEventFilter(self.segment_wheel_scroller)
        self.segment_scroll.viewport().installEventFilter(self.segment_wheel_scroller)
        self.segment_strip.installEventFilter(self.segment_wheel_scroller)
        listing_layout.addWidget(self.segment_scroll)
        layout.addWidget(listing)

        self._segment_paths: list[Path] = []
        self._segment_buttons: list[QPushButton] = []
        self._segment_work: Path | None = None
        self._segment_selected: Path | None = None
        self._merge_thread: _MergeThread | None = None

        self.segment_space_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), page)
        self.segment_space_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.segment_space_shortcut.setAutoRepeat(False)
        self.segment_space_shortcut.activated.connect(self._on_segment_space_shortcut)
        self.segment_delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), page)
        self.segment_delete_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.segment_delete_shortcut.setAutoRepeat(False)
        self.segment_delete_shortcut.activated.connect(self._on_segment_delete_shortcut)

        self.segment_player.positionChanged.connect(self._on_segment_position)
        self.segment_player.durationChanged.connect(self._on_segment_duration)
        self.segment_player.playbackStateChanged.connect(self._on_segment_state)
        self.segment_player.mediaStatusChanged.connect(self._on_segment_media_status)
        return page

    def _open_segment_editor(self) -> None:
        if self._detail_task_path is None:
            return
        task = self._task_by_path.get(self._detail_task_path)
        if task is None:
            return
        self._segment_work = Path(self._detail_task_path).parent
        self.segment_title.setText(f"分段编辑 - {_task_stem(task)}")
        self.segment_hint.setText(
            "点击下面的分段即可在上方播放；选中后按 Delete 键删除，删除后点「重新合成」更新成片。"
        )
        self.tasks_stack.setCurrentIndex(2)
        self._load_segment_strip(autoplay_first=True)
        self.segment_play_btn.setFocus(Qt.FocusReason.OtherFocusReason)
        self._update_actions()

    def _load_segment_strip(
        self,
        autoplay_first: bool = False,
        select_path: Path | None = None,
    ) -> None:
        while self.segment_strip_layout.count():
            item = self.segment_strip_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._segment_buttons = []
        self._segment_paths = _segment_files(self._segment_work) if self._segment_work else []
        self.segment_listing.setTitle(f"所有分段 ({len(self._segment_paths)}段)")

        if not self._segment_paths:
            empty = _make_selectable(QLabel("还没有分段文件，先跑完「回合分段」阶段。"))
            empty.setStyleSheet("color:#8c959f;")
            self.segment_strip_layout.addWidget(empty)
            self.segment_strip_layout.addStretch(1)
            self._segment_selected = None
            self._sync_segment_delete_enabled()
            self.segment_merge_btn.setEnabled(False)
            self._stop_segment_player()
            return

        for index, path in enumerate(self._segment_paths):
            span = segment_span(path)
            button = QPushButton(_segment_button_text(index, span))
            button.setCheckable(True)
            button.setMinimumWidth(188)
            button.setFixedHeight(68)
            button.installEventFilter(self.segment_wheel_scroller)
            button.clicked.connect(lambda _=False, p=path: self._select_segment(p))
            self.segment_strip_layout.addWidget(button)
            self._segment_buttons.append(button)
        self.segment_strip_layout.addStretch(1)
        self.segment_merge_btn.setEnabled(True)
        target = select_path if select_path in self._segment_paths else self._segment_paths[0]
        self._select_segment(target, autoplay=autoplay_first)

    def _select_segment(self, path: Path, autoplay: bool = True) -> None:
        path = Path(path)
        self._segment_selected = path
        selected_button = None
        for button, candidate in zip(self._segment_buttons, self._segment_paths):
            checked = candidate == path
            button.setChecked(checked)
            if checked:
                selected_button = button
        if selected_button is not None:
            self.segment_scroll.ensureWidgetVisible(selected_button, 16, 0)
        self._sync_segment_delete_enabled()
        source = self.segment_player.source().toLocalFile()
        if autoplay or not source or Path(source) != path:
            self.segment_player.setSource(QUrl.fromLocalFile(str(path)))
            if autoplay:
                self.segment_player.play()

    def _toggle_segment_play(self) -> None:
        if not self.segment_player.source().toLocalFile():
            if self._segment_paths:
                target = self._segment_selected
                if target is None or target not in self._segment_paths:
                    target = self._segment_paths[0]
                self._select_segment(target)
            return
        if self.segment_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.segment_player.pause()
        else:
            self.segment_player.play()

    def _on_segment_space_shortcut(self) -> None:
        if self.stack.currentIndex() != 1 or self.tasks_stack.currentIndex() != 2:
            return
        self._toggle_segment_play()

    def _on_segment_delete_shortcut(self) -> None:
        if self.stack.currentIndex() != 1 or self.tasks_stack.currentIndex() != 2:
            return
        if not self._can_delete_selected_segment():
            return
        self._delete_selected_segment()

    def _can_delete_selected_segment(self) -> bool:
        return (
            self._segment_selected is not None
            and self._segment_selected.is_file()
            and self._merge_thread is None
            and not self.worker.is_running()
        )

    def _sync_segment_delete_enabled(self) -> None:
        self.segment_delete_btn.setEnabled(self._can_delete_selected_segment())

    def _on_segment_slider_value_changed(self, value: int) -> None:
        if self._segment_slider_syncing:
            return
        self.segment_player.setPosition(int(value))
        self._update_segment_time(position_ms=int(value))

    def _on_segment_position(self, value: int) -> None:
        if not self.segment_slider.isSliderDown():
            self._segment_slider_syncing = True
            try:
                self.segment_slider.setValue(int(value))
            finally:
                self._segment_slider_syncing = False
        self._update_segment_time()

    def _on_segment_duration(self, value: int) -> None:
        duration = max(0, int(value))
        self._segment_slider_syncing = True
        try:
            self.segment_slider.setRange(0, duration)
            if duration > 0:
                self.segment_slider.setSingleStep(max(100, duration // 200))
                self.segment_slider.setPageStep(max(1000, duration // 20))
            else:
                self.segment_slider.setSingleStep(1)
                self.segment_slider.setPageStep(10)
        finally:
            self._segment_slider_syncing = False
        self._update_segment_time()

    def _on_segment_state(self, state) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.segment_play_btn.setText("暂停" if playing else "播放")

    def _on_segment_media_status(self, status) -> None:
        if status != QMediaPlayer.MediaStatus.EndOfMedia:
            return
        if not self.segment_continuous_checkbox.isChecked():
            return
        current = self._segment_selected
        if current is None:
            return
        try:
            index = self._segment_paths.index(current)
        except ValueError:
            return
        if index + 1 >= len(self._segment_paths):
            return
        self._select_segment(self._segment_paths[index + 1], autoplay=True)

    def _update_segment_time(self, position_ms: int | None = None) -> None:
        if position_ms is None:
            position_ms = self.segment_player.position()
        position = position_ms / 1000.0
        duration = self.segment_player.duration() / 1000.0
        self.segment_time_label.setText(f"{_fmt_seconds(position)} / {_fmt_seconds(duration)}")

    def _on_segment_volume_changed(self, value: int) -> None:
        volume = max(0, min(100, int(value)))
        self.segment_audio.setVolume(volume / 100.0)
        self.segment_volume_label.setText(f"音量 {volume}%")

    def _stop_segment_player(self) -> None:
        self.segment_player.stop()
        self.segment_player.setSource(QUrl())
        self.segment_play_btn.setText("播放")
        self._segment_slider_syncing = True
        try:
            self.segment_slider.setRange(0, 0)
            self.segment_slider.setValue(0)
        finally:
            self._segment_slider_syncing = False
        self._update_segment_time()

    def _close_segment_editor(self) -> None:
        self._stop_segment_player()
        self.tasks_stack.setCurrentIndex(1)
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is not None:
            self._render_detail(task)
        self._update_actions()

    def _delete_selected_segment(self) -> None:
        if not self._can_delete_selected_segment():
            return
        path = self._segment_selected
        if path is None:
            return
        index = (
            self._segment_paths.index(path) + 1
            if path in self._segment_paths else 0
        )
        position = max(0, index - 1)
        span = segment_span(path)
        if index:
            label = f"第 {index} 段"
        else:
            label = "当前分段"
        if span is not None:
            detail = (
                f"{label}（{_fmt_seconds(span[0])} → {_fmt_seconds(span[1])}，"
                f"时长 {span[1] - span[0]:.1f}s）"
            )
        else:
            detail = label
        answer = QMessageBox.question(
            self,
            "删除分段",
            (
                f"确定删除 {detail} 吗？\n"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        remaining = [candidate for candidate in self._segment_paths if candidate != path]
        fallback = (
            remaining[min(position, len(remaining) - 1)]
            if remaining else None
        )
        if Path(self.segment_player.source().toLocalFile()) == path:
            self._stop_segment_player()
        if not self._delete_segment_file(path):
            self._sync_segment_delete_enabled()
            if self._segment_work is not None:
                self._append_task_log(
                    self._segment_work,
                    f"删除分段失败: {detail}（{path.name}）",
                )
            QMessageBox.warning(self, "删除失败", f"删不掉这个分段：\n{path}")
            return
        if self._segment_work is not None:
            self._append_task_log(
                self._segment_work,
                f"删除分段: {detail}（{path.name}），剩余 {len(remaining)} 段",
            )
        self._mark_segment_stage_stale()
        self._load_segment_strip(select_path=fallback)
        if self._segment_paths:
            self.segment_hint.setText("已删除分段，点「重新合成」把成片更新为剩余分段。")
        else:
            self.segment_hint.setText("分段已全部删除，可返回任务详情重跑「回合分段」。")

    def _delete_segment_file(self, path: Path) -> bool:
        """删除分段文件；播放器刚释放文件时 Windows 可能短暂占用，稍等重试。"""
        if delete_segment(path) or not path.exists():
            return True
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            time.sleep(0.025)
            if delete_segment(path) or not path.exists():
                return True
        return False

    def _remerge_segments(self) -> None:
        if self._segment_work is None or self._detail_task_path is None or self._merge_thread is not None:
            return
        if not self._segment_paths:
            QMessageBox.information(self, "没有分段", "没有可合成的分段文件。")
            return
        task = self._task_by_path.get(self._detail_task_path) or {}
        merged = merged_video_path(self._segment_work, _task_stem(task))
        thread = _MergeThread(self._segment_work, merged, self)
        self._merge_thread = thread
        self.segment_merge_btn.setEnabled(False)
        self._sync_segment_delete_enabled()
        self.segment_hint.setText("正在按剩余分段合成…")
        self._append_task_log(
            self._segment_work,
            f"重新合成: 开始（共 {len(self._segment_paths)} 段）",
        )
        queued = Qt.ConnectionType.QueuedConnection
        thread.done.connect(lambda out: self._merge_done(out), queued)
        thread.failed.connect(lambda message: self._merge_failed(message), queued)
        thread.finished.connect(lambda: self._merge_finished(thread), queued)
        thread.start()

    def _merge_done(self, out_path: Path) -> None:
        if self._segment_work is not None:
            self._append_task_log(
                self._segment_work,
                f"重新合成完成: {out_path}",
            )
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is None:
            return
        result = dict(task.get("result") or {})
        result["output"] = str(out_path)
        task["result"] = result
        for stage in task.get("stages") or []:
            if stage.get("key") == "merge":
                stage["status"] = "已完成"
                stage["elapsed"] = None
                stage["message"] = "手动重新合成"
        work = Path(self._detail_task_path).parent
        task_store.save_task(work, task)
        self.segment_hint.setText(f"合成完成：{Path(out_path).name}")
        self._render_detail(task)

    def _merge_failed(self, message: str) -> None:
        if self._segment_work is not None:
            self._append_task_log(
                self._segment_work,
                f"重新合成失败: {message}",
            )
        self.segment_hint.setText("合成失败，详见日志。")
        QMessageBox.warning(self, "合成失败", message)

    def _merge_finished(self, thread: _MergeThread) -> None:
        if thread is self._merge_thread:
            self._merge_thread = None
            self.segment_merge_btn.setEnabled(
                bool(self._segment_paths) and not self.worker.is_running()
            )
            self._sync_segment_delete_enabled()
        thread.deleteLater()

    def _mark_segment_stage_stale(self) -> None:
        """删掉分段后成片就过期了：只把「合成成片」标回等待中。

        「回合分段」阶段不重置——它的缓存签名不含分段列表，
        续跑时会直接复用（不会把用户删掉的分段又生成回来）。
        只有分段全删光时，它下次运行会因「产物不存在」自动重跑。
        """
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is None:
            return
        for stage in task.get("stages") or []:
            if stage.get("key") == "merge":
                stage["status"] = "等待中"
                stage["elapsed"] = None
        if not _segment_files(Path(self._detail_task_path).parent):
            for stage in task.get("stages") or []:
                if stage.get("key") == "segments":
                    stage["status"] = "等待中"
                    stage["elapsed"] = None
        task_store.save_task(Path(self._detail_task_path).parent, task)


def _segment_button_text(index: int, span: tuple[float, float] | None) -> str:
    """分段按钮两行文字：第一行序号和时长，第二行起止时间。"""
    if span is None:
        return f"第 {index + 1} 段\n时长未知"
    start, end = span
    return f"第 {index + 1} 段 · 时长 {end - start:.1f}s\n{_fmt_seconds(start)} → {_fmt_seconds(end)}"


def _fmt_seconds(seconds) -> str:
    """秒数转 m:ss.s，用于分段列表和播放进度。"""
    try:
        value = max(float(seconds), 0.0)
    except (TypeError, ValueError):
        return "0:00.0"
    minutes, rest = divmod(value, 60)
    return f"{int(minutes)}:{rest:04.1f}"
