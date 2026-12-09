# codes/ui/roi_editor.py
# 选区编辑器：预览视频某一帧，拖动 4~6 个点围出球员活动区域（归一化坐标，整段视频共用）。
from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtCore import QLineF, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from codes.pipeline.config import MAX_ROI_POINTS, MIN_ROI_POINTS
from codes.pipeline.selfcheck import extract_frame

# 默认选区稍微内缩，避免手柄贴边不好拖。
_DEFAULT_POINTS = [(0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98)]

DEFAULT_POINT_COUNT = 4


class RoiCanvas(QWidget):
    """显示一帧画面，并在上面绘制 / 拖动 4~6 个归一化坐标点。"""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(280)
        self.setMouseTracking(True)
        self.setStyleSheet("background:#1b1f24; border-radius:6px;")
        self._pixmap: QPixmap | None = None
        self._points: list[tuple[float, float]] = list(_DEFAULT_POINTS)
        self._drag_index: int | None = None

    # ------------------------------------------------------------------
    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self._points = list(_DEFAULT_POINTS)
        self._drag_index = None
        self.update()

    def points(self) -> list[list[float]]:
        return [[round(x, 6), round(y, 6)] for x, y in self._points]

    def point_count(self) -> int:
        return len(self._points)

    def set_points(self, points: list) -> None:
        if not (MIN_ROI_POINTS <= len(points) <= MAX_ROI_POINTS):
            return
        try:
            self._points = [(float(p[0]), float(p[1])) for p in points]
        except (TypeError, ValueError, IndexError):
            return
        self._drag_index = None
        self.update()

    def set_point_count(self, count: int) -> None:
        """增减顶点：增加时在最长的边上插中点，减少时从最后一个点开始删。"""
        try:
            count = int(count)
        except (TypeError, ValueError):
            return
        count = max(MIN_ROI_POINTS, min(count, MAX_ROI_POINTS))
        changed = False
        while len(self._points) < count:
            self._insert_midpoint()
            changed = True
        while len(self._points) > count:
            self._points.pop()
            changed = True
        if changed:
            self._drag_index = None
            self.update()
            self.changed.emit()

    def _insert_midpoint(self) -> None:
        """在最长边的中点插入一个顶点，尽量保持多边形形状。"""
        points = self._points
        best_index, best_len = 0, -1.0
        for index in range(len(points)):
            first = points[index]
            second = points[(index + 1) % len(points)]
            length = (second[0] - first[0]) ** 2 + (second[1] - first[1]) ** 2
            if length > best_len:
                best_len = length
                best_index = index
        first = points[best_index]
        second = points[(best_index + 1) % len(points)]
        points.insert(
            best_index + 1,
            ((first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0),
        )

    def reset(self) -> None:
        self._points = list(_DEFAULT_POINTS)
        self._drag_index = None
        self.update()
        self.changed.emit()

    # ------------------------------------------------------------------
    def _image_rect(self) -> QRect:
        if self._pixmap is None or self._pixmap.isNull():
            return QRect()
        scaled = self._pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())

    def _to_widget(self, point: tuple[float, float]) -> QPointF:
        rect = self._image_rect()
        return QPointF(
            rect.left() + point[0] * rect.width(),
            rect.top() + point[1] * rect.height(),
        )

    def _to_norm(self, pos: QPointF) -> tuple[float, float] | None:
        rect = self._image_rect()
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            return None
        x = (pos.x() - rect.left()) / rect.width()
        y = (pos.y() - rect.top()) / rect.height()
        return (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))

    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#1b1f24"))

        rect = self._image_rect()
        if rect.isNull():
            painter.setPen(QColor("#8c959f"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "添加视频后在这里预览画面")
            return

        painter.drawPixmap(rect, self._pixmap)

        points = [self._to_widget(p) for p in self._points]
        path = QPainterPath(points[0])
        for point in points[1:]:
            path.lineTo(point)
        path.closeSubpath()

        painter.setPen(QPen(QColor("#0969da"), 2))
        painter.setBrush(QColor(9, 105, 218, 45))
        painter.drawPath(path)

        for index, point in enumerate(points, start=1):
            painter.setPen(QPen(QColor("#0969da"), 2))
            painter.setBrush(QColor("#ffffff"))
            painter.drawEllipse(point, 7, 7)
            painter.setPen(QColor("#0969da"))
            painter.drawText(
                QRect(int(point.x()) - 10, int(point.y()) - 24, 20, 18),
                Qt.AlignmentFlag.AlignCenter,
                str(index),
            )

    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        rect = self._image_rect()
        if rect.isNull():
            return
        pos = event.position()
        nearest: int | None = None
        best = 16.0
        for index, point in enumerate(self._points):
            distance = QLineF(pos, self._to_widget(point)).length()
            if distance < best:
                best = distance
                nearest = index
        self._drag_index = nearest
        if nearest is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_index is None or self._drag_index >= len(self._points):
            return
        norm = self._to_norm(event.position())
        if norm is None:
            return
        self._points[self._drag_index] = norm
        self.update()
        self.changed.emit()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_index is not None:
            self._drag_index = None
            self.unsetCursor()


class RoiEditor(QWidget):
    """预览帧滑条 + 顶点数（4/5/6）+ 可拖动多边形的选区编辑器。"""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._video: Path | None = None
        self._duration = 0.0
        self._fps = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.addWidget(QLabel("预览帧"))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(500)
        self.slider.valueChanged.connect(self._on_slider)
        top.addWidget(self.slider, 1)
        self.time_label = QLabel("--:--.-")
        self.time_label.setMinimumWidth(64)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.time_label)
        layout.addLayout(top)

        self.canvas = RoiCanvas()
        self.canvas.changed.connect(self._on_canvas_changed)
        layout.addWidget(self.canvas, 1)

        bottom = QHBoxLayout()
        hint = QLabel("拖动 4~6 个点圈出球员活动区域；只有区域内的 person 才会参与动作预测。")
        hint.setStyleSheet("color:#6e7781;")
        hint.setWordWrap(True)
        bottom.addWidget(hint, 1)

        bottom.addWidget(QLabel("选区点数"))
        self.count_combo = QComboBox()
        for count in range(MIN_ROI_POINTS, MAX_ROI_POINTS + 1):
            self.count_combo.addItem(f"{count} 点", count)
        self.count_combo.setCurrentIndex(DEFAULT_POINT_COUNT - MIN_ROI_POINTS)
        self.count_combo.setToolTip("四边形不够用时可以改成 5 点或 6 点，多出来的点会在最长的边上插入。")
        self.count_combo.currentIndexChanged.connect(self._on_count_changed)
        bottom.addWidget(self.count_combo)

        self.reset_btn = QPushButton("重置选区")
        self.reset_btn.clicked.connect(self._reset)
        bottom.addWidget(self.reset_btn)
        layout.addLayout(bottom)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color:#8c959f; font-size:11px;")
        layout.addWidget(self.status_label)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._load_frame)

        self._update_time_label()

    # ------------------------------------------------------------------
    def set_video(
        self,
        video: str | Path,
        info: dict | None = None,
        frame_seconds: float | None = None,
    ) -> None:
        self._video = Path(video)
        info = info or {}
        duration = info.get("duration")
        try:
            self._duration = float(duration or 0.0)
        except (TypeError, ValueError):
            self._duration = 0.0
        try:
            self._fps = float(info.get("fps") or 0.0)
        except (TypeError, ValueError):
            self._fps = 0.0
        self.slider.blockSignals(True)
        self.slider.setValue(self._seconds_to_slider(frame_seconds if frame_seconds is not None else self._duration / 2.0))
        self.slider.blockSignals(False)
        self._sync_count_combo()
        self.canvas.reset()
        self.status_label.setText("正在读取预览帧…")
        self._update_time_label()
        self._timer.start(0)

    def clear(self) -> None:
        self._video = None
        self._duration = 0.0
        self._fps = 0.0
        self.canvas.clear()
        self._sync_count_combo()
        self.status_label.setText("")
        self.slider.blockSignals(True)
        self.slider.setValue(500)
        self.slider.blockSignals(False)
        self._update_time_label()

    def points(self) -> list[list[float]]:
        return self.canvas.points()

    def point_count(self) -> int:
        return self.canvas.point_count()

    def set_points(self, points: list) -> None:
        self.canvas.set_points(points)
        self._sync_count_combo()

    def frame_seconds(self) -> float:
        """当前预览帧的时间点（秒），用来记录用户是拿哪一帧选的区。"""
        return self._preview_seconds()

    def frame_state(self) -> dict:
        """{seconds, index}，直接写进 task.json 的 roi_frame。"""
        seconds = max(self._preview_seconds(), 0.0)
        index = round(seconds * self._fps) if self._fps > 0 else 0
        return {"seconds": round(seconds, 3), "index": max(index, 0)}

    def set_frame_seconds(self, seconds: float) -> None:
        """回到之前记录的那一帧（时间点会被夹在视频范围内）。"""
        if self._duration <= 0:
            return
        self.slider.blockSignals(True)
        self.slider.setValue(self._seconds_to_slider(seconds))
        self.slider.blockSignals(False)
        self.status_label.setText("正在读取预览帧…")
        self._update_time_label()
        self._timer.start(0)

    # ------------------------------------------------------------------
    def _seconds_to_slider(self, seconds: float) -> int:
        if self._duration <= 0:
            return 500
        try:
            ratio = float(seconds) / self._duration
        except (TypeError, ValueError):
            return 500
        return max(0, min(round(ratio * 1000), 1000))

    def _sync_count_combo(self) -> None:
        index = max(self.canvas.point_count() - MIN_ROI_POINTS, 0)
        self.count_combo.blockSignals(True)
        self.count_combo.setCurrentIndex(min(index, self.count_combo.count() - 1))
        self.count_combo.blockSignals(False)

    def _on_count_changed(self, index: int) -> None:
        count = self.count_combo.itemData(index)
        if count is not None:
            self.canvas.set_point_count(int(count))

    def _on_canvas_changed(self) -> None:
        self._update_status()
        self.changed.emit()

    def _reset(self) -> None:
        self.canvas.reset()

    def _on_slider(self, value: int) -> None:
        self._update_time_label()
        self.status_label.setText("正在读取预览帧…")
        self._timer.start()

    def _preview_seconds(self) -> float:
        if self._duration <= 0:
            return 0.0
        seconds = self._duration * self.slider.value() / 1000.0
        return min(max(seconds, 0.0), max(self._duration - 0.05, 0.0))

    def _update_time_label(self) -> None:
        if self._duration <= 0:
            self.time_label.setText("--:--.-")
            return
        seconds = self._preview_seconds()
        minutes, secs = divmod(seconds, 60)
        self.time_label.setText(f"{int(minutes):02d}:{secs:04.1f}")

    def _update_status(self) -> None:
        if self._video is None:
            self.status_label.setText("")
            return
        index = self.canvas.point_count()
        self.status_label.setText(
            f"预览帧 {self.time_label.text()} · {index} 个点 · 拖动圆点调整选区"
        )

    def _load_frame(self) -> None:
        if self._video is None or not self._video.is_file():
            return
        target = Path(tempfile.gettempdir()) / "ArcClipper" / "roi_preview.jpg"
        ok, message = extract_frame(self._video, self._preview_seconds(), target)
        if not ok:
            self.status_label.setText(f"预览失败：{message}")
            return
        pixmap = QPixmap(str(target))
        if pixmap.isNull():
            self.status_label.setText("预览失败：无法读取预览图")
            return
        self.canvas.set_pixmap(pixmap)
        self._update_status()
