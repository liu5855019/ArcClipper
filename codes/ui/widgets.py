# codes/ui/widgets.py
# 主窗口专用的轻量控件：图像预览标签与阶段预览线程。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel


class _DoubleClickFilter(QObject):
    """把产物单元格里的双击转回阶段行，单元格控件会吞掉表格自身的双击事件。"""

    def __init__(self, callback, parent=None) -> None:
        super().__init__(parent)
        self._callback = callback

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonDblClick:
            self._callback()
            return True
        return False


class _ImageView(QLabel):
    """按窗口大小等比缩放显示一张图片。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._source = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setStyleSheet("background: #111;")

    def set_image(self, path: Path) -> None:
        self._source = QPixmap(str(path))
        self._rescale()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source.isNull():
            self.clear()
            return
        self.setPixmap(
            self._source.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

class _PreviewThread(QThread):
    """在后台生成阶段抽样预览图，避免读取几十张高分辨率帧时卡住界面。"""

    ready = Signal(object)
    failed = Signal(str)

    def __init__(self, work: Path, stem: str, key: str, roi: list, parent=None) -> None:
        super().__init__(parent)
        self._work = Path(work)
        self._stem = stem
        self._key = key
        self._roi = roi

    def run(self) -> None:
        try:
            from codes.pipeline.visualize import render_stage_preview

            folder = render_stage_preview(self._work, self._stem, self._key, roi=self._roi)
        except Exception as exc:  # noqa: BLE001 - 通过信号把原因交回界面
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.ready.emit(folder)

class _ExportThread(QThread):
    """在后台把运动员裁剪图和标签导出到 {output}/datasets/{视频名}_dataset 文件夹，避免界面卡死。"""

    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        action_source: Path,
        out_dir: Path,
        stem: str,
        parent=None,
        *,
        mode: str = "direct",
    ) -> None:
        super().__init__(parent)
        self._action_source = Path(action_source)
        self._out_dir = Path(out_dir)
        self._stem = stem
        self._mode = mode

    def run(self) -> None:
        try:
            from codes.pipeline.export_dataset import export_players

            result = export_players(
                self._action_source,
                self._out_dir,
                self._stem,
                progress=self.progress.emit,
                cancelled=self.isInterruptionRequested,
                mode=self._mode,
            )
        except Exception as exc:  # noqa: BLE001 - 通过信号把原因交回界面
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.done.emit(result)


class _FindDuplicatesThread(QThread):
    """在后台按感知哈希查找指定分类的重复组，只计算不改文件。"""

    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        export_dir: Path,
        action: str,
        threshold: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._export_dir = Path(export_dir)
        self._action = action
        self._threshold = int(threshold)

    def run(self) -> None:
        try:
            from codes.pipeline.export_dataset import find_duplicate_groups

            groups = find_duplicate_groups(
                self._export_dir,
                self._action,
                threshold=self._threshold,
                progress=self.progress.emit,
                cancelled=self.isInterruptionRequested,
            )
        except Exception as exc:  # noqa: BLE001 - 通过信号把原因交回界面
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.done.emit(groups)


class _MergeThread(QThread):
    """在后台把剩余分段拼成成片，避免合成大文件时界面卡死。"""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, work: Path, out_path: Path, parent=None) -> None:
        super().__init__(parent)
        self._work = Path(work)
        self._out_path = Path(out_path)

    def run(self) -> None:
        try:
            from codes.pipeline.clip import list_segment_files, merge_segment_files

            segments = list_segment_files(self._work)
            if not segments:
                raise ValueError("没有可合成的分段文件")
            merge_segment_files(segments, self._out_path)
        except Exception as exc:  # noqa: BLE001 - 通过信号把原因交回界面
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.done.emit(self._out_path)
