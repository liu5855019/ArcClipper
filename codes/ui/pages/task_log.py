# codes/ui/pages/task_log.py
# 任务日志视图同步：按文件偏移增量追加，保留用户的文本选区和滚动位置。
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtGui import QTextCursor

from codes.ui.core.common import _read_task_log, _task_log_path

# 滚动条距离底部不超过这个值，就认为用户正在跟随最新日志。
_SCROLL_BOTTOM_TOLERANCE = 2


class TaskLogMixin:
    def _init_log_view_state(self) -> None:
        self._log_task_path: str | None = None
        self._log_file_path: Path | None = None
        self._log_offset = 0
        self._log_legacy = False
        self._log_snapshot = ""

    def _ensure_log_view_state(self) -> None:
        if not hasattr(self, "_log_task_path"):
            self._init_log_view_state()

    def _reset_log_view_state(self) -> None:
        self._init_log_view_state()

    def _run_log_path(self) -> Path | None:
        """正在运行的任务的日志文件（界面写的日志必须进这个文件，而不是正在浏览的别的任务）。"""
        if self._current_work is None:
            return None
        return _task_log_path(Path(self._current_work))

    def _current_log_path(self) -> Path | None:
        """当前界面显示的任务的日志文件。"""
        if self._detail_task_path:
            return _task_log_path(Path(self._detail_task_path).parent)
        return self._run_log_path()

    @staticmethod
    def _write_log_file(path: Path, text: str) -> bool:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")
        except OSError:
            return False
        return True

    def _append_log(self, text: str, write_file: bool = True) -> None:
        """界面自己产生的日志也写进任务日志文件，然后按文件内容刷新日志框。"""
        if text and write_file:
            path = self._run_log_path()
            if path is not None:
                self._write_log_file(path, text)
        self._refresh_log_view()

    def _append_task_log(self, work: Path, text: str) -> None:
        """给指定任务追加一条界面日志，不依赖当前正在运行的是哪个任务。"""
        if not text:
            return
        work = Path(work)
        if not self._write_log_file(_task_log_path(work), text):
            return
        if self._detail_task_path and Path(self._detail_task_path).parent == work:
            self._sync_log_view(self._detail_task_path, work)

    def _refresh_log_view(self) -> None:
        """收到日志事件时刷新当前任务详情页的日志。"""
        if self._detail_task_path is None or self._detail_task_path != self._current_task_path:
            return
        self._sync_log_view(self._detail_task_path, Path(self._detail_task_path).parent)

    def _clear_log(self) -> None:
        path = self._current_log_path()
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")
            except OSError:
                pass
        if self._detail_task_path is None or self._detail_task_path != self._current_task_path:
            self._ensure_log_view_state()
            self.log.clear()
            self._reset_log_view_state()
            return
        self._refresh_log_view()

    def _sync_log_view(self, task_path: str, work: Path, *, force: bool = False) -> None:
        """把日志文件同步到日志框：追加内容只写新增部分，不重建整个文档。"""
        self._ensure_log_view_state()
        if not hasattr(self, "log"):
            return
        log_path = _task_log_path(work)
        if hasattr(self, "log_path_label"):
            self.log_path_label.setText(f"日志文件：{log_path}")

        same_source = (
            self._log_task_path == task_path
            and self._log_file_path == log_path
        )
        if force or not same_source:
            self._reload_log_view(task_path, work, log_path)
            return

        if self._log_legacy:
            if log_path.is_file():
                # 开始运行后 task.log 出现了：切回按文件偏移读取。
                self._reload_log_view(task_path, work, log_path)
                return
            text = _read_task_log(work)
            if text != self._log_snapshot:
                self._log_snapshot = text
                self._replace_log_text(text)
            return

        try:
            size = log_path.stat().st_size
        except OSError:
            self._reload_log_view(task_path, work, log_path)
            return
        if size < self._log_offset:
            # 文件被清空或截断：重新读取。
            self._reload_log_view(task_path, work, log_path)
            return
        if size == self._log_offset:
            return
        chunk, consumed = self._read_log_chunk(log_path, self._log_offset)
        if consumed <= 0:
            return
        self._log_offset += consumed
        if chunk:
            self._append_log_text(chunk)

    def _reload_log_view(self, task_path: str, work: Path, log_path: Path) -> None:
        text = _read_task_log(work)
        self._log_task_path = task_path
        self._log_file_path = log_path
        self._log_legacy = not log_path.is_file()
        if self._log_legacy:
            self._log_offset = 0
        else:
            try:
                self._log_offset = log_path.stat().st_size
            except OSError:
                self._log_offset = 0
        self._log_snapshot = text if self._log_legacy else ""
        self._replace_log_text(text)

    @staticmethod
    def _read_log_chunk(path: Path, offset: int) -> tuple[str, int]:
        """从字节偏移读取新增日志；末尾不完整的多字节字符留给下次读取。"""
        try:
            with path.open("rb") as handle:
                handle.seek(offset)
                data = handle.read()
        except OSError:
            return "", 0
        if not data:
            return "", 0
        end = len(data)
        while end > 0:
            try:
                return data[:end].decode("utf-8"), end
            except UnicodeDecodeError as exc:
                if exc.reason == "unexpected end of data" and exc.start >= len(data) - 3:
                    end = exc.start
                    continue
                return data.decode("utf-8", errors="replace"), len(data)
        return "", 0

    def _replace_log_text(self, text: str) -> None:
        self.log.setPlainText(text)
        scrollbar = self.log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _append_log_text(self, text: str) -> None:
        """在日志末尾追加文本，保留选区；用户没有停在底部时也不强行滚动。"""
        widget = self.log
        scrollbar = widget.verticalScrollBar()
        old_value = scrollbar.value()
        at_bottom = old_value >= scrollbar.maximum() - _SCROLL_BOTTOM_TOLERANCE
        old_cursor = widget.textCursor()
        anchor = old_cursor.anchor()
        position = old_cursor.position()

        cursor = QTextCursor(widget.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)

        restored = widget.textCursor()
        restored.setPosition(anchor)
        restored.setPosition(position, QTextCursor.MoveMode.KeepAnchor)
        widget.setTextCursor(restored)

        if at_bottom:
            scrollbar.setValue(scrollbar.maximum())
        else:
            scrollbar.setValue(min(old_value, scrollbar.maximum()))
