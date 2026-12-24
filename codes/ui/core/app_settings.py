# codes/ui/core/app_settings.py
# 程序配置持久化：放程序目录的 settings.json，不写系统注册表。
# 源码运行是项目根目录，打包后是 exe 所在目录；目录不可写时只记录错误，不崩。
#
# 只提供 QSettings 里用到的几个方法：value / setValue / remove / sync。
# 这样界面代码不用区分“以前用 QSettings、现在用 JSON”。
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from PySide6.QtCore import QByteArray

from codes.pipeline.paths import project_root

SETTINGS_NAME = "settings.json"

# 这些键在 JSON 里存成 base64 文本，读出来还原成 QByteArray（对齐 QSettings 的行为）。
_BYTES_KEYS = {"geometry"}

# 旧版本把配置写在注册表里，第一次用 settings.json 时迁移过来，然后清掉旧键。
_LEGACY_ORG = ("PingPang", "Clipper")


def settings_path() -> Path:
    """settings.json 的完整路径（程序目录下）。"""
    return project_root() / SETTINGS_NAME


class AppSettings:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else settings_path()
        self.last_error: str = ""
        self._data: dict = {}
        self._loaded_from_file = self._load()
        if not self._loaded_from_file:
            self._migrate_from_registry()

    # ------------------------------------------------------------------
    # 读写
    # ------------------------------------------------------------------
    def value(self, key: str, default=None, type=None):
        if key not in self._data:
            return default
        raw = self._data[key]
        if key in _BYTES_KEYS and isinstance(raw, str):
            try:
                return QByteArray(base64.b64decode(raw.encode("ascii")))
            except (ValueError, TypeError):
                return default
        if type is str:
            return "" if raw is None else str(raw)
        if type is int:
            try:
                return int(raw)
            except (TypeError, ValueError):
                return default
        if type is bool:
            return bool(raw)
        return raw

    def setValue(self, key: str, value) -> None:
        if isinstance(value, QByteArray):
            self._data[key] = base64.b64encode(bytes(value)).decode("ascii")
        else:
            self._data[key] = value
        self.sync()

    def remove(self, key: str) -> None:
        if key in self._data:
            self._data.pop(key, None)
            self.sync()

    def sync(self) -> bool:
        """把内存里的值写成 settings.json；返回是否成功。"""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
            self.last_error = ""
            return True
        except OSError as exc:
            self.last_error = str(exc)
            return False

    # ------------------------------------------------------------------
    # 内部：读文件 / 迁移旧注册表配置
    # ------------------------------------------------------------------
    def _load(self) -> bool:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return False
        except OSError as exc:
            self.last_error = str(exc)
            return False
        try:
            data = json.loads(text)
        except ValueError as exc:
            self.last_error = f"settings.json 格式不对：{exc}"
            return False
        if not isinstance(data, dict):
            self.last_error = "settings.json 内容不是对象"
            return False
        self._data = data
        return True

    def _migrate_from_registry(self) -> None:
        """旧版本用 QSettings 写注册表：读到就搬进 settings.json，然后删掉旧键。"""
        try:
            from PySide6.QtCore import QSettings

            old = QSettings(*_LEGACY_ORG)
            keys = old.allKeys()
            if not keys:
                return
            for key in keys:
                raw = old.value(key)
                if isinstance(raw, QByteArray):
                    self._data[key] = base64.b64encode(bytes(raw)).decode("ascii")
                else:
                    self._data[key] = raw
            old.clear()
            old.sync()
        except (ImportError, OSError, RuntimeError):
            return
        self.sync()
