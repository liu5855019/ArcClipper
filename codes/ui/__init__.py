# codes/ui/__init__.py
# 桌面应用界面包；代码按 core / pages / dialogs / widgets 分目录存放。

from __future__ import annotations

import importlib
import sys
from importlib.machinery import ModuleSpec

# 兼容旧的平铺模块导入路径（如 codes.ui.window），统一转发到分目录后的模块。
_LEGACY_ALIASES = {
    "anonymous_usage": "core.anonymous_usage",
    "app_settings": "core.app_settings",
    "common": "core.common",
    "worker_client": "core.worker_client",
    "window": "pages.window",
    "start_page": "pages.start_page",
    "settings_page": "pages.settings_page",
    "train_page": "pages.train_page",
    "tasks_page": "pages.tasks_page",
    "task_list_page": "pages.task_list_page",
    "task_detail_page": "pages.task_detail_page",
    "task_export": "pages.task_export",
    "task_run": "pages.task_run",
    "task_log": "pages.task_log",
    "segment_editor_page": "pages.segment_editor_page",
    "dataset_ratio": "dialogs.dataset_ratio",
    "dataset_dialogs": "dialogs.dataset_dialogs",
    "dataset_image_dialog": "dialogs.dataset_image_dialog",
    "dedupe_dialog": "dialogs.dedupe_dialog",
    "players_editor": "dialogs.players_editor",
    "params_panel": "widgets.params_panel",
    "roi_editor": "widgets.roi_editor",
}


class _LegacyAliasLoader:
    def __init__(self, target: str) -> None:
        self._target = target

    def create_module(self, spec):
        return importlib.import_module(self._target)

    def exec_module(self, module) -> None:
        return None


class _LegacyAliasFinder:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        prefix = f"{__name__}."
        if not fullname.startswith(prefix):
            return None
        target_name = _LEGACY_ALIASES.get(fullname[len(prefix):])
        if target_name is None:
            return None
        return ModuleSpec(
            fullname,
            _LegacyAliasLoader(f"{__name__}.{target_name}"),
            origin="legacy-alias",
        )


def _install_legacy_aliases() -> None:
    if not any(isinstance(finder, _LegacyAliasFinder) for finder in sys.meta_path):
        sys.meta_path.append(_LegacyAliasFinder)


_install_legacy_aliases()
del _install_legacy_aliases
