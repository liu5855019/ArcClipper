# codes/pipeline/paths.py
# 资源路径解析：源码运行时是项目根目录，PyInstaller 打包后是解包目录。
from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _source_root() -> Path:
    """源码根目录：codes/pipeline/paths.py -> 项目根目录。"""
    return Path(__file__).resolve().parents[2]


def resource_root() -> Path:
    """只读资源根目录：源码运行时是项目根目录，打包后是 PyInstaller 的 _MEIPASS。"""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return _source_root()


def project_root() -> Path:
    """源码根目录（用于启动子进程 / 设置工作目录）。打包后回退到 exe 所在目录。"""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return _source_root()


def default_model_dir() -> Path:
    return resource_root() / "models"


def default_output_root() -> Path:
    """统一输出目录：源码运行时是项目根/output，打包后是 exe 同级/output。"""
    return project_root() / "output"


def default_detect_model() -> Path:
    return default_model_dir() / "yolo26n.pt"


def default_action_model() -> Path:
    return default_model_dir() / "player_action.pt"
