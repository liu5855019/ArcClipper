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


def user_model_dir() -> Path:
    """可写模型目录：源码运行是项目根/models，打包后是 exe 同级/models。"""
    return project_root() / "models"


def _writable_model_path(filename: str, fallback: str) -> Path:
    name = str(filename or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not name or name in {".", ".."}:
        name = fallback
    return user_model_dir() / name


def writable_tt_action_model(filename: str = "") -> Path:
    """可写的乒乓球动作预测模型路径：保留 assets 文件名，直接放在 models 目录。"""
    return _writable_model_path(filename, "tt_action.pt")


def writable_badminton_action_model(filename: str = "") -> Path:
    """可写的羽毛球动作预测模型路径：保留 assets 文件名，直接放在 models 目录。"""
    return _writable_model_path(filename, "badminton_action.pt")


def default_detect_model() -> Path:
    return default_model_dir() / "yolo26n.pt"


def default_tt_action_model() -> Path:
    """乒乓球动作预测模型：优先使用可写目录里的模型，否则回退内置模型。"""
    writable = writable_tt_action_model()
    if writable.is_file():
        return writable
    return default_model_dir() / "tt_action.pt"


def default_action_model() -> Path:
    """兼容旧调用名：返回乒乓球动作预测模型。"""
    return default_tt_action_model()


def default_badminton_action_model() -> Path:
    """羽毛球动作预测模型（供后续羽毛球剪辑使用）。"""
    return default_model_dir() / "badminton_action.pt"


def default_train_base_model() -> Path:
    """训练动作分类模型的预训练起点（推理仍使用 models/tt_action.pt）。"""
    return default_model_dir() / "yolo26n-cls.pt"


def bundled_ffmpeg_dir() -> Path | None:
    """返回随程序携带的 ffmpeg 目录（含 ffmpeg.exe / ffprobe.exe），没有则 None。

    查找顺序：
    1. exe 同级的 ffmpeg/bin（方便用户手动替换版本）
    2. PyInstaller 打包进去的 ffmpeg/bin（源码运行时是项目根/ffmpeg/bin）
    3. 源码仓库里的 packaging/ffmpeg/bin
    """
    for folder in (
        project_root() / "ffmpeg" / "bin",
        resource_root() / "ffmpeg" / "bin",
        _source_root() / "packaging" / "ffmpeg" / "bin",
    ):
        if (folder / "ffmpeg.exe").is_file() and (folder / "ffprobe.exe").is_file():
            return folder
    return None
