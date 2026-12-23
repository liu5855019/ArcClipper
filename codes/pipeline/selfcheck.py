# codes/pipeline/selfcheck.py
# 启动自检：ffmpeg / 模型 / 输出目录 / 依赖版本。只做轻量检查，不 import torch 或 cv2。
from __future__ import annotations

import json
import os
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

from .paths import (
    bundled_ffmpeg_dir,
    default_badminton_action_model,
    default_detect_model,
    default_tt_action_model,
    is_frozen,
)

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _resolve_ffmpeg() -> tuple[str | None, str | None]:
    """与 codes/tools/video_utils.py 相同的查找顺序：随程序携带 → PATH → 常见安装目录。"""
    bundled = bundled_ffmpeg_dir()
    if bundled is not None:
        return str(bundled / "ffmpeg.exe"), str(bundled / "ffprobe.exe")

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        return ffmpeg, ffprobe
    if ffmpeg:
        candidate = Path(ffmpeg).parent / "ffprobe.exe"
        if candidate.is_file():
            return ffmpeg, str(candidate)
    for folder in (
        Path.home() / "ffmpeg-bin",
        Path("C:/ffmpeg/bin"),
        Path("C:/Program Files/ffmpeg/bin"),
    ):
        ff = folder / "ffmpeg.exe"
        fp = folder / "ffprobe.exe"
        if ff.is_file() and fp.is_file():
            return str(ff), str(fp)
    return ffmpeg, ffprobe


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        # 打包后 dist-info 不一定会被收集进来，但依赖确实已经内置。
        return "内置" if is_frozen() else None


def _dir_writable(path: Path) -> tuple[bool, str]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_bytes(b"ok")
        probe.unlink()
        return True, ""
    except OSError as exc:
        return False, str(exc)


def _free_gb(path: Path) -> float | None:
    try:
        return round(shutil.disk_usage(path).free / (1024 ** 3), 1)
    except OSError:
        return None


def check_environment(
    out_dir: str | Path | None = None,
    detect_model: str | Path | None = None,
    action_model: str | Path | None = None,
    badminton_action_model: str | Path | None = None,
) -> dict:
    ffmpeg, ffprobe = _resolve_ffmpeg()
    detect = Path(detect_model) if detect_model else default_detect_model()
    action = Path(action_model) if action_model else default_tt_action_model()
    badminton = (
        Path(badminton_action_model)
        if badminton_action_model
        else default_badminton_action_model()
    )

    problems: list[str] = []
    warnings: list[str] = []

    if not ffmpeg:
        problems.append(
            "找不到 ffmpeg（抽帧和裁剪都需要它）。源码运行请把 ffmpeg shared "
            "放到 packaging/ffmpeg/bin，或安装 ffmpeg 并加入 PATH；Release 打包时会自动带上"
        )
    if not ffprobe:
        problems.append("找不到 ffprobe（读取视频信息需要它）")
    if not action.is_file():
        problems.append(f"乒乓球动作预测模型不存在: {action}")
    if not detect.is_file():
        warnings.append(f"人物检测模型不存在: {detect}（首次运行会尝试自动下载）")
    if not badminton.is_file():
        warnings.append(f"羽毛球动作预测模型不存在: {badminton}")

    result: dict = {
        "ffmpeg": {"ok": bool(ffmpeg), "path": ffmpeg},
        "ffprobe": {"ok": bool(ffprobe), "path": ffprobe},
        "detect_model": {"ok": detect.is_file(), "path": str(detect)},
        "action_model": {"ok": action.is_file(), "path": str(action)},
        "badminton_action_model": {
            "ok": badminton.is_file(),
            "path": str(badminton),
        },
        "torch": {"version": _package_version("torch")},
        "pyside6": {"version": _package_version("PySide6")},
        "out_dir": None,
        "problems": problems,
        "warnings": warnings,
    }

    if out_dir:
        target = Path(out_dir)
        writable, error = _dir_writable(target)
        result["out_dir"] = {
            "ok": writable,
            "path": str(target),
            "free_gb": _free_gb(target),
            "error": error,
        }
        if not writable:
            problems.append(f"输出目录不可写: {target} ({error})")

    return result


def probe_video(video_path: str | Path) -> dict | None:
    """用 ffprobe 读取时长 / 分辨率 / 帧率；失败返回 None。"""
    _, ffprobe = _resolve_ffmpeg()
    if not ffprobe:
        return None
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,duration:stream_side_data=rotation",
        "-show_entries", "format=duration",
        "-of", "json", str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=20,
                              creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError:
        return None

    streams = data.get("streams") or [{}]
    stream = streams[0]
    duration = _to_float(stream.get("duration")) or _to_float((data.get("format") or {}).get("duration"))
    fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate"))
    width, height = stream.get("width"), stream.get("height")
    # ffprobe 报编码尺寸；90/270° 旋转的视频，OpenCV / ffmpeg 预览出来宽高会交换。
    rotation = 0
    for side_data in stream.get("side_data_list") or []:
        if isinstance(side_data, dict) and side_data.get("rotation") is not None:
            rotation = int(float(side_data["rotation"]))
            break
    if abs(rotation) % 180 == 90 and isinstance(width, int) and isinstance(height, int):
        width, height = height, width
    try:
        size_mb = round(Path(video_path).stat().st_size / (1024 ** 2), 1)
    except OSError:
        size_mb = None
    return {
        "duration": duration,
        "fps": fps,
        "width": width,
        "height": height,
        "size_mb": size_mb,
    }


def extract_frame(video_path: str | Path, seconds: float, out_path: str | Path) -> tuple[bool, str]:
    """用 ffmpeg 抽取指定时间点的一帧，供选区预览。返回 (是否成功, 错误信息)。"""
    ffmpeg, _ = _resolve_ffmpeg()
    if not ffmpeg:
        return False, "找不到 ffmpeg"

    target = Path(out_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
    except OSError as exc:
        return False, str(exc)

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-ss", f"{max(float(seconds), 0.0):.3f}",
        "-i", str(video_path),
        "-frames:v", "1", "-q:v", "2", "-y", str(target),
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=20,
                              creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)

    if proc.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        message = (proc.stderr or "ffmpeg 没有输出预览帧").strip()
        return False, message.splitlines()[-1] if message else "ffmpeg 没有输出预览帧"
    return True, ""


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_rate(value) -> float | None:
    if not value or value == "0/0":
        return None
    text = str(value)
    if "/" in text:
        num, _, den = text.partition("/")
        try:
            num_f, den_f = float(num), float(den)
        except ValueError:
            return None
        return round(num_f / den_f, 3) if den_f else None
    return _to_float(text)
