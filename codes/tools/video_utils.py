# video_utils.py

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from codes.logger import LOG
from tqdm import tqdm


ffmpeg_path: str = "ffmpeg"
ffprobe_path: str = "ffprobe"

# 在打包成无控制台的窗口程序后，子进程（ffmpeg/ffprobe）默认会弹出黑色控制台窗口。
# 统一带上 CREATE_NO_WINDOW，命令行运行和界面运行都不会多出窗口。
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


# 查找 ffprobe 和 ffmpeg：优先用随程序携带的版本，其次 PATH，最后扫描常见安装目录
def _resolve_tools():
    import shutil

    from codes.pipeline.paths import bundled_ffmpeg_dir

    bundled = bundled_ffmpeg_dir()
    if bundled is not None:
        return str(bundled / "ffmpeg.exe"), str(bundled / "ffprobe.exe")

    probe = shutil.which("ffprobe")
    if probe:
        ffmpeg = shutil.which(ffmpeg_path)
        if ffmpeg:
            return ffmpeg, probe
    ffmpeg = shutil.which(ffmpeg_path)
    if ffmpeg:
        candidate = str(Path(ffmpeg).parent / "ffprobe.exe" )
        if Path(candidate).exists():
            return ffmpeg, candidate
    common_dirs = [
        str(Path.home() / "ffmpeg-bin"),
        "C:/ffmpeg/bin",
        "C:/Program Files/ffmpeg/bin",
    ]
    for d in common_dirs:
        ff = d + "/ffmpeg.exe"
        fp = d + "/ffprobe.exe"
        if Path(ff).exists() and Path(fp).exists():
            return ff, fp
    LOG.warning(
        "未找到 ffmpeg/ffprobe，视频处理会失败。源码运行请把 ffmpeg shared "
        "放到 packaging/ffmpeg/bin，或安装 ffmpeg 并加入 PATH；Release 打包时会自动带上"
    )
    return ffmpeg_path, ffprobe_path


ffmpeg_path, ffprobe_path = _resolve_tools()


def get_acc_codec(codec: str = "h264") -> str:
    return resolve_h264_encoder()


def _run_ffmpeg_with_progress(
    cmd: list[str],
    total_duration: float,
    desc: str = "处理中",
) -> None:
    cmd = cmd + ["-progress", "pipe:1", "-loglevel", "quiet"]
    with tqdm(total=total_duration, desc=desc, unit="s", unit_scale=True) as pbar:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            creationflags=CREATE_NO_WINDOW,
        )
        last_time = 0.0
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("out_time_us="):
                try:
                    us = int(line.split("=", 1)[1])
                    current_time = us / 1_000_000
                    delta = current_time - last_time
                    if delta > 0:
                        pbar.update(delta)
                    last_time = current_time
                except ValueError:
                    pass
            elif line == "progress=end":
                pbar.update(total_duration - last_time)
                break
        proc.wait()
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd, stderr=proc.stderr.read())


# def get_video_info(input_file: str) -> VideoInfo:
#     cmd = [
#         ffprobe_path,
#         "-v",
#         "quiet",
#         "-print_format",
#         "json",
#         "-show_format",
#         "-show_streams",
#         input_file,
#     ]
#     result = subprocess.run(cmd, capture_output=True, text=True, check=True)
#     data: dict[str, Any] = json.loads(result.stdout)

#     video_stream = None
#     for stream in data.get("streams", []):
#         if stream.get("codec_type") == "video":
#             video_stream = stream
#             break

#     if video_stream is None:
#         raise ValueError(f"No video stream found in {input_file}")

#     fps_str = video_stream.get("r_frame_rate", "30/1")
#     if "/" in fps_str:
#         num, den = fps_str.split("/")
#         fps = float(num) / float(den) if float(den) != 0 else 30.0
#     else:
#         fps = float(fps_str)

#     fmt = data.get("format", {})

#     return VideoInfo(
#         fps=fps,
#         duration=float(fmt.get("duration", 0)),
#         codec_name=video_stream.get("codec_name", "h264"),
#         bit_rate=str(fmt.get("bit_rate", "0")),
#         video_path=input_file,
#         video_file=Path(input_file),
#     )


# def get_video_base_info(input_file: str) -> VideoBaseInfo:
#     info = get_video_info(input_file)
#     return VideoBaseInfo(duration=info.duration, size=0)


def clip_video_by_times(
    input_file: str, start_time: float, duration: float, output_file: str
) -> None:
    cmd: list[str] = [
        ffmpeg_path,
        "-loglevel",
        "error",
        "-y",
        "-ss",
        str(start_time),
        "-i",
        input_file,
        "-t",
        str(duration),
        "-c",
        "copy",
        output_file,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True,
                   creationflags=CREATE_NO_WINDOW)


def merge_videos_by_ffmpeg(
    input_files: list[str],
    output_file: str,
    codec: str,
    bit_rate: str,
) -> None:
    for file in input_files:
        if not Path(file).exists():
            raise FileNotFoundError(f"文件不存在: {file}")

    with TemporaryDirectory() as temp_dir:
        temp_filelist = str(Path(temp_dir) / "filelist.txt")
        with open(temp_filelist, "w", encoding="utf-8") as f:
            for file in input_files:
                escaped_file = file.replace("'", "'\\''")
                f.write(f"file '{escaped_file}'\n")

        encoder = get_acc_codec(codec)
        cmd: list[str] = [
            ffmpeg_path,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            temp_filelist,
            "-c:v",
            encoder,
            *h264_quality_args(encoder, 20, preset="fast"),
            "-b:v",
            bit_rate,
            output_file,
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                       creationflags=CREATE_NO_WINDOW)


def _test_encoder(encoder: str, hwaccel: str = "") -> bool:
    try:
        cmd = [ffmpeg_path]
        if hwaccel:
            cmd += ["-hwaccel", hwaccel]
        cmd += ["-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.1",
                "-frames:v", "1", "-c:v", encoder, "-f", "null", "-"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10,
                                creationflags=CREATE_NO_WINDOW)
        if result.returncode != 0:
            lines = [l.strip() for l in result.stderr.splitlines() if l.strip()]
            summary = " | ".join(lines[-3:])[-500:]
            LOG.warning(f"编码器 {encoder} 测试失败: {summary}")
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        LOG.warning(f"编码器 {encoder} 测试超时")
        return False
    except FileNotFoundError:
        LOG.warning(f"编码器 {encoder} 测试失败: ffmpeg 未找到")
        return False
    except subprocess.CalledProcessError as e:
        LOG.warning(f"编码器 {encoder} 测试失败: {e.stderr[:500] if e.stderr else str(e)}")
        return False


def _get_duration(input_file: str) -> float:
    try:
        cmd = [ffprobe_path, "-v", "quiet", "-print_format", "json",
               "-show_entries", "format=duration", input_file]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True,
                                creationflags=CREATE_NO_WINDOW)
        data = json.loads(result.stdout)
        return float(data.get("format", {}).get("duration", 0))
    except Exception:
        return 0.0


def _get_rotation(input_file: str) -> int:
    try:
        cmd = [ffprobe_path, "-v", "quiet", "-print_format", "json",
               "-show_streams", input_file]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True,
                                creationflags=CREATE_NO_WINDOW)
        data = json.loads(result.stdout)
        for stream in data.get("streams", []):
            if stream.get("codec_type") != "video":
                continue
            for sd in stream.get("side_data_list", []):
                if sd.get("side_data_type") == "Display Matrix":
                    return int(sd.get("rotation", 0))
            tags = stream.get("tags", {})
            if "rotate" in tags:
                return int(tags["rotate"])
        return 0
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# H.264 编码器探测
# 部分 ffmpeg 构建不含 libx264（GPL 组件），硬编码会报 Unknown encoder。
# 这里按“硬件速度优先、软件兜底”的顺序探测一次并缓存结果：
#   nvenc → qsv → amf → libx264 → mf → libopenh264
# 前三项是硬件编码；libx264 作为画质更稳的软件兜底排在 mf 之前，
# 最后 libopenh264 仅在精简构建里作为最后手段。
# ---------------------------------------------------------------------------
_H264_ENCODERS = (
    "h264_nvenc",
    "h264_qsv",
    "h264_amf",
    "libx264",
    "h264_mf",
    "libopenh264",
)
_h264_encoder: str | None = None


def resolve_h264_encoder() -> str:
    """返回当前 ffmpeg 可用的 H.264 编码器名称；没有可用项时抛 RuntimeError。"""
    global _h264_encoder
    if _h264_encoder is not None:
        return _h264_encoder
    for encoder in _H264_ENCODERS:
        if _test_encoder(encoder):
            _h264_encoder = encoder
            LOG.info(f"使用 H.264 编码器: {encoder}")
            return encoder
    raise RuntimeError(
        "当前 ffmpeg 没有可用的 H.264 编码器（已尝试: "
        + ", ".join(_H264_ENCODERS)
        + "）"
    )


def h264_quality_args(encoder: str, crf: int = 20,
                      preset: str = "veryfast") -> list[str]:
    """返回指定 H.264 编码器支持的画质参数（crf 越小画质越高）。"""
    if encoder == "h264_nvenc":
        # cq 为恒定质量模式；-b:v 0 表示不额外限制目标码率，交给 maxrate/bufsize 控制
        return ["-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
    if encoder == "h264_qsv":
        return ["-preset", preset, "-global_quality", str(crf)]
    if encoder == "h264_amf":
        return ["-quality", "balanced", "-rc", "cqp",
                "-qp_i", str(crf), "-qp_p", str(crf), "-qp_b", str(crf)]
    if encoder in ("h264_mf", "libopenh264"):
        # 这两个编码器没有 crf 参数，用码率兜底；maxrate/bufsize 仍由调用方按源码率传入
        return ["-b:v", "8M"]
    return ["-preset", preset, "-crf", str(crf)]


def _best_encoder_config(width: int, input_file: str, has_rotation: bool = False) -> tuple[list[str], str]:
    # 与全局统一顺序一致（速度优先），QSV 额外使用全 GPU 缩放路径
    encoder = resolve_h264_encoder()

    if encoder == "h264_qsv":
        if has_rotation:
            # 视频带旋转元数据（如 rotation=180）时，不能走纯 GPU 路径
            # 因为 QSV 的 GPU 自动旋转只作用在 CPU 帧上
            # 所以不指定 hwaccel_output_format，让帧回到 CPU
            # ffmpeg 自动旋转生效后，再用 scale 缩放
            return (
                [ffmpeg_path, "-hwaccel", "qsv",
                 "-i", input_file,
                 "-vf", f"scale={width}:-1",
                 "-c:v", "h264_qsv", "-y"],
                "QSV",
            )
        # 无旋转：解码、缩放、编码全程走 QSV GPU，速度最快
        return (
            [ffmpeg_path, "-hwaccel", "qsv", "-hwaccel_output_format", "qsv",
             "-i", input_file,
             "-vf", f"scale_qsv={width}:-1",
             "-c:v", "h264_qsv", "-y"],
            "QSV",
        )

    return (
        [ffmpeg_path, "-i", input_file,
         "-vf", f"scale={width}:-1",
         "-c:v", encoder, "-y"],
        encoder,
    )


def resize_video_ratio(input_file: str, output_file: str, width: int):
    duration = _get_duration(input_file)
    rotation = _get_rotation(input_file)
    if rotation:
        LOG.info(f"检测到视频旋转: {rotation}°，ffmpeg 会自动纠正")
    cmd, encoder_name = _best_encoder_config(width, input_file, bool(rotation))
    cmd = cmd + [output_file]
    LOG.info(f"使用编码器: {encoder_name}")
    _run_ffmpeg_with_progress(cmd, duration, desc="调整分辨率")
