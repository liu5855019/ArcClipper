# codes/pipeline/clip.py
# 回合分段与成片合成：分段文件就是「回合分段」阶段的产物，成片由剩余分段拼出来。
# 这里只做文件层面的读写（列分段、删分段、拼接成片），不依赖 torch / cv2 之外的重型模块。
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .stage_specs import segments_dir

# 注意：ffmpeg 相关工具在函数里再导入。codes.tools.video_utils 会 import codes.logger，
# 而 loguru 在打包后的窗口程序里（sys.stderr 为 None）会在 import 时抛错，
# 所以界面进程启动时不能碰它。

# 分段目录名与文件名规则（与 codes/pipeline/clip_video.py 的 clip_segments 保持一致）
SEGMENT_GLOB = "segment_*.mp4"
_SEGMENT_NAME_RE = re.compile(r"_s(?P<start>[0-9.]+)-(?P<end>[0-9.]+)\.mp4$")


def segment_span(path: Path) -> tuple[float, float] | None:
    """从分段文件名解析出起止秒数；旧文件不符合命名规则时返回 None。"""
    match = _SEGMENT_NAME_RE.search(Path(path).name)
    if match is None:
        return None
    try:
        start = float(match.group("start"))
        end = float(match.group("end"))
    except ValueError:
        return None
    if end <= start:
        return None
    return start, end


def list_segment_files(work: Path) -> list[Path]:
    """列出任务里可用的分段文件（按文件名排序，跳过空文件）。"""
    folder = segments_dir(work)
    if not folder.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(folder.glob(SEGMENT_GLOB)):
        try:
            if path.is_file() and path.stat().st_size > 0:
                files.append(path)
        except OSError:
            continue
    return files


def segment_duration(path: Path) -> float | None:
    span = segment_span(path)
    if span is None:
        return None
    return round(span[1] - span[0], 3)


def delete_segment(path: Path) -> bool:
    """删除一个分段文件；删完如果分段目录空了就一起删掉。"""
    path = Path(path)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError:
        return False
    folder = path.parent
    try:
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    except OSError:
        pass
    return True


# 常见的源视频音频为 AAC 320k，按同档码率重新编码以尽量减小音质变化。
SEGMENT_AUDIO_BITRATE = "320k"


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _as_positive_int(value) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return 0
    return max(0, number)


def _probe_segment(path: Path) -> dict:
    """读取分段的视频起点/时长与音频参数，供合成前标准化使用。"""
    from codes.tools.video_utils import CREATE_NO_WINDOW, ffprobe_path

    done = subprocess.run(
        [
            ffprobe_path, "-v", "error",
            "-show_entries",
            (
                "format=start_time,duration:"
                "stream=codec_type,start_time,duration,sample_rate,channels,channel_layout"
            ),
            "-of", "json", str(path),
        ],
        check=False, capture_output=True, text=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"读取分段信息失败（{Path(path).name}）：{(done.stderr or '').strip()[-200:]}"
        )
    try:
        data = json.loads(done.stdout or "{}")
    except ValueError as exc:
        raise RuntimeError(f"读取分段信息失败（{Path(path).name}）：ffprobe 输出无法解析") from exc

    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError(f"分段里没有视频流：{Path(path).name}")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = _as_float(video.get("duration"))
    if duration <= 0:
        duration = _as_float((data.get("format") or {}).get("duration"))
    return {
        "video_start": max(_as_float(video.get("start_time")), 0.0),
        "video_duration": duration,
        "has_audio": audio is not None,
        "audio_rate": _as_positive_int(audio.get("sample_rate")) if audio else 0,
        "audio_channels": _as_positive_int(audio.get("channels")) if audio else 0,
        "channel_layout": str(audio.get("channel_layout") or "") if audio else "",
    }


def _resolve_audio_spec(infos: list[dict]) -> dict | None:
    """统一所有分段的音频参数；没有音频时返回 None。"""
    first = next((info for info in infos if info["has_audio"]), None)
    if first is None:
        return None
    rate = first["audio_rate"] or 48000
    channels = first["audio_channels"] or 2
    layout = first["channel_layout"]
    if not layout or layout == "unknown":
        layout = "mono" if channels == 1 else "stereo"
    return {"rate": rate, "channels": channels, "layout": layout}


def _normalize_segment(src: Path, dst: Path, info: dict, audio_spec: dict | None) -> None:
    """把单个分段整理成起点为 0、音画等长的中间文件。

    旧版本用 `-c:a copy` 切分段时，AAC 会带着关键帧前的负时间戳预卷进入分段，
    直接 concat copy 会在拼接触点产生异常音频包与视频帧间隔（播放卡顿）。
    这里视频保持 copy，音频解码成无损 PCM 并补齐/裁到视频时长，同时消掉首帧偏移；
    中间文件用 PCM 只是为了避免在标准化阶段再做一次有损 AAC 编码，
    最终拼接时再统一编码一次 AAC。
    """
    from codes.tools.video_utils import CREATE_NO_WINDOW, ffmpeg_path

    start = info["video_start"]
    duration = info["video_duration"]
    use_audio = audio_spec is not None
    need_silence = use_audio and not info["has_audio"] and duration > 0

    cmd = [ffmpeg_path, "-y", "-v", "error"]
    if start > 1e-6:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", str(src)]
    if need_silence:
        cmd += [
            "-f", "lavfi", "-i",
            f"anullsrc=r={audio_spec['rate']}:cl={audio_spec['layout']}",
        ]

    cmd += ["-map", "0:v:0"]
    if use_audio and (info["has_audio"] or need_silence):
        if need_silence:
            cmd += ["-map", "1:a:0"]
        else:
            cmd += ["-map", "0:a:0"]
            if duration > 0:
                cmd += ["-af", "apad"]
        cmd += [
            "-c:a", "pcm_s16le",
            "-ar", str(audio_spec["rate"]), "-ac", str(audio_spec["channels"]),
        ]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "copy"]
    if duration > 0:
        cmd += ["-t", f"{duration:.6f}"]
    cmd.append(str(dst))

    done = subprocess.run(
        cmd, check=False, capture_output=True, text=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"分段预处理失败（{src.name}）：{(done.stderr or '').strip()[-300:]}"
        )
    if not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError(f"分段预处理失败（{src.name}）：输出文件为空")


def _concat_entry(path: Path) -> str:
    escaped = Path(path).resolve().as_posix().replace("'", "'\\''")
    return f"file '{escaped}'\n"


def merged_video_timing_ok(path: Path) -> bool:
    """粗略检查成片的音视频是否都从 0 开始且总时长基本一致。

    旧版 concat copy 合成会把音频预卷/首帧偏移带进成片，表现为视频起点偏大、
    音视频总时长差出明显一截。判定为异常时让流水线重新合成，而不是复用坏成片。
    探针不可用时返回 True，避免探测工具异常导致无条件重跑。
    """
    from codes.tools.video_utils import CREATE_NO_WINDOW, ffprobe_path

    try:
        done = subprocess.run(
            [
                ffprobe_path, "-v", "error",
                "-show_entries",
                "stream=codec_type,start_time,duration",
                "-of", "json", str(path),
            ],
            check=False, capture_output=True, text=True,
            creationflags=CREATE_NO_WINDOW,
        )
    except OSError:
        return True
    if done.returncode != 0:
        return True
    try:
        data = json.loads(done.stdout or "{}")
    except ValueError:
        return True

    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        return False
    if abs(_as_float(video.get("start_time"))) > 0.05:
        return False
    video_duration = _as_float(video.get("duration"))
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        return True
    if abs(_as_float(audio.get("start_time"))) > 0.05:
        return False
    audio_duration = _as_float(audio.get("duration"))
    return not (
        video_duration > 0
        and audio_duration > 0
        and abs(video_duration - audio_duration) > 0.1
    )


def merge_segment_files(paths: list[Path], out_path: Path) -> Path:
    """把分段按顺序拼成成片：视频无损 copy，音频只在最终合成时编码一次 AAC。

    每个分段先标准化（起点归零、音频用无损 PCM 补齐到视频时长），再用
    concat demuxer 拼接并保留连续时间戳，最后统一编码一次 AAC 输出。
    这样旧版本切出的带音频预卷分段也能正常重新合成，并减少重复有损转码。
    先写到临时文件，成功后再替换目标文件，避免失败时把旧成片毁掉。
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("没有可合成的分段文件")
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f"分段文件不存在：{missing[0]}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from codes.tools.video_utils import CREATE_NO_WINDOW, ffmpeg_path

    infos = [_probe_segment(path) for path in paths]
    audio_spec = _resolve_audio_spec(infos)
    temp_out = out_path.with_name(out_path.stem + ".tmp.mp4")
    try:
        with tempfile.TemporaryDirectory(prefix="arc_merge_") as temp_dir:
            tmp_dir = Path(temp_dir)
            parts: list[Path] = []
            for index, (path, info) in enumerate(zip(paths, infos)):
                part = tmp_dir / f"part_{index:03d}.mov"
                _normalize_segment(path, part, info, audio_spec)
                parts.append(part)

            list_file = tmp_dir / "concat.txt"
            list_file.write_text(
                "".join(_concat_entry(path) for path in parts),
                encoding="utf-8",
            )
            cmd = [
                ffmpeg_path, "-y", "-v", "error",
                "-f", "concat", "-safe", "0",
                "-i", str(list_file),
                "-map", "0:v:0",
            ]
            if audio_spec is not None:
                cmd += [
                    "-map", "0:a:0?", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", SEGMENT_AUDIO_BITRATE,
                    "-ar", str(audio_spec["rate"]), "-ac", str(audio_spec["channels"]),
                ]
            else:
                cmd += ["-an", "-c:v", "copy"]
            cmd += ["-copyts", str(temp_out)]
            done = subprocess.run(
                cmd, check=False, capture_output=True, text=True,
                creationflags=CREATE_NO_WINDOW,
            )
            if done.returncode != 0:
                raise RuntimeError(f"合成失败：{(done.stderr or '').strip()[-300:]}")
            if not temp_out.is_file() or temp_out.stat().st_size == 0:
                raise RuntimeError("合成失败：输出文件为空")
        os.replace(temp_out, out_path)
    finally:
        try:
            temp_out.unlink()
        except OSError:
            pass
    return out_path
