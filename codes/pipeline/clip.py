# codes/pipeline/clip.py
# 回合分段与成片合成：分段文件就是「回合分段」阶段的产物，成片由剩余分段拼出来。
# 这里只做文件层面的读写（列分段、删分段、拼接成片），不依赖 torch / cv2 之外的重型模块。
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

# 注意：ffmpeg 相关工具在函数里再导入。codes.tools.video_utils 会 import codes.logger，
# 而 loguru 在打包后的窗口程序里（sys.stderr 为 None）会在 import 时抛错，
# 所以界面进程启动时不能碰它。

# 分段目录名与文件名规则（与 codes/pipeline/clip_video.py 的 clip_segments 保持一致）
SEGMENTS_DIR_NAME = "segments"
SEGMENT_GLOB = "segment_*.mp4"
_SEGMENT_NAME_RE = re.compile(r"_s(?P<start>[0-9.]+)-(?P<end>[0-9.]+)\.mp4$")


def segments_dir(work: Path) -> Path:
    """任务工作目录下的分段目录。"""
    return Path(work) / SEGMENTS_DIR_NAME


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


def merge_segment_files(paths: list[Path], out_path: Path) -> Path:
    """把分段按顺序无损拼成成片（concat demuxer + -c copy）。

    分段都是从同一个源视频按相同编码参数切出来的，所以可以直接 copy 拼接。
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

    temp_out = out_path.with_name(out_path.stem + ".tmp.mp4")
    list_file = out_path.with_name(out_path.stem + ".concat.txt")
    try:
        list_file.write_text(
            "".join(f"file '{p.resolve().as_posix()}'\n" for p in paths),
            encoding="utf-8",
        )
        cmd = [
            ffmpeg_path, "-y", "-f", "concat", "-safe", "0",
            "-i", str(list_file), "-c", "copy", str(temp_out),
        ]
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
        for leftover in (temp_out, list_file):
            try:
                leftover.unlink()
            except OSError:
                pass
    return out_path
