# video_to_frames.py


import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from codes.tools.video_utils import CREATE_NO_WINDOW, ffmpeg_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _get_video_info(video_path: str) -> tuple[int, float, int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        sys.exit(1)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return total, fps, width, height


def _extract_frames_ffmpeg(
    video_path: str,
    out_dir: Path,
    name: str,
    frame_interval: int,
    width: int,
    height: int,
    expected: int,
    workers: int,
    hwaccel_args: list[str],
) -> tuple[int, int]:
    """用 ffmpeg 解码并按 frame_interval 隔帧保存。

    返回 (实际保存的帧数, ffmpeg 退出码)。
    """
    cmd = [
        ffmpeg_path, "-y", *hwaccel_args,
        "-i", video_path,
        "-vf", f"select=not(mod(n\\,{frame_interval}))",
        "-fps_mode", "vfr",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-an",
        "-",
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8,
                            creationflags=CREATE_NO_WINDOW)
    frame_size = width * height * 3
    saved = 0

    assert proc.stdout is not None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        with tqdm(total=expected, desc="保存帧", unit="帧") as pbar:
            futures = []
            while True:
                raw = proc.stdout.read(frame_size)
                if not raw or len(raw) < frame_size:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                frame_idx = saved * frame_interval
                out_path = out_dir / f"{name}_{frame_idx}.jpg"
                futures.append(pool.submit(cv2.imwrite, str(out_path), frame))
                saved += 1

                if len(futures) >= 20:
                    for f in as_completed(futures):
                        f.result()
                        pbar.update(1)
                    futures.clear()

            for f in as_completed(futures):
                f.result()
                pbar.update(1)

    proc.wait()
    return saved, proc.returncode


def video_to_frames(video_path: str, frame_interval: int = 30, workers: int = 0,
                    out_dir: str | Path | None = None):
    from datetime import datetime
    name = Path(video_path).stem
    if out_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(video_path).parent / name / f"frames_{ts}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total, fps, width, height = _get_video_info(video_path)
    expected = total // frame_interval + 1
    if workers < 1:
        workers = max(1, os.cpu_count() or 4)

    common = dict(
        video_path=video_path,
        out_dir=out_dir,
        name=name,
        frame_interval=frame_interval,
        width=width,
        height=height,
        expected=expected,
        workers=workers,
    )

    # 解码优先级: NVIDIA NVDEC -> Intel QSV -> D3D11VA -> DXVA2 -> CPU
    # 某个硬解不可用时 ffmpeg 会立即失败/退出码非 0，清掉残留后尝试下一个，CPU 兜底。
    decoders: list[tuple[str, list[str]]] = [
        ("cuda", ["-hwaccel", "cuda"]),
        ("qsv", ["-hwaccel", "qsv"]),
        ("d3d11va", ["-hwaccel", "d3d11va"]),
        ("dxva2", ["-hwaccel", "dxva2"]),
        ("cpu", []),
    ]

    saved = 0
    used = "cpu"
    for label, hwaccel_args in decoders:
        saved, returncode = _extract_frames_ffmpeg(**common, hwaccel_args=hwaccel_args)
        # 成功条件: ffmpeg 正常退出且确实产出了帧
        if returncode == 0 and saved > 0:
            used = label
            break
        for p in out_dir.iterdir():
            if p.is_file():
                p.unlink()

    print(f"完成: 解码器={used}, 保存 {saved} 帧到 {out_dir}")
    return out_dir


if __name__ == "__main__":
        # path = str(PROJECT_ROOT / "test" / "lzy" / "VID_20260404_134130.mp4")
    # path = str(PROJECT_ROOT / "test"/"lzy"/"vs_hounuohan_3.mp4")
    path = str(PROJECT_ROOT / "test"/"lzy"/"vs_sunyinuo_1.mp4")
    path = str(PROJECT_ROOT / "test" / "260406_vs_wly_1.mp4")
    path = str(PROJECT_ROOT / "test" / "260406_vs_wly_2.mp4")
    path = str(PROJECT_ROOT / "test" / "vs_sunyinuo_1.mp4")
    

    video_to_frames(path, 15)


