# codes/pipeline/task.py
# 每个视频任务一份 task.json：视频信息、选区、配置、状态和结果。
# 纯数据模块，不 import torch / cv2，界面和 worker 都可以安全使用。
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import TASK_NAME, PipelineConfig

TASK_VERSION = 1

STATUS_PENDING = "待处理"
STATUS_RUNNING = "运行中"
STATUS_DONE = "已完成"
STATUS_FAILED = "失败"
STATUS_CANCELLED = "已取消"

# 程序退出后这些状态不可能继续，历史列表里统一显示为“已取消”。
_ACTIVE_STATUSES = {STATUS_PENDING, STATUS_RUNNING}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def make_task(
    video_path: str | Path,
    info: dict | None,
    roi: list,
    cfg: PipelineConfig,
    *,
    roi_frame: dict | None = None,
) -> dict:
    """构造一份新任务。roi 为归一化坐标 [[x, y], ...]，4~6 个点。

    roi_frame 记录用户挑选取区时用的那一帧：{"seconds": 12.3, "index": 369}，
    下次编辑这个任务时直接回到同一帧。
    """
    video = Path(video_path)
    return {
        "version": TASK_VERSION,
        "created_at": _now(),
        "updated_at": _now(),
        "video": {
            "path": str(video),
            "name": video.name,
            "duration": (info or {}).get("duration"),
            "fps": (info or {}).get("fps"),
            "width": (info or {}).get("width"),
            "height": (info or {}).get("height"),
            "size_mb": (info or {}).get("size_mb"),
        },
        "roi": [[float(x), float(y)] for x, y in roi],
        "roi_frame": normalize_roi_frame(roi_frame),
        "config": cfg.to_dict(),
        "status": STATUS_PENDING,
        "stage": "",
        "stages": [],
        "result": None,
        "error": None,
    }


def normalize_roi_frame(frame: dict | None) -> dict:
    """把选区帧统一成 {"seconds": float, "index": int}；缺字段时给 0。"""
    if not isinstance(frame, dict):
        return {"seconds": 0.0, "index": 0}
    try:
        seconds = float(frame.get("seconds") or 0.0)
    except (TypeError, ValueError):
        seconds = 0.0
    try:
        index = int(frame.get("index") or 0)
    except (TypeError, ValueError):
        index = 0
    return {"seconds": round(max(seconds, 0.0), 3), "index": max(index, 0)}


def roi_frame_seconds(task: dict) -> float:
    """任务里记录的选区帧时间点（秒）；老任务没有该字段时返回 0。"""
    frame = task.get("roi_frame")
    if not isinstance(frame, dict):
        return 0.0
    try:
        return max(float(frame.get("seconds") or 0.0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def load_task(work_dir: str | Path, *, as_history: bool = False) -> dict | None:
    """读取 <work_dir>/task.json；不存在或损坏时返回 None。"""
    path = Path(work_dir) / TASK_NAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return normalize_task(data, as_history=as_history)


def normalize_task(data: dict, *, as_history: bool = False) -> dict:
    data = dict(data)
    data.setdefault("version", TASK_VERSION)
    data.setdefault("created_at", "")
    data.setdefault("updated_at", data.get("created_at") or "")
    data.setdefault("video", {})
    data.setdefault("roi", [])
    data["roi_frame"] = normalize_roi_frame(data.get("roi_frame"))
    data.setdefault("config", {})
    data.setdefault("status", STATUS_PENDING)
    data.setdefault("stage", "")
    data.setdefault("stages", [])
    data.setdefault("result", None)
    data.setdefault("error", None)
    # 旧数据里可能还留着「已中断」，统一按「已取消」处理。
    if data.get("status") == "已中断":
        data["status"] = STATUS_CANCELLED
    if as_history and data.get("status") in _ACTIVE_STATUSES:
        data["status"] = STATUS_CANCELLED
    stages = data.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            # 进程已经不在了，残留的“运行中”以及旧的“已中断”都归为“已取消”。
            if stage.get("status") == "已中断" or (
                as_history and stage.get("status") == "运行中"
            ):
                stage["status"] = "已取消"
    return data


def save_task(work_dir: str | Path, task: dict) -> Path:
    """原子写入 task.json，并刷新 updated_at。返回文件路径。"""
    folder = Path(work_dir)
    path = folder / TASK_NAME
    payload = dict(task)
    payload["updated_at"] = _now()
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(TASK_NAME + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    task["updated_at"] = payload["updated_at"]
    return path


def scan_tasks(out_root: str | Path) -> list[tuple[Path, dict]]:
    """扫描输出根目录下一层的任务，按 updated_at 倒序返回 (task.json 路径, 任务)。"""
    root = Path(out_root)
    if not root.is_dir():
        return []
    items: list[tuple[Path, dict]] = []
    for task_path in root.glob("*/task.json"):
        task = load_task(task_path.parent, as_history=True)
        if task is not None:
            items.append((task_path, task))
    items.sort(key=lambda item: str(item[1].get("updated_at", "")), reverse=True)
    return items


def task_video_path(task: dict) -> Path:
    return Path(str((task.get("video") or {}).get("path", "")))
