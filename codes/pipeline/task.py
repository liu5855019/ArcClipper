# codes/pipeline/task.py
# 每个视频任务一份 task.json：视频信息、选区、配置、状态和结果。
# 纯数据模块，不 import torch / cv2，界面和 worker 都可以安全使用。
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import TASK_NAME, PipelineConfig

TASK_VERSION = 3

STATUS_PENDING = "待处理"
STATUS_RUNNING = "运行中"
STATUS_DONE = "已完成"
STATUS_FAILED = "失败"
STATUS_CANCELLED = "已取消"

# 程序退出后这些状态不可能继续，历史列表里统一显示为“已取消”。
_ACTIVE_STATUSES = {STATUS_PENDING, STATUS_RUNNING}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _config_payload(cfg_dict: dict) -> dict:
    """task.json 里的 config 不重复存可派生 / 全局设置：选区和模型路径都不存。"""
    if not isinstance(cfg_dict, dict):
        return {}
    config = dict(cfg_dict)
    # roi 只保留顶层 "roi" 一份；模型路径由设置页全局管理，不再逐任务保存。
    for key in ("roi", "detect_model", "action_model", "save_segments"):
        config.pop(key, None)
    return config


def _clean_stages(stages) -> list[dict]:
    """阶段表只落盘运行状态：label 由 STAGE_SPECS 提供，不再重复存。"""
    if not isinstance(stages, list):
        return []
    cleaned: list[dict] = []
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        cleaned.append({
            "key": str(stage.get("key", "")),
            "status": str(stage.get("status") or "等待中"),
            "elapsed": stage.get("elapsed"),
            "message": str(stage.get("message") or ""),
        })
    return cleaned


def _task_payload(task: dict, *, refresh_updated: bool = False) -> dict:
    """task.json 实际落盘的内容：去掉运行时和可派生的字段。"""
    payload = dict(task)
    if refresh_updated:
        payload["updated_at"] = _now()
    payload["version"] = TASK_VERSION
    # stage/progress 只服务界面实时显示，不写进任务文件。
    payload.pop("stage", None)
    payload.pop("progress", None)
    payload["config"] = _config_payload(payload.get("config") or {})
    payload["roi_frame"] = normalize_roi_frame(payload.get("roi_frame"))
    payload["stages"] = _clean_stages(payload.get("stages"))
    result = payload.get("result")
    if isinstance(result, dict):
        # work_dir 就是任务目录；segments 以磁盘为准，避免存一份会过期的列表。
        payload["result"] = {
            key: value for key, value in result.items()
            if key not in ("work_dir", "segments")
        }
    elif result is not None:
        payload["result"] = None
    return payload


def make_task(
    video_path: str | Path,
    info: dict | None,
    roi: list,
    cfg: PipelineConfig,
    *,
    roi_frame: dict | None = None,
) -> dict:
    """构造一份新任务。roi 为归一化坐标 [[x, y], ...]，4~6 个点。

    roi_frame 记录用户挑选取区时用的那一帧：{"seconds": 12.3}，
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
        "config": _config_payload(cfg.to_dict()),
        "status": STATUS_PENDING,
        "stages": [],
        "result": None,
        "error": None,
    }


def normalize_roi_frame(frame: dict | None) -> dict:
    """把选区帧统一成 {"seconds": float}；缺字段时给 0。"""
    if not isinstance(frame, dict):
        return {"seconds": 0.0}
    try:
        seconds = float(frame.get("seconds") or 0.0)
    except (TypeError, ValueError):
        seconds = 0.0
    return {"seconds": round(max(seconds, 0.0), 3)}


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
    """读取 <work_dir>/task.json；不存在或损坏时返回 None。

    旧格式（config 里带 roi、版本号较旧）读取时就地迁移，不刷新 updated_at。
    """
    path = Path(work_dir) / TASK_NAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    legacy_roi = isinstance(data.get("config"), dict) and "roi" in data["config"]
    needs_rewrite = legacy_roi or data.get("version") != TASK_VERSION
    task = normalize_task(data, as_history=as_history)
    if needs_rewrite:
        try:
            _rewrite_task_file(path, task)
        except OSError:
            pass
    return task


def _rewrite_task_file(path: Path, task: dict) -> None:
    """原子重写 task.json（迁移旧格式用），不刷新 updated_at。"""
    payload = _task_payload(task)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def normalize_task(data: dict, *, as_history: bool = False) -> dict:
    data = dict(data)
    data["version"] = TASK_VERSION
    data.setdefault("created_at", "")
    data.setdefault("updated_at", data.get("created_at") or "")
    data.setdefault("video", {})
    data.setdefault("config", {})
    # 旧任务 config 里也存了一份 roi：统一以顶层 roi 为准，config 里删掉。
    config = data.get("config")
    config = dict(config) if isinstance(config, dict) else {}
    legacy_roi = config.pop("roi", None)
    if not data.get("roi") and legacy_roi:
        data["roi"] = legacy_roi
    # 模型路径改由设置页全局管理，旧任务里的副本不再保留；分段文件始终保留。
    config.pop("detect_model", None)
    config.pop("action_model", None)
    config.pop("save_segments", None)
    data["config"] = config
    data.setdefault("roi", [])
    data["roi_frame"] = normalize_roi_frame(data.get("roi_frame"))
    data.setdefault("status", STATUS_PENDING)
    # stage/progress 是旧版本遗留的运行时字段，读取时清掉。
    data.pop("stage", None)
    data.pop("progress", None)
    data.setdefault("result", None)
    data.setdefault("error", None)
    # 旧数据里可能还留着「已中断」，统一按「已取消」处理。
    if data.get("status") == "已中断":
        data["status"] = STATUS_CANCELLED
    if as_history and data.get("status") in _ACTIVE_STATUSES:
        data["status"] = STATUS_CANCELLED
    stages = _clean_stages(data.get("stages"))
    for stage in stages:
        # 进程已经不在了，残留的“运行中”以及旧的“已中断”都归为“已取消”。
        if stage.get("status") == "已中断" or (
            as_history and stage.get("status") == "运行中"
        ):
            stage["status"] = "已取消"
    data["stages"] = stages
    result = data.get("result")
    if isinstance(result, dict):
        data["result"] = {
            key: value for key, value in result.items()
            if key not in ("work_dir", "segments")
        }
    elif result is not None:
        data["result"] = None
    return data


def save_task(work_dir: str | Path, task: dict) -> Path:
    """原子写入 task.json，并刷新 updated_at。返回文件路径。"""
    folder = Path(work_dir)
    path = folder / TASK_NAME
    payload = _task_payload(task, refresh_updated=True)
    # 内存里的任务也同步成落盘后的样子，避免后续保存又带出 config.roi 等字段。
    task["config"] = payload["config"]
    task["roi_frame"] = payload["roi_frame"]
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
