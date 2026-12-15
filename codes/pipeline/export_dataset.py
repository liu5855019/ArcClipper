# codes/pipeline/export_dataset.py
# 为训练数据导出裁剪图：按 ROI 找人结果导出全部运动员，或按动作分类结果分文件夹导出。
# 裁剪范围与动作分类推理保持一致：bbox 四周各扩 20%（整体 1.4 倍）。

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2

# 与 classify_action.PAD_RATIO 保持一致；单独放这里避免界面线程导入 ultralytics。
PAD_RATIO = 0.2
JPEG_QUALITY = 95

Progress = Callable[[int, int], None]


def new_export_dir(work: str | Path, prefix: str) -> Path:
    """在任务目录 exports 下新建 roi_时间戳 / action_时间戳 文件夹。"""
    work = Path(work)
    base = work / "exports"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = base / f"{prefix}_{stamp}"
    index = 2
    while candidate.exists():
        candidate = base / f"{prefix}_{stamp}_{index}"
        index += 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def _load_frames(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"读取失败：{path}\n{exc}") from exc
    if not isinstance(data, list):
        raise TypeError(f"文件格式不正确：{path}")
    return [item for item in data if isinstance(item, dict)]


def _frame_no(record: dict, fallback: int) -> int:
    try:
        return int(record.get("frame_index"))
    except (TypeError, ValueError):
        return fallback


def _person_id(person: dict, index: int) -> int:
    try:
        return int(person.get("track_id", index))
    except (TypeError, ValueError):
        return index


def _crop_person(img, bbox) -> object | None:
    if not bbox or len(bbox) < 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    except (TypeError, ValueError):
        return None
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * PAD_RATIO, bh * PAD_RATIO
    nx1 = max(int(x1 - px), 0)
    ny1 = max(int(y1 - py), 0)
    nx2 = min(int(x2 + px), w - 1)
    ny2 = min(int(y2 + py), h - 1)
    if nx2 < nx1 or ny2 < ny1:
        return None
    crop = img[ny1:ny2 + 1, nx1:nx2 + 1]
    return crop if crop.size else None


def _image_for_frame(cache: dict[str, object | None], image_path: str):
    if image_path not in cache:
        cache[image_path] = cv2.imread(image_path) if image_path else None
    return cache[image_path]


def _safe_dir_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return cleaned or "unknown"


def export_roi_crops(
    work: str | Path,
    stem: str,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """读取选区找人结果，把每帧每名运动员裁剪成独立 JPG，返回统计信息。"""
    work = Path(work)
    source = work / f"{stem}_2_roi_players.json"
    if not source.is_file():
        raise RuntimeError("还没有选区找人结果，先完成「选区找人」阶段。")
    frames = _load_frames(source)
    out_dir = new_export_dir(work, "roi")

    total = sum(len(frame.get("people") or []) for frame in frames)
    processed = 0
    saved = 0
    skipped_no_image = 0
    skipped_bad_box = 0
    cache: dict[str, object | None] = {}

    for index, frame in enumerate(frames):
        if cancelled is not None and cancelled():
            return {"mode": "roi", "out_dir": out_dir, "saved": saved, "total": total, "cancelled": True}
        people = frame.get("people") or []
        image_path = str(frame.get("image_path") or "")
        img = _image_for_frame(cache, image_path)
        cache.clear()
        frame_no = _frame_no(frame, index)
        for person_index, person in enumerate(people):
            if img is None:
                skipped_no_image += 1
            else:
                crop = _crop_person(img, person.get("bbox"))
                if crop is None:
                    skipped_bad_box += 1
                else:
                    pid = _person_id(person, person_index)
                    target = out_dir / f"{frame_no:06d}_p{pid}.jpg"
                    if cv2.imwrite(str(target), crop, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]):
                        saved += 1
                    else:
                        skipped_bad_box += 1
            processed += 1
            if progress is not None:
                progress(processed, total)

    return {
        "mode": "roi",
        "out_dir": out_dir,
        "saved": saved,
        "total": total,
        "skipped_no_image": skipped_no_image,
        "skipped_bad_box": skipped_bad_box,
        "cancelled": False,
    }


def export_action_crops(
    work: str | Path,
    stem: str,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """读取动作分类结果，把每帧每名运动员裁剪后按动作英文类别放入子文件夹。"""
    work = Path(work)
    source = work / f"{stem}_3_classify_action.json"
    if not source.is_file():
        raise RuntimeError("还没有动作分类结果，先完成「动作分类」阶段。")
    frames = _load_frames(source)
    out_dir = new_export_dir(work, "action")

    total = sum(len(frame.get("people") or []) for frame in frames)
    processed = 0
    saved = 0
    skipped_action = 0
    skipped_no_image = 0
    skipped_bad_box = 0
    cache: dict[str, object | None] = {}

    for index, frame in enumerate(frames):
        if cancelled is not None and cancelled():
            return {"mode": "action", "out_dir": out_dir, "saved": saved, "total": total, "cancelled": True}
        people = frame.get("people") or []
        image_path = str(frame.get("image_path") or "")
        img = _image_for_frame(cache, image_path)
        cache.clear()
        frame_no = _frame_no(frame, index)
        for person_index, person in enumerate(people):
            action = person.get("action")
            if not action:
                skipped_action += 1
            elif img is None:
                skipped_no_image += 1
            else:
                crop = _crop_person(img, person.get("bbox"))
                if crop is None:
                    skipped_bad_box += 1
                else:
                    target_dir = out_dir / _safe_dir_name(str(action))
                    target_dir.mkdir(parents=True, exist_ok=True)
                    pid = _person_id(person, person_index)
                    target = target_dir / f"{frame_no:06d}_p{pid}.jpg"
                    if cv2.imwrite(str(target), crop, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]):
                        saved += 1
                    else:
                        skipped_bad_box += 1
            processed += 1
            if progress is not None:
                progress(processed, total)

    return {
        "mode": "action",
        "out_dir": out_dir,
        "saved": saved,
        "total": total,
        "skipped_action": skipped_action,
        "skipped_no_image": skipped_no_image,
        "skipped_bad_box": skipped_bad_box,
        "cancelled": False,
    }
