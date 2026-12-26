# codes/pipeline/export_dataset.py
# 为训练数据导出裁剪图：直接读取动作分类结果，按运动项目导出到
# {output}/tt_datasets/{视频名}_dataset（乒乓球）或 {output}/dmt_datasets/{视频名}_dataset（羽毛球）。
# 裁剪范围与动作分类推理保持一致：bbox 左右各扩 20%、上下各扩 10%。

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .task import (
    DEFAULT_SPORT,
    SPORT_BADMINTON,
    SPORT_TABLE_TENNIS,
    normalize_sport,
)

# 与 classify_action 的 PAD_X_RATIO / PAD_Y_RATIO 保持一致；单独放这里避免界面线程导入 ultralytics。
PAD_X_RATIO = 0.2
PAD_Y_RATIO = 0.1
JPEG_QUALITY = 95
LABELS_NAME = "labels.json"
# 去重时重复图的存放目录（相对数据集根目录），保留原文件方便反悔。
DUPLICATES_DIR = "_duplicates"
# 旧版本把未分类图片放在 todo/ 文件夹；汇总里单独显示，不计入动作分类合计与比例。
TODO_DIR = "todo"
TODO_ZH = "未分类"
# 感知哈希汉明距离阈值：0 只去几乎相同的图，5 能去掉同一人连续帧的近似裁剪。
DEDUPE_THRESHOLD = 5

# 导出方式：direct 全部放根目录待编辑；predicted 按预测动作直接归档；
# confident 可信度大于阈值的按预测动作归档，其余留在根目录待编辑。
EXPORT_MODES = ("direct", "predicted", "confident")
CONFIDENCE_THRESHOLD = 0.9

Progress = Callable[[int, int], None]

# 编辑界面固定的动作类别，other 用于人工归到无法判断的图片。
ACTIONS = ("fire_ball", "play_ball", "pre_play_ball", "standup", "other")
ACTION_ZH = {
    "fire_ball": "发球",
    "play_ball": "打球",
    "pre_play_ball": "准备打球",
    "standup": "站立",
    "other": "其他",
}

# 推荐样本比例（见 docs/action-labeling-rules.md），编辑完成后用来检查分布。
# 原 pick_ball 已并入 standup。
RECOMMENDED_RATIOS = {
    "fire_ball": 0.14,
    "play_ball": 0.25,
    "pre_play_ball": 0.19,
    "standup": 0.25,
    "other": 0.17,
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def action_label(action: str) -> str:
    """分类显示名：动作用「中文（action）」，todo 用「未分类（todo）」。"""
    if action == TODO_DIR:
        return f"{TODO_ZH}（{TODO_DIR}）"
    return f"{ACTION_ZH.get(action, action)}（{action}）"


def todo_image_count(export_dir: str | Path) -> int:
    """统计数据集目录下 todo/ 里的未分类图片数量。"""
    folder = Path(export_dir) / TODO_DIR
    try:
        return sum(
            1
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    except OSError:
        return 0


def dataset_counts(export_dir: str | Path) -> dict[str, int]:
    """按动作文件夹统计图片数量；没建文件夹的动作记为 0。"""
    export_dir = Path(export_dir)
    counts: dict[str, int] = {}
    for action in ACTIONS:
        folder = export_dir / _safe_dir_name(action)
        if not folder.is_dir():
            counts[action] = 0
            continue
        counts[action] = sum(
            1
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    return counts


def _dhash(path: Path) -> bytes | None:
    """64 位差值感知哈希；读不到图片时返回 None。"""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return np.packbits(diff.ravel()).tobytes()


def _hamming(a: bytes, b: bytes) -> int:
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


def find_duplicate_groups(
    export_dir: str | Path,
    action: str,
    threshold: int = DEDUPE_THRESHOLD,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[list[str]]:
    """找出指定分类里的近似重复图，只计算、不改动任何文件。

    返回重复组列表，每组第一张是建议保留的代表（文件名最靠前），其余是相似图；
    没有重复的图片不返回。
    """
    export_dir = Path(export_dir)
    folder = export_dir / _safe_dir_name(action)
    files = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ) if folder.is_dir() else []
    total = len(files)
    entries: list[tuple[bytes, list[str]]] = []
    for index, path in enumerate(files, start=1):
        if cancelled is not None and cancelled():
            break
        digest = _dhash(path)
        if digest is not None:
            for other_digest, names in entries:
                if _hamming(digest, other_digest) <= threshold:
                    names.append(path.name)
                    break
            else:
                entries.append((digest, [path.name]))
        if progress is not None:
            progress(index, total)
    return [names for _, names in entries if len(names) > 1]


def move_to_duplicates(
    export_dir: str | Path,
    action: str,
    filenames: list[str],
) -> int:
    """把用户选中的图片移到 <数据集>/_duplicates/<分类>/，并同步 labels.json（若存在）。"""
    export_dir = Path(export_dir)
    folder = export_dir / _safe_dir_name(action)
    target_dir = export_dir / DUPLICATES_DIR / _safe_dir_name(action)
    has_labels = (export_dir / LABELS_NAME).is_file()
    labels = load_labels(export_dir) if has_labels else []
    moved = 0
    for name in filenames:
        source = folder / name
        if not source.is_file():
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / name
        index = 2
        while target.exists():
            target = target_dir / f"{source.stem}_{index}{source.suffix}"
            index += 1
        source.replace(target)
        moved += 1
        relative = f"{_safe_dir_name(action)}/{name}"
        labels = [
            record for record in labels
            if str(record.get("file") or "") not in (relative, name)
        ]
    if moved and has_labels:
        save_labels(export_dir, labels)
    return moved


class _Cancelled(Exception):
    pass


# 导出根目录按运动项目分开：乒乓球 -> tt_datasets，羽毛球 -> dmt_datasets。
DATASET_DIR_NAMES = {
    SPORT_TABLE_TENNIS: "tt_datasets",
    SPORT_BADMINTON: "dmt_datasets",
}
# 旧版本统一导出到 datasets；扫描训练数据集时继续兼容已存在的旧目录。
LEGACY_DATASET_DIR_NAME = "datasets"


def dataset_export_roots(output_root: str | Path) -> list[Path]:
    """两个导出根目录：tt_datasets（乒乓球）、dmt_datasets（羽毛球）。"""
    root = Path(output_root)
    return [
        root / DATASET_DIR_NAMES[SPORT_TABLE_TENNIS],
        root / DATASET_DIR_NAMES[SPORT_BADMINTON],
    ]


def dataset_root(output_root: str | Path, sport: str = DEFAULT_SPORT) -> Path:
    """按运动项目取导出根目录。"""
    return Path(output_root) / DATASET_DIR_NAMES[normalize_sport(sport)]


def dataset_dir(
    output_root: str | Path,
    name: str,
    sport: str = DEFAULT_SPORT,
) -> Path:
    """数据集导出目录：{output}/tt_datasets 或 dmt_datasets 下的 {视频名}_dataset。"""
    return dataset_root(output_root, sport) / f"{_safe_dir_name(name)}_dataset"


def players_export_dir(
    output_root: str | Path,
    name: str,
    sport: str = DEFAULT_SPORT,
) -> Path | None:
    """返回当前运动项目下已存在的数据集目录；旧版 datasets 目录也会兼容。

    labels.json 只用于辅助显示分类和置信度，不作为数据集存在的必要条件。
    """
    out_dir = dataset_dir(output_root, name, sport)
    if out_dir.is_dir():
        return out_dir
    legacy = Path(output_root) / LEGACY_DATASET_DIR_NAME / f"{_safe_dir_name(name)}_dataset"
    if legacy.is_dir():
        return legacy
    return None


def _cleanup_export_dir(out_dir: Path) -> None:
    shutil.rmtree(out_dir, ignore_errors=True)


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
    px, py = bw * PAD_X_RATIO, bh * PAD_Y_RATIO
    nx1 = max(int(x1 - px), 0)
    ny1 = max(int(y1 - py), 0)
    nx2 = min(int(x2 + px), w - 1)
    ny2 = min(int(y2 + py), h - 1)
    if nx2 < nx1 or ny2 < ny1:
        return None
    crop = img[ny1:ny2 + 1, nx1:nx2 + 1]
    return crop if crop.size else None


def _safe_dir_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return cleaned or "unknown"


def export_players(
    action_source: str | Path,
    out_dir: str | Path,
    stem: str,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
    mode: str = "direct",
    min_conf: float = CONFIDENCE_THRESHOLD,
) -> dict:
    """从动作分类结果导出每帧每名运动员的裁剪图和 labels.json 到数据集目录。

    mode="direct" 全部放在数据集根目录待编辑；"predicted" 按预测动作放进
    对应动作文件夹，无法识别预测的留在根目录；"confident" 只把可信度大于
    min_conf 且预测动作有效的图片放进对应动作文件夹，其余留在根目录待编辑。
    """
    if mode not in EXPORT_MODES:
        raise ValueError(f"未知导出模式：{mode}")
    action_source = Path(action_source)
    out_dir = Path(out_dir)
    if not action_source.is_file():
        raise RuntimeError("还没有动作分类结果，先完成「动作分类」阶段。")
    if out_dir.exists():
        raise RuntimeError(f"{out_dir} 文件夹已存在，只能导出一次。")

    frames = _load_frames(action_source)
    total = sum(len(frame.get("people") or []) for frame in frames)
    if total <= 0:
        raise RuntimeError("动作分类结果里没有运动员，无法导出。")

    out_dir.mkdir(parents=True, exist_ok=True)
    labels: list[dict] = []
    processed = 0
    filed = 0
    skipped_no_image = 0
    skipped_bad_box = 0
    skipped_write = 0

    # 取消/失败时只清掉本次新建的视频目录，保留其它视频的结果
    # （out_dir 创建前已确认不存在，所以这里删除是安全的）。
    try:
        for index, frame in enumerate(frames):
            if cancelled is not None and cancelled():
                raise _Cancelled
            people = frame.get("people") or []
            image_path = str(frame.get("image_path") or "")
            img = cv2.imread(image_path) if image_path else None
            frame_no = _frame_no(frame, index)
            for person_index, person in enumerate(people):
                if cancelled is not None and cancelled():
                    raise _Cancelled
                action = person.get("action")
                action_known = isinstance(action, str) and action in ACTIONS
                conf = person.get("action_conf")
                pid = _person_id(person, person_index)
                if img is None:
                    skipped_no_image += 1
                else:
                    crop = _crop_person(img, person.get("bbox"))
                    if crop is None:
                        skipped_bad_box += 1
                    else:
                        filename = f"{stem}_{frame_no:06d}_p{pid}.jpg"
                        auto_file = action_known and mode != "direct"
                        if mode == "confident":
                            auto_file = auto_file and (
                                not isinstance(conf, bool)
                                and isinstance(conf, (int, float))
                                and float(conf) > min_conf
                            )
                        folder = _safe_dir_name(action) if auto_file else ""
                        target = out_dir / folder / filename if folder else out_dir / filename
                        if folder:
                            target.parent.mkdir(parents=True, exist_ok=True)
                        file_rel = f"{folder}/{filename}" if folder else filename
                        if cv2.imwrite(
                            str(target), crop,
                            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
                        ):
                            labels.append({
                                "file": file_rel,
                                "frame_index": frame_no,
                                "pn": f"p{pid}",
                                "action": action,
                                "action_conf": conf,
                            })
                            if folder:
                                filed += 1
                        else:
                            skipped_write += 1
                processed += 1
                if progress is not None:
                    progress(processed, total)

        if not labels:
            raise RuntimeError("没有成功导出任何图片，请检查抽帧结果是否还在。")
        save_labels(out_dir, labels)
    except _Cancelled:
        _cleanup_export_dir(out_dir)
        return {"cancelled": True, "saved": len(labels), "total": total}
    except BaseException:
        _cleanup_export_dir(out_dir)
        raise

    return {
        "cancelled": False,
        "out_dir": out_dir,
        "saved": len(labels),
        "total": total,
        "mode": mode,
        "filed": filed,
        "skipped_no_image": skipped_no_image,
        "skipped_bad_box": skipped_bad_box,
        "skipped_write": skipped_write,
    }


def load_labels(export_dir: str | Path) -> list[dict]:
    path = Path(export_dir) / LABELS_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict) and item.get("file")]


def save_labels(export_dir: str | Path, labels: list[dict]) -> Path:
    export_dir = Path(export_dir)
    path = export_dir / LABELS_NAME
    temp = export_dir / f"{LABELS_NAME}.tmp"
    temp.write_text(
        json.dumps(labels, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)
    return path


def move_label(
    export_dir: str | Path,
    record: dict,
    action: str,
    clear_conf: bool = True,
) -> dict:
    """把一张图片移动到动作文件夹，并同步更新 labels 记录。"""
    export_dir = Path(export_dir)
    source = export_dir / str(record.get("file") or "")
    if not source.is_file():
        raise FileNotFoundError(f"图片不存在：{source}")
    target_dir = export_dir / _safe_dir_name(action)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / source.name
    index = 2
    while target.exists():
        target = target_dir / f"{source.stem}_{index}{source.suffix}"
        index += 1
    source.replace(target)
    record["file"] = target.relative_to(export_dir).as_posix()
    record["action"] = action
    if clear_conf:
        record["action_conf"] = None
    return record


def delete_label(export_dir: str | Path, record: dict) -> None:
    """永久删除一张导出图片。"""
    path = Path(export_dir) / str(record.get("file") or "")
    try:
        path.unlink()
    except FileNotFoundError:
        pass
