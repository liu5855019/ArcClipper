# codes/pipeline/dataset_records.py
# 数据集编辑/浏览窗口的数据准备：按文件名同步 labels.json 与磁盘图片，
# 清理已从磁盘删除的记录（移到 _duplicates 的文件仍视为存在）。
# 预测结果从任务的动作分类结果补回。纯数据逻辑，不依赖 Qt。
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from .export_dataset import (
    ACTIONS,
    DUPLICATES_DIR,
    IMAGE_SUFFIXES,
    LABELS_NAME,
    TODO_DIR,
    has_prediction,
    label_filename,
    load_labels_state,
    save_labels,
)

_ACTION_JSON_SUFFIX = "_3_classify_action.json"


def record_from_filename(name: str) -> dict:
    """labels.json 缺失时，根据导出文件名补一条待分类记录。"""
    name = label_filename(name)
    record: dict = {"file": name, "action": None, "action_conf": None}
    parts = Path(name).stem.rsplit("_", 2)
    if (
        len(parts) == 3
        and parts[1].isdigit()
        and parts[2].startswith("p")
        and parts[2][1:].isdigit()
    ):
        record["frame_index"] = int(parts[1])
        record["pn"] = parts[2]
    return record


def image_files(folder: Path) -> list[Path]:
    """按文件名排序列出目录下的图片；目录不存在时返回空列表。"""
    try:
        return sorted(
            path
            for path in Path(folder).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    except OSError:
        return []


def ensure_action_folders(export_dir: str | Path) -> None:
    """把五个动作文件夹建好，归类时直接往里放。失败时抛 OSError。"""
    folder = Path(export_dir)
    for action in ACTIONS:
        (folder / action).mkdir(parents=True, exist_ok=True)


def _dataset_image_names(export_dir: Path) -> set[str]:
    """扫描数据集所有目录（含根目录、动作文件夹、todo、_duplicates）的图片文件名。"""
    names: set[str] = set()
    if not export_dir.is_dir():
        return names
    for _dirpath, _dirnames, filenames in os.walk(export_dir):
        for filename in filenames:
            if Path(filename).suffix.lower() in IMAGE_SUFFIXES:
                names.add(filename)
    return names


def _prepare_labels(export_dir: Path) -> tuple[list[dict], bool]:
    """规范化 labels 并移除磁盘上已不存在的图片记录，返回 (记录, 是否需写回)。"""
    labels, dirty = load_labels_state(export_dir)
    existing = _dataset_image_names(export_dir)
    kept = [
        record
        for record in labels
        if label_filename(record.get("file")) in existing
    ]
    if len(kept) != len(labels):
        dirty = True
    return kept, dirty


def _action_json_for_dataset(export_dir: Path) -> Path | None:
    """查找数据集所属任务目录下的动作分类结果，找不到返回 None。"""
    name = export_dir.name.removesuffix("_dataset")
    work = export_dir.parent.parent / name
    if not work.is_dir():
        return None
    direct = work / f"{name}{_ACTION_JSON_SUFFIX}"
    if direct.is_file():
        return direct
    candidates = sorted(work.glob(f"*{_ACTION_JSON_SUFFIX}"))
    return candidates[-1] if candidates else None


@lru_cache(maxsize=4)
def _read_action_predictions(
    path_text: str,
    mtime_ns: int,
) -> dict[tuple[int, int], tuple[str, float]]:
    """读取动作分类结果，映射 (frame_index, track_id) -> (action, action_conf)。"""
    try:
        data = json.loads(Path(path_text).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, list):
        return {}
    predictions: dict[tuple[int, int], tuple[str, float]] = {}
    for fallback_index, frame in enumerate(data):
        if not isinstance(frame, dict):
            continue
        try:
            frame_no = int(frame.get("frame_index"))
        except (TypeError, ValueError):
            frame_no = fallback_index
        for person_index, person in enumerate(frame.get("people") or []):
            if not isinstance(person, dict):
                continue
            try:
                pid = int(person.get("track_id", person_index))
            except (TypeError, ValueError):
                pid = person_index
            action = person.get("action")
            conf = person.get("action_conf")
            if not isinstance(action, str) or action not in ACTIONS:
                continue
            if not isinstance(conf, (int, float)) or isinstance(conf, bool):
                continue
            predictions[(frame_no, pid)] = (action, conf)
    return predictions


def _load_action_predictions(
    export_dir: Path,
) -> dict[tuple[int, int], tuple[str, float]]:
    path = _action_json_for_dataset(export_dir)
    if path is None:
        return {}
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return {}
    return _read_action_predictions(str(path), mtime_ns)


def _prediction_key(name: str) -> tuple[int, int] | None:
    info = record_from_filename(name)
    frame = info.get("frame_index")
    pn = str(info.get("pn") or "")
    if not isinstance(frame, int) or not pn.startswith("p"):
        return None
    try:
        return frame, int(pn[1:])
    except ValueError:
        return None


def _build_pending(
    export_dir: Path,
    paths: list[Path],
    labels: list[dict],
) -> list[dict]:
    """生成本次待浏览记录；缺预测时从动作分类结果补回，不覆盖已有预测。"""
    by_name: dict[str, dict] = {
        label_filename(record.get("file")): record for record in labels
    }
    predictions: dict[tuple[int, int], tuple[str, float]] | None = None
    pending: list[dict] = []
    for path in paths:
        name = path.name
        record = by_name.get(name)
        is_new = record is None
        if is_new:
            record = record_from_filename(name)
        if not has_prediction(record):
            if predictions is None:
                predictions = _load_action_predictions(export_dir)
            key = _prediction_key(name)
            prediction = predictions.get(key) if key is not None else None
            if prediction is not None:
                record["action"], record["action_conf"] = prediction
                if is_new:
                    labels.append(record)
                    by_name[name] = record
        pending.append(record)
    return pending


def _images_excluding_duplicates(export_dir: Path) -> list[Path]:
    """列出数据集内除 _duplicates 外的所有图片，按目录和文件名排序。"""
    images: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(export_dir):
        dirnames[:] = sorted(
            name for name in dirnames if name != DUPLICATES_DIR
        )
        for filename in sorted(filenames):
            if Path(filename).suffix.lower() in IMAGE_SUFFIXES:
                images.append(Path(dirpath) / filename)
    return images


def regenerate_labels_from_action(export_dir: str | Path) -> bool:
    """labels.json 不存在且还有未分类照片时，按动作分类结果重建 labels.json。

    未分类照片指根目录或 todo/ 里的图片；只有匹配到动作分类预测的图片才写入
    记录（不含 _duplicates），找不到动作分类结果时不生成。返回是否已生成。
    """
    folder = Path(export_dir)
    if (folder / LABELS_NAME).is_file():
        return False
    if not (image_files(folder) or image_files(folder / TODO_DIR)):
        return False
    if _action_json_for_dataset(folder) is None:
        return False
    predictions = _load_action_predictions(folder)
    if not predictions:
        return False

    records: list[dict] = []
    seen: set[str] = set()
    for path in _images_excluding_duplicates(folder):
        if path.name in seen:
            continue
        key = _prediction_key(path.name)
        if key is None or key not in predictions:
            continue
        action, conf = predictions[key]
        record = record_from_filename(path.name)
        record["action"] = action
        record["action_conf"] = conf
        records.append(record)
        seen.add(path.name)
    if not records:
        return False
    save_labels(folder, records)
    return True


def load_root_records(export_dir: str | Path) -> tuple[list[dict], list[dict], bool]:
    """读取根目录待确认图片。

    返回 (labels 记录, 根目录待编辑记录, 是否需要写回 labels.json)。
    打开时会扫描数据集各目录（含 _duplicates），清理找不到文件的旧记录；
    缺失 labels.json 记录时按文件名补齐并从动作分类结果补回预测。
    """
    folder = Path(export_dir)
    labels, dirty = _prepare_labels(folder)
    pending = _build_pending(folder, image_files(folder), labels)
    return labels, pending, dirty


def load_action_records_state(
    export_dir: str | Path,
    action: str,
) -> tuple[list[dict], list[dict], bool]:
    """读取某个动作文件夹下的图片记录，返回 (labels 记录, 待浏览记录, 是否需写回)。

    labels.json 只按文件名记录预测结果，文件所在分类以磁盘文件夹为准。
    """
    folder = Path(export_dir)
    labels, dirty = _prepare_labels(folder)
    pending = _build_pending(folder, image_files(folder / action), labels)
    return labels, pending, dirty


def load_action_records(
    export_dir: str | Path,
    action: str,
) -> tuple[list[dict], list[dict]]:
    """读取某个动作文件夹下的图片记录，缺失 labels 记录时按文件名补齐。

    第二个返回值是该分类下按文件名排序的待浏览记录。
    """
    labels, pending, _dirty = load_action_records_state(export_dir, action)
    return labels, pending
