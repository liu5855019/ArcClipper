# codes/pipeline/dataset_records.py
# 数据集编辑窗口的数据准备：同步 labels.json 与磁盘图片，生成待编辑记录列表。
# 纯数据逻辑，不依赖 Qt。
from __future__ import annotations

from pathlib import Path

from .export_dataset import ACTIONS, IMAGE_SUFFIXES, TODO_DIR, load_labels


def record_from_filename(name: str) -> dict:
    """labels.json 缺失时，根据导出文件名补一条待分类记录。"""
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


def load_root_records(export_dir: str | Path) -> tuple[list[dict], list[dict], bool]:
    """读取根目录待确认图片。

    返回 (labels 记录, 根目录待编辑记录, 是否需要写回 labels.json)。
    缺失 labels.json 时会从文件名补记录，并顺便清理已不存在的旧记录。
    """
    folder = Path(export_dir)
    labels = load_labels(folder)
    kept = [
        record for record in labels
        if (folder / str(record.get("file") or "")).is_file()
    ]
    dirty = len(kept) != len(labels)
    known = {str(record.get("file") or "") for record in kept}
    for path in image_files(folder):
        if path.name not in known:
            kept.append(record_from_filename(path.name))
    pending = [
        record for record in kept
        if Path(str(record.get("file") or "")).parent == Path(".")
    ]
    return kept, pending, dirty


def _has_prediction(record: dict) -> bool:
    action = record.get("action")
    return bool(action) and action != TODO_DIR


def load_action_records(
    export_dir: str | Path,
    action: str,
) -> tuple[list[dict], list[dict]]:
    """读取某个动作文件夹下的图片记录，缺失 labels 记录时按文件名补齐。

    旧版 labels.json 可能把图片记成根目录裸文件名（如 "x.jpg"），图片实际
    已移进 todo/ 或动作文件夹；根目录没有同名图片时沿用这条记录里的预测
    结果，并把 file 改成当前相对路径。
    第二个返回值是该分类下按文件名排序的待浏览记录。
    """
    folder = Path(export_dir)
    labels = load_labels(folder)
    by_file: dict[str, dict] = {}
    by_name: dict[str, dict] = {}
    for record in labels:
        relative = str(record.get("file") or "").replace("\\", "/")
        by_file[relative] = record
        if "/" not in relative:
            by_name[relative] = record
    pending: list[dict] = []
    for path in image_files(folder / action):
        relative = f"{action}/{path.name}"
        record = by_file.get(relative)
        if record is not None:
            # 已有相对路径记录但缺预测时，用旧的裸文件名记录补上预测结果。
            predicted = by_name.get(path.name)
            if (
                not _has_prediction(record)
                and predicted is not None
                and _has_prediction(predicted)
            ):
                record["action"] = predicted.get("action")
                record["action_conf"] = predicted.get("action_conf")
        else:
            predicted = by_name.get(path.name)
            if predicted is not None and not (folder / path.name).is_file():
                record = predicted
                record["file"] = relative
                by_file[relative] = record
            else:
                record = record_from_filename(path.name)
                record["file"] = relative
                record["action"] = None if action == TODO_DIR else action
                labels.append(record)
                by_file[relative] = record
        pending.append(record)
    return labels, pending
