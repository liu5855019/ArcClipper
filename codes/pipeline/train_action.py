# codes/pipeline/train_action.py
# 训练动作分类模型：把 {output}/datasets/*_dataset 里已整理的动作图片合并成 train/val，
# 用 Ultralytics 微调分类模型。训练结果只输出 best.pt，不自动替换 models/player_action.pt。
#
# 用法: python -m codes.pipeline.train_action <job.json>
# job.json 字段:
#   datasets, run_dir, events, log, model, epochs, imgsz, batch, lr0,
#   patience, workers, cos_lr, device, val_ratio, seed
#
# 本模块顶层不 import torch / ultralytics，界面可以导入 scan_datasets / plan_split
# 做数据集预览，而不会在界面线程加载训练框架。

from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .export_dataset import ACTION_ZH, ACTIONS, IMAGE_SUFFIXES
from .paths import default_train_base_model
from .worker import _Emitter, _Redirect, _WorkerHooks

DEFAULT_VAL_RATIO = 0.2
DEFAULT_EPOCHS = 100
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 8
DEFAULT_LR0 = 0.005
DEFAULT_PATIENCE = 30
DEFAULT_WORKERS = 2
DEFAULT_COS_LR = True
# 显式指定 AdamW，避免 optimizer=auto 覆盖 run.py 里的 lr0=0.005。
OPTIMIZER = "AdamW"
MIN_TOTAL_IMAGES = 4
MIN_CLASS_IMAGES = 2
# 分类数据增强预设：参考 run.py，使用 randaugment、受限缩放/旋转，关闭擦除和上下翻转。
AUGMENT_PRESET = {
    "auto_augment": "randaugment",
    "translate": 0.1,
    "scale": 0.2,
    "erasing": 0.0,
    "degrees": 5,
    "shear": 1,
    "perspective": 0.0,
    "fliplr": 0.5,
    "flipud": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
}


# ======================================================================
# 扫描 / 划分（纯函数，界面和训练进程共用同一套规则）
# ======================================================================
def _safe_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name)).strip(" .")
    return cleaned or "dataset"


def _images_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    try:
        return sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    except OSError:
        return []


def scan_dataset(folder: str | Path) -> dict:
    """统计一个数据集目录；只认 6 个动作文件夹，根目录/老旧 todo 记为未整理。"""
    folder = Path(folder)
    files: dict[str, list[Path]] = {action: _images_in(folder / action) for action in ACTIONS}
    counts = {action: len(items) for action, items in files.items()}
    total = sum(counts.values())
    classes = [action for action in ACTIONS if counts[action] > 0]

    pending = 0
    try:
        pending = sum(
            1
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    except OSError:
        pass
    # 旧版本可能把未分类图片放在 todo/，也算未整理，不参与训练。
    pending += len(_images_in(folder / "todo"))

    good_classes = [action for action in classes if counts[action] >= MIN_CLASS_IMAGES]
    usable = total >= MIN_TOTAL_IMAGES and len(good_classes) >= 2
    if total == 0:
        reason = "图片尚未整理" if pending else "没有动作图片"
    elif len(classes) < 2:
        only = ACTION_ZH.get(classes[0], classes[0]) if classes else "无"
        reason = f"至少需要 2 个类别（当前只有 {only}）"
    elif not usable:
        reason = f"可用图片太少（至少 2 类且每类 ≥ {MIN_CLASS_IMAGES} 张）"
    else:
        reason = "可训练"

    return {
        "name": folder.name,
        "path": str(folder),
        "counts": counts,
        "files": files,
        "total": total,
        "pending": pending,
        "classes": classes,
        "usable": usable,
        "reason": reason,
    }


def scan_datasets(output_root: str | Path) -> list[dict]:
    """扫描 {output_root}/datasets 下所有 *_dataset 文件夹。"""
    root = Path(output_root) / "datasets"
    if not root.is_dir():
        return []
    try:
        folders = sorted(
            (path for path in root.iterdir() if path.is_dir() and path.name.endswith("_dataset")),
            key=lambda path: path.name.lower(),
        )
    except OSError:
        return []
    return [scan_dataset(folder) for folder in folders]


def _dataset_classes(dataset: dict) -> set[str]:
    classes = dataset.get("classes")
    if isinstance(classes, (list, tuple, set)):
        return {str(item) for item in classes}
    counts = dataset.get("counts") or {}
    return {str(action) for action, count in counts.items() if int(count or 0) > 0}


def _move_files(
    plan_datasets: dict[str, dict],
    action: str,
    from_split: str,
    to_split: str,
    count: int,
    rng: random.Random,
) -> int:
    """从 from_split 的若干数据集里抽 count 张图补到 to_split。"""
    moved = 0
    for entry in plan_datasets.values():
        files = entry[from_split][action]
        if not files:
            continue
        if len(files) > 1:
            rng.shuffle(files)
        take = min(count - moved, len(files))
        if take <= 0:
            break
        entry[to_split][action].extend(files[:take])
        entry[from_split][action] = files[take:]
        moved += take
        if moved >= count:
            break
    return moved


def _choose_val_mask(datasets: list[dict], target: int, all_classes: set[str]) -> int:
    """挑验证集视频子集：优先每类都有覆盖，再让图片数接近目标比例。"""
    count = len(datasets)
    if count <= 12:
        best_score: tuple | None = None
        best_mask = 1
        for mask in range(1, (1 << count) - 1):
            val_total = 0
            val_classes: set[str] = set()
            train_classes: set[str] = set()
            for index, dataset in enumerate(datasets):
                classes = _dataset_classes(dataset)
                if mask & (1 << index):
                    val_total += int(dataset.get("total") or 0)
                    val_classes.update(classes)
                else:
                    train_classes.update(classes)
            missing = len(all_classes - val_classes) + len(all_classes - train_classes)
            score = (missing, abs(val_total - target), mask.bit_count())
            if best_score is None or score < best_score:
                best_score = score
                best_mask = mask
        return best_mask

    # 数据集很多时枚举子集不现实：按数量从小到大凑验证集，至少留一个训练视频。
    ordered = sorted(
        range(count),
        key=lambda index: (
            int(datasets[index].get("total") or 0),
            str(datasets[index].get("name") or ""),
        ),
    )
    mask = 0
    val_total = 0
    for index in ordered[:-1]:
        if val_total >= target:
            break
        mask |= 1 << index
        val_total += int(datasets[index].get("total") or 0)
    return mask or (1 << ordered[0])


def plan_split(
    datasets: list[dict],
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = 0,
) -> dict:
    """生成训练/验证划分计划，不修改源数据集。

    - 多个数据集：按视频划分，同一个视频的图片只进训练或验证一侧；
    - 只有一个数据集：退化为按类别随机划分；
    - 某些类别在验证视频/训练视频里缺失时，再按类别补足，并写入 warnings。
    """
    try:
        ratio = float(val_ratio)
    except (TypeError, ValueError):
        ratio = DEFAULT_VAL_RATIO
    ratio = min(0.9, max(0.01, ratio))
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = 0

    usable = [
        dataset
        for dataset in datasets
        if int(dataset.get("total") or 0) > 0
        and dataset.get("files")
        and str(dataset.get("path") or "")
    ]
    plan_datasets: dict[str, dict] = {}
    for dataset in usable:
        path = str(dataset.get("path") or "")
        if not path:
            continue
        plan_datasets[path] = {
            "name": str(dataset.get("name") or Path(path).name),
            "train": {
                action: list((dataset.get("files") or {}).get(action) or [])
                for action in ACTIONS
            },
            "val": {action: [] for action in ACTIONS},
        }

    warnings: list[str] = []
    if not plan_datasets:
        return {
            "mode": "random",
            "val_ratio": ratio,
            "seed": seed,
            "datasets": {},
            "dataset_info": [],
            "counts": {
                "train": {action: 0 for action in ACTIONS},
                "val": {action: 0 for action in ACTIONS},
            },
            "warnings": ["没有可用的数据集"],
        }

    if len(plan_datasets) == 1:
        mode = "random"
        entry = next(iter(plan_datasets.values()))
        for index, action in enumerate(ACTIONS):
            files = entry["train"][action]
            if not files:
                continue
            if len(files) < 2:
                warnings.append(
                    f"{ACTION_ZH.get(action, action)} 只有 1 张，无法同时分到训练和验证，已放入训练集"
                )
                continue
            rng = random.Random(seed * 1000 + index)
            rng.shuffle(files)
            val_count = max(1, min(len(files) - 1, round(len(files) * ratio)))
            entry["val"][action] = files[:val_count]
            entry["train"][action] = files[val_count:]
    else:
        mode = "video"
        total = sum(int(dataset.get("total") or 0) for dataset in usable if str(dataset.get("path") or "") in plan_datasets)
        target = max(1, min(total - 1, round(total * ratio)))
        action_totals = {
            action: sum(
                int((dataset.get("counts") or {}).get(action) or 0)
                for dataset in usable
                if str(dataset.get("path") or "") in plan_datasets
            )
            for action in ACTIONS
        }
        all_classes = {action for action, count in action_totals.items() if count > 0}
        val_mask = _choose_val_mask(usable, target, all_classes)

        for index, dataset in enumerate(usable):
            path = str(dataset.get("path") or "")
            entry = plan_datasets.get(path)
            if entry is None:
                continue
            if val_mask & (1 << index):
                for action in ACTIONS:
                    entry["val"][action] = entry["train"][action]
                    entry["train"][action] = []

        # 按视频划分后，个别类别可能只出现在训练视频或验证视频里：按类别补足。
        for index, action in enumerate(ACTIONS):
            total_action = action_totals[action]
            if total_action <= 0:
                continue
            has_train = any(entry["train"][action] for entry in plan_datasets.values())
            has_val = any(entry["val"][action] for entry in plan_datasets.values())
            if total_action == 1:
                if not has_train:
                    _move_files(
                        plan_datasets, action, "val", "train", 1,
                        random.Random(seed * 1000 + 100 + index),
                    )
                warnings.append(
                    f"{ACTION_ZH.get(action, action)} 只有 1 张，无法同时分到训练和验证，已放入训练集"
                )
            elif not has_val:
                count = max(1, min(total_action - 1, round(total_action * ratio)))
                moved = _move_files(
                    plan_datasets, action, "train", "val", count,
                    random.Random(seed * 1000 + 100 + index),
                )
                if moved:
                    warnings.append(
                        f"{ACTION_ZH.get(action, action)}：验证视频里没有这个类别，"
                        f"已从训练视频抽 {moved} 张补到验证集"
                    )
            elif not has_train:
                count = max(1, min(total_action - 1, total_action - round(total_action * ratio)))
                moved = _move_files(
                    plan_datasets, action, "val", "train", count,
                    random.Random(seed * 1000 + 100 + index),
                )
                if moved:
                    warnings.append(
                        f"{ACTION_ZH.get(action, action)}：训练视频里没有这个类别，"
                        f"已从验证视频抽 {moved} 张补到训练集"
                    )

    counts = {
        "train": {action: 0 for action in ACTIONS},
        "val": {action: 0 for action in ACTIONS},
    }
    for entry in plan_datasets.values():
        for split in ("train", "val"):
            for action in ACTIONS:
                counts[split][action] += len(entry[split][action])

    dataset_info = []
    for dataset in usable:
        path = str(dataset.get("path") or "")
        if path not in plan_datasets:
            continue
        dataset_info.append({
            "name": plan_datasets[path]["name"],
            "path": path,
            "total": int(dataset.get("total") or 0),
            "counts": {action: int((dataset.get("counts") or {}).get(action) or 0) for action in ACTIONS},
            "pending": int(dataset.get("pending") or 0),
        })

    return {
        "mode": mode,
        "val_ratio": ratio,
        "seed": seed,
        "datasets": plan_datasets,
        "dataset_info": dataset_info,
        "counts": counts,
        "warnings": warnings,
    }


# ======================================================================
# 训练目录 / 数据快照
# ======================================================================
def new_run_dir(output_root: str | Path) -> Path:
    """每次训练一个独立目录：{output}/training/YYYYMMDD_HHMMSS[_2]。"""
    base = Path(output_root) / "training"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = base / stamp
    index = 2
    while candidate.exists():
        candidate = base / f"{stamp}_{index}"
        index += 1
    return candidate


def _next_target(target_dir: Path, filename: str) -> Path:
    target = target_dir / filename
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    index = 2
    while target.exists():
        target = target_dir / f"{stem}__{index}{suffix}"
        index += 1
    return target


def prepare_dataset(
    plan: dict,
    run_dir: str | Path,
    progress=None,
) -> tuple[Path, dict]:
    """把计划里的图片硬链接（失败时复制）到 run_dir/dataset/{train,val}/<action>/。"""
    dataset_dir = Path(run_dir) / "dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    total = sum(plan["counts"]["train"].values()) + sum(plan["counts"]["val"].values())
    done = 0
    linked = 0
    copied = 0
    missing = 0
    failed = 0
    actual = {
        "train": {action: 0 for action in ACTIONS},
        "val": {action: 0 for action in ACTIONS},
    }

    for entry in plan["datasets"].values():
        prefix = _safe_name(entry["name"].removesuffix("_dataset"))
        for split in ("train", "val"):
            for action in ACTIONS:
                files = entry[split][action]
                if not files:
                    continue
                target_dir = dataset_dir / split / action
                target_dir.mkdir(parents=True, exist_ok=True)
                for source in files:
                    source = Path(source)
                    if not source.is_file():
                        missing += 1
                    else:
                        filename = f"{prefix}__{source.name}"
                        target = _next_target(target_dir, filename)
                        try:
                            os.link(source, target)
                            linked += 1
                        except OSError:
                            try:
                                shutil.copy2(source, target)
                                copied += 1
                            except OSError:
                                failed += 1
                                try:
                                    target.unlink(missing_ok=True)
                                except OSError:
                                    pass
                        if target.exists():
                            actual[split][action] += 1
                    done += 1
                    if progress is not None:
                        progress(done, total)

    stats = {
        "dataset_dir": str(dataset_dir),
        "planned": total,
        "linked": linked,
        "copied": copied,
        "missing": missing,
        "failed": failed,
        "train": actual["train"],
        "val": actual["val"],
    }
    return dataset_dir, stats


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_plain(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _log_plan(
    emitter: _Emitter,
    plan: dict,
    stats: dict | None = None,
    *,
    details: bool = True,
) -> None:
    if details:
        emitter.log("训练数据集：")
        for item in plan["dataset_info"]:
            detail = " ".join(
                f"{ACTION_ZH.get(action, action)}{item['counts'].get(action, 0)}"
                for action in ACTIONS
                if item["counts"].get(action, 0) > 0
            )
            extra = f"，未整理 {item['pending']} 张" if item.get("pending") else ""
            emitter.log(f"  {item['name']}：{item['total']} 张（{detail}）{extra}")
        mode_text = "按视频划分" if plan["mode"] == "video" else "按类别随机划分"
        emitter.log(
            f"划分方式：{mode_text} · 验证比例 {plan['val_ratio']:.0%} · 随机种子 {plan['seed']}"
        )
        train_total = sum(plan["counts"]["train"].values())
        val_total = sum(plan["counts"]["val"].values())
        emitter.log(f"训练集 {train_total} 张 / 验证集 {val_total} 张")
    if stats is not None:
        emitter.log(
            f"数据集快照：硬链接 {stats['linked']} 张，复制 {stats['copied']} 张"
            + (f"，缺失 {stats['missing']} 张" if stats["missing"] else "")
            + (f"，写入失败 {stats['failed']} 张" if stats["failed"] else "")
        )
    if details:
        for warning in plan.get("warnings") or []:
            emitter.log(f"提示：{warning}", level="warning")


# ======================================================================
# 训练
# ======================================================================
def plan_problem(plan: dict) -> str | None:
    """检查划分结果能否训练；没问题返回 None，否则返回中文原因。"""
    counts = plan.get("counts") or {}
    train_counts = counts.get("train") or {}
    val_counts = counts.get("val") or {}
    train_classes = [action for action in ACTIONS if train_counts.get(action, 0) > 0]
    train_total = sum(int(value or 0) for value in train_counts.values())
    val_total = sum(int(value or 0) for value in val_counts.values())
    if len(train_classes) < 2 or train_total < MIN_TOTAL_IMAGES:
        return f"训练集至少需要 2 个类别、{MIN_TOTAL_IMAGES} 张图片"
    if val_total <= 0:
        return "验证集没有图片，无法训练；请增加数据集或调整验证比例"
    return None


def _validate_plan(plan: dict) -> None:
    problem = plan_problem(plan)
    if problem:
        raise RuntimeError(problem)


def _remap_classifier_head(net, target_names: list[str]) -> dict:
    """按类别名称复用基础模型分类头权重（例如新增 other 类别时保留原 5 类权重）。"""
    import torch

    src_names = {
        int(key): str(value)
        for key, value in (getattr(net, "names", None) or {}).items()
    }
    target = {index: str(name) for index, name in enumerate(target_names)}
    info: dict[str, Any] = {
        "changed": False,
        "supported": False,
        "source": src_names,
        "target": target,
        "matched": [],
        "added": [],
    }
    seq = getattr(net, "model", None)
    head = seq[-1] if seq is not None and len(seq) else None
    linear = getattr(head, "linear", None)
    if not isinstance(linear, torch.nn.Linear) or not target_names:
        return info
    info["supported"] = True
    src_lookup = {
        name.strip().lower(): index for index, name in src_names.items()
    }
    matched: list[str] = []
    added: list[str] = []
    for index, name in enumerate(target_names):
        if name.strip().lower() in src_lookup:
            matched.append(name)
        else:
            added.append(name)
    info["matched"] = matched
    info["added"] = added
    if src_names == target:
        return info

    old_weight = linear.weight.detach().clone()
    old_bias = linear.bias.detach().clone() if linear.bias is not None else None
    new_linear = torch.nn.Linear(
        int(linear.in_features),
        len(target_names),
        bias=linear.bias is not None,
    ).to(device=old_weight.device, dtype=old_weight.dtype)
    with torch.no_grad():
        for target_index, name in enumerate(target_names):
            source_index = src_lookup.get(name.strip().lower())
            if source_index is None or not 0 <= source_index < old_weight.shape[0]:
                continue
            new_linear.weight[target_index].copy_(old_weight[source_index])
            if old_bias is not None and new_linear.bias is not None:
                new_linear.bias[target_index].copy_(old_bias[source_index])
    head.linear = new_linear
    if isinstance(getattr(net, "yaml", None), dict):
        net.yaml["nc"] = len(target_names)
    net.names = target
    info["changed"] = True
    return info


def _dataset_train_classes(dataset_dir: Path) -> list[str]:
    """与 Ultralytics check_cls_dataset 一致：按 train 下的类别文件夹名排序。"""
    train_dir = Path(dataset_dir) / "train"
    if not train_dir.is_dir():
        return []
    try:
        return sorted(
            path.name for path in train_dir.iterdir() if path.is_dir()
        )
    except OSError:
        return []


def train_model(
    job: dict,
    plan: dict,
    dataset_dir: Path,
    emitter: _Emitter,
    hooks: _WorkerHooks,
    started_at: float,
) -> dict:
    # 必须在 import ultralytics 之前设置：关闭控制台进度条和联网检查。
    os.environ["YOLO_VERBOSE"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"

    import torch
    from ultralytics import YOLO

    epochs = max(1, min(1000, int(job.get("epochs") or DEFAULT_EPOCHS)))
    imgsz = max(160, min(1920, int(job.get("imgsz") or DEFAULT_IMGSZ)))
    batch = max(1, min(512, int(job.get("batch") or DEFAULT_BATCH)))
    try:
        lr0 = float(job.get("lr0") if job.get("lr0") is not None else DEFAULT_LR0)
    except (TypeError, ValueError):
        lr0 = DEFAULT_LR0
    if lr0 <= 0:
        lr0 = DEFAULT_LR0
    lr0 = min(lr0, 1.0)
    try:
        patience = int(
            job.get("patience") if job.get("patience") is not None else DEFAULT_PATIENCE
        )
    except (TypeError, ValueError):
        patience = DEFAULT_PATIENCE
    patience = max(0, min(1000, patience))
    try:
        workers = int(
            job.get("workers") if job.get("workers") is not None else DEFAULT_WORKERS
        )
    except (TypeError, ValueError):
        workers = DEFAULT_WORKERS
    workers = max(0, min(32, workers))
    raw_cos_lr = job.get("cos_lr", DEFAULT_COS_LR)
    if isinstance(raw_cos_lr, str):
        cos_lr = raw_cos_lr.strip().lower() not in {"0", "false", "no", "off", ""}
    else:
        cos_lr = bool(raw_cos_lr)
    seed = int(plan.get("seed") or 0)
    model_path = Path(job.get("model") or default_train_base_model())
    if not model_path.is_file():
        raise RuntimeError(f"基础模型不存在：{model_path}")

    requested_device = str(job.get("device") or "auto").strip().lower()
    cuda_ok = bool(torch.cuda.is_available())
    if requested_device == "cpu":
        device = "cpu"
    elif requested_device in {"0", "gpu", "cuda", "cuda:0"}:
        if not cuda_ok:
            raise RuntimeError(
                "选择了 GPU 0，但当前 torch 不支持 CUDA（torch.cuda.is_available() 为 False）。\n"
                "请安装 CUDA 版 torch，或把设备改为「自动 / CPU」。"
            )
        device = "cuda:0"
    else:
        if cuda_ok:
            device = "cuda:0"
        else:
            device = "cpu"
            emitter.log(
                "提示：当前 torch 不支持 CUDA，将使用 CPU 训练，速度会明显变慢。",
                level="warning",
            )

    if cuda_ok and device.startswith("cuda"):
        try:
            gpu_name = f" {torch.cuda.get_device_name(0)}"
        except Exception:  # noqa: BLE001 - 仅用于日志展示
            gpu_name = ""
        emitter.log(f"使用设备：cuda:0{gpu_name} · torch {torch.__version__}")
    else:
        emitter.log(f"使用设备：CPU · torch {torch.__version__}")
    emitter.log(f"基础模型：{model_path}")
    emitter.log(
        f"开始训练：epochs={epochs} imgsz={imgsz} batch={batch} optimizer={OPTIMIZER} "
        f"lr0={lr0:g} patience={patience} workers={workers} cos_lr={cos_lr} "
        f"输出={Path(job['run_dir']) / 'train'} · 设备={device}"
    )
    emitter.log(
        "数据增强：" + " ".join(f"{key}={value}" for key, value in AUGMENT_PRESET.items())
    )

    model = YOLO(str(model_path))
    target_classes = _dataset_train_classes(dataset_dir)
    if target_classes:
        emitter.log(f"训练类别：{', '.join(target_classes)}")
        head_info = _remap_classifier_head(model.model, target_classes)
        if head_info["changed"]:
            source_count = len(head_info["source"])
            matched_count = len(head_info["matched"])
            if matched_count:
                message = (
                    f"基础模型分类头按类别名称复用 {matched_count}/{len(target_classes)} 行"
                )
                if head_info["added"]:
                    message += f"，新增类别 {', '.join(head_info['added'])} 随机初始化"
                dropped = [
                    name for name in head_info["source"].values()
                    if name.strip().lower() not in {
                        item.strip().lower() for item in target_classes
                    }
                ]
                if dropped:
                    message += f"，移除类别 {', '.join(dropped)}"
            else:
                # 例如从 yolo26n-cls.pt 的 1000 类 ImageNet 分类头开始微调：
                # 类别名没有交集，直接按训练类别重建分类头，不展开旧类别列表。
                message = (
                    f"基础模型分类头 {source_count} 类与训练类别不匹配，"
                    f"已按训练类别重建 {len(target_classes)} 类分类头并随机初始化"
                )
            emitter.log(message)
        elif not head_info["supported"]:
            emitter.log(
                "提示：未能识别基础模型分类头，将按训练类别重建分类头。",
                level="warning",
            )
        elif head_info["source"] != head_info["target"]:
            emitter.log("基础模型已有相同类别（顺序一致），直接复用分类头。")
    trainer_state: dict[str, Any] = {"completed": 0, "last_epoch": None}

    def on_train_epoch_end(trainer) -> None:
        epoch = int(getattr(trainer, "epoch", 0))
        epochs_total = int(getattr(trainer, "epochs", epochs))
        trainer_state["last_epoch"] = epoch
        trainer_state["completed"] = max(trainer_state["completed"], epoch + 1)
        hooks.progress("train", epoch + 1, epochs_total)

    def metrics_line(prefix: str, metrics: dict) -> str:
        parts = [prefix]
        top1 = metrics.get("metrics/accuracy_top1")
        top5 = metrics.get("metrics/accuracy_top5")
        val_loss = metrics.get("val/loss")
        if isinstance(top1, (int, float)):
            parts.append(f"Top-1 {float(top1) * 100:.2f}%")
        if isinstance(top5, (int, float)):
            parts.append(f"Top-5 {float(top5) * 100:.2f}%")
        if isinstance(val_loss, (int, float)):
            parts.append(f"val_loss {float(val_loss):.4f}")
        return " · ".join(parts)

    def on_fit_epoch_end(trainer) -> None:
        metrics = _plain(getattr(trainer, "metrics", {}) or {})
        epoch = int(getattr(trainer, "epoch", 0))
        epochs_total = int(getattr(trainer, "epochs", epochs))
        # 训练循环里 trainer.epoch 与 on_train_epoch_end 记录的一致；
        # final_eval 会把 epoch 再 +1 后重跑这个回调，用来验证最佳模型。
        if getattr(trainer, "_arc_train_epoch", None) != epoch:
            emitter.log(metrics_line("最佳模型验证", metrics))
            return
        if epoch >= epochs_total:
            return
        emitter.emit({
            "type": "epoch",
            "epoch": epoch + 1,
            "total": epochs_total,
            "metrics": metrics,
        })
        emitter.log(metrics_line(f"Epoch {epoch + 1}/{epochs_total}", metrics))

    def on_train_end(trainer) -> None:
        best = Path(getattr(trainer, "best", "") or "")
        if best.is_file():
            emitter.log(f"训练循环结束，最佳权重：{best}")

    # 在 on_train_epoch_end 里打一个标记，供 on_fit_epoch_end 区分训练循环与 final_eval。
    def mark_train_epoch(trainer) -> None:
        trainer._arc_train_epoch = int(getattr(trainer, "epoch", 0))

    model.add_callback("on_train_epoch_end", mark_train_epoch)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_end", on_train_end)

    results = model.train(
        data=str(dataset_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=str(job["run_dir"]),
        name="train",
        exist_ok=True,
        pretrained=True,
        optimizer=OPTIMIZER,
        lr0=lr0,
        patience=patience,
        seed=seed,
        deterministic=True,
        plots=True,
        verbose=False,
        cache=False,
        val=True,
        save=True,
        cos_lr=cos_lr,
        **AUGMENT_PRESET,
    )

    trainer = model.trainer
    best = Path(getattr(trainer, "best", "") or "")
    if not best.is_file():
        fallback = Path(job["run_dir"]) / "train" / "weights" / "best.pt"
        if fallback.is_file():
            best = fallback
    if not best.is_file():
        raise RuntimeError("训练结束但没有生成 best.pt，请查看日志。")

    last = Path(getattr(trainer, "last", "") or "")
    metrics = _plain(getattr(trainer, "metrics", None) or (results if isinstance(results, dict) else {}))
    elapsed = round(time.time() - started_at, 1)
    summary = {
        "run_dir": str(job["run_dir"]),
        "best": str(best),
        "last": str(last) if str(last) and last.is_file() else "",
        "metrics": metrics,
        "epochs": epochs,
        "completed_epochs": int(trainer_state["completed"]),
        "train": plan["counts"]["train"],
        "val": plan["counts"]["val"],
        "datasets": plan["dataset_info"],
        "mode": plan["mode"],
        "val_ratio": plan["val_ratio"],
        "seed": seed,
        "args": {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": device,
            "model": str(model_path),
            "optimizer": OPTIMIZER,
            "lr0": lr0,
            "patience": patience,
            "workers": workers,
            "cos_lr": cos_lr,
            "augment": dict(AUGMENT_PRESET),
        },
        "elapsed": elapsed,
    }
    _write_json(Path(job["run_dir"]) / "summary.json", summary)
    emitter.log(f"最佳模型：{best}")
    emitter.log(f"===== 训练结束，用时 {elapsed} 秒 =====")
    return summary


# ======================================================================
# 子进程入口
# ======================================================================
def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    run_dir = Path(job["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    events_path = Path(job.get("events") or (run_dir / "events.jsonl"))
    log_path = Path(job.get("log") or (run_dir / "train.log"))
    emitter = _Emitter(events_path, log_path, title="训练")

    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = _Redirect(emitter, "stdout")
    sys.stderr = _Redirect(emitter, "stderr")
    started_at = time.time()

    try:
        dataset_paths = [str(path) for path in (job.get("datasets") or [])]
        if not dataset_paths:
            raise RuntimeError("没有选择训练数据集。")

        selected: list[dict] = []
        problems: list[str] = []
        for path_text in dataset_paths:
            folder = Path(path_text)
            if not folder.is_dir():
                problems.append(f"数据集目录不存在：{folder}")
                continue
            dataset = scan_dataset(folder)
            if not dataset["usable"]:
                problems.append(f"{dataset['name']}：{dataset['reason']}")
                continue
            selected.append(dataset)
        if problems:
            raise RuntimeError("所选数据集不可用：\n" + "\n".join(problems))

        plan = plan_split(
            selected,
            val_ratio=job.get("val_ratio", DEFAULT_VAL_RATIO),
            seed=job.get("seed", 0),
        )
        _validate_plan(plan)
        _log_plan(emitter, plan)

        emitter.emit({
            "type": "run_start",
            "run_dir": str(run_dir),
            "counts": plan["counts"],
            "mode": plan["mode"],
            "val_ratio": plan["val_ratio"],
            "seed": plan["seed"],
            "epochs": int(job.get("epochs") or DEFAULT_EPOCHS),
            "imgsz": int(job.get("imgsz") or DEFAULT_IMGSZ),
            "batch": int(job.get("batch") or DEFAULT_BATCH),
            "device": str(job.get("device") or "auto"),
        })

        hooks = _WorkerHooks(emitter)
        emitter.log("正在整理数据集快照（优先硬链接，失败时复制）…")
        dataset_dir, build_stats = prepare_dataset(
            plan,
            run_dir,
            progress=lambda done, total: hooks.progress("build", done, total),
        )
        _log_plan(emitter, plan, build_stats, details=False)
        if build_stats["missing"] or build_stats["failed"]:
            emitter.log(
                f"警告：有 {build_stats['missing']} 张源图缺失、{build_stats['failed']} 张写入失败，已跳过。",
                level="warning",
            )
        actual_plan = dict(plan)
        actual_plan["counts"] = {"train": build_stats["train"], "val": build_stats["val"]}
        _validate_plan(actual_plan)

        stats_payload = {
            "run_dir": str(run_dir),
            "mode": plan["mode"],
            "val_ratio": plan["val_ratio"],
            "seed": plan["seed"],
            "datasets": plan["dataset_info"],
            "planned_train": plan["counts"]["train"],
            "planned_val": plan["counts"]["val"],
            "train": build_stats["train"],
            "val": build_stats["val"],
            "linked": build_stats["linked"],
            "copied": build_stats["copied"],
            "missing": build_stats["missing"],
            "failed": build_stats["failed"],
            "warnings": plan["warnings"],
        }
        _write_json(run_dir / "dataset_stats.json", stats_payload)

        summary = train_model(job, actual_plan, dataset_dir, emitter, hooks, started_at)
        emitter.emit({"type": "result", **summary})
        return 0

    except BaseException as exc:  # noqa: BLE001 - 需要把任何异常都回报给界面
        emitter.log(f"===== 训练失败: {type(exc).__name__}: {exc} =====")
        emitter.emit({
            "type": "error",
            "message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        return 1

    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:  # noqa: BLE001, S110
            pass
        sys.stdout, sys.stderr = old_stdout, old_stderr
        emitter.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python -m codes.pipeline.train_action <job.json>", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(main(sys.argv[1]))
