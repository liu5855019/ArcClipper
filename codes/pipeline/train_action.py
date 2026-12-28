# codes/pipeline/train_action.py
# 训练动作分类模型：
# 1) 在训练页按运动项目把 {output}/tt_datasets/*_dataset（乒乓球，5 类）或
#    {output}/dmt_datasets/*_dataset（羽毛球，3 类）整理为各自独立的持久化训练数据集
#    {output}/training/<sport>/dataset/{train,val}/<action>/，并写入 meta.json；
#    羽毛球训练类别为 打球 / 站立 / 其他，读取旧目录时发球并入打球、准备打球并入站立；
# 2) 训练时直接复用对应项目已整理的数据集，用 Ultralytics 微调分类模型；
#    训练结果按项目保存在 {output}/training/<sport>/<时间>，
#    保留 best.pt（Top-1 最佳）与 best_macro_f1.pt（Macro-F1 最佳），
#    不自动替换 models/tt_action.pt 或 models/badminton_action.pt。
#    整理日志保存在 {output}/training/<sport>/prepare/<时间>；
#    旧版 training_data、training_prepare、training 根目录数据会复制到
#    training/table_tennis/{dataset,prepare,<时间>}，原目录保持不变。
#
# 用法:
#   python -m codes.pipeline.train_action <job.json>
#   python -m codes.pipeline.train_action --prepare <prepare_job.json>
# 训练 job.json 字段:
#   sport, dataset_dir, run_dir, events, log, model, epochs, imgsz, batch,
#   accumulate, lr0, dropout, weight_decay, patience, workers, cos_lr, device
# 整理 job.json 字段:
#   sport, output_root, validation_videos, augment_ratios, events, log
#
# 本模块顶层不 import torch / ultralytics，界面可以导入 scan_datasets / plan_split
# 做数据集预览，而不会在界面线程加载训练框架。

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import sys
import time
import traceback
import zlib
from pathlib import Path
from typing import Any

from .export_dataset import (
    ACTION_ZH,
    ACTIONS,
    IMAGE_SUFFIXES,
    RECOMMENDED_RATIOS,
    dataset_counts,
    dataset_root,
    dataset_sport_from_path,
)
from .paths import default_train_base_model
from .task import (
    DEFAULT_SPORT,
    SPORT_BADMINTON,
    SPORT_TABLE_TENNIS,
    SPORTS,
    normalize_sport,
    sport_label,
)
from .worker import _Emitter, _Redirect, _WorkerHooks

DEFAULT_EPOCHS = 120
DEFAULT_PATIENCE = 35

DEFAULT_IMGSZ = 320

DEFAULT_BATCH = 32
DEFAULT_ACCUMULATE = 1
DEFAULT_LR0 = 0.001
DEFAULT_DROPOUT = 0.1
DEFAULT_WEIGHT_DECAY = 0.001
DEFAULT_WORKERS = 2
DEFAULT_COS_LR = True
# 显式指定 AdamW，使 lr0 真正生效。参考 run.py 未指定 optimizer，auto 会忽略 lr0=0.005
# 并按类别数计算有效学习率（5 类约 0.00111），默认 0.001 与之对齐。
OPTIMIZER = "AdamW"
MIN_TOTAL_IMAGES = 4
MIN_CLASS_IMAGES = 2
# 各运动项目的训练类别集合与推荐比例（互相独立，不混用）：
# - 乒乓球保持 5 类（发球、打球、准备打球、站立、其他）；
# - 羽毛球训练只使用 3 类：打球、站立、其他，推荐占比 34% / 33% / 33%。
SPORT_ACTIONS: dict[str, tuple[str, ...]] = {
    SPORT_TABLE_TENNIS: tuple(ACTIONS),
    SPORT_BADMINTON: ("play_ball", "standup", "other"),
}
SPORT_RECOMMENDED_RATIOS: dict[str, dict[str, float]] = {
    SPORT_TABLE_TENNIS: dict(RECOMMENDED_RATIOS),
    SPORT_BADMINTON: {
        "play_ball": 0.34,
        "standup": 0.33,
        "other": 0.33,
    },
}
# 旧数据集目录里可能仍保留额外类别文件夹；训练时按当前项目的正式类别读取和统计，
# 不改动源目录。乒乓球旧 pick_ball 并入 standup；羽毛球把发球并入打球、
# 准备打球并入站立（pick_ball 同样并入站立）。
LEGACY_ACTION_DIRS = {"pick_ball": "standup"}
SPORT_LEGACY_ACTION_DIRS: dict[str, dict[str, str]] = {
    SPORT_TABLE_TENNIS: dict(LEGACY_ACTION_DIRS),
    SPORT_BADMINTON: {
        "pick_ball": "standup",
        "fire_ball": "play_ball",
        "pre_play_ball": "standup",
    },
}


def actions_for_sport(sport: str = DEFAULT_SPORT) -> tuple[str, ...]:
    """返回指定运动项目的训练类别顺序。"""
    return SPORT_ACTIONS[normalize_sport(sport)]


def recommended_ratios_for_sport(sport: str = DEFAULT_SPORT) -> dict[str, float]:
    """返回指定运动项目的推荐类别占比。"""
    return dict(SPORT_RECOMMENDED_RATIOS[normalize_sport(sport)])


def legacy_action_dirs_for_sport(sport: str = DEFAULT_SPORT) -> dict[str, str]:
    """返回训练读取时需要并入正式类别的旧目录映射。"""
    return dict(SPORT_LEGACY_ACTION_DIRS[normalize_sport(sport)])


def dataset_summary_counts(
    export_dir: str | Path, sport: str | None = None
) -> dict[str, int]:
    """数据集分类总览使用的分类计数。

    羽毛球按训练时的 3 类汇总（发球并入打球、准备打球/捡球并入站立）；
    乒乓球保持 5 个分类文件夹计数。未指定 sport 时按数据集路径推断。
    """
    export_dir = Path(export_dir)
    resolved = normalize_sport(
        sport if sport else dataset_sport_from_path(export_dir)
    )
    if resolved == SPORT_BADMINTON:
        return dict(scan_dataset(export_dir, resolved)["counts"])
    return dataset_counts(export_dir)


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

# 统一训练工作目录：{output}/training/<sport>/
# - dataset/：持久化训练数据集（train/val/meta.json）；
# - prepare/<时间戳>/：每次整理训练数据集的日志与 job；
# - <时间戳>/：每次训练的运行输出。
TRAIN_ROOT_DIRNAME = "training"
PREPARED_DATASET_DIRNAME = "dataset"
PREPARE_DIRNAME = "prepare"
PREPARED_META_FILENAME = "meta.json"
# 版本 5：羽毛球训练类别合并为 3 类（发球→打球、准备打球→站立），
# 旧版整理结果不再复用，需要重新生成训练数据集。
PREPARED_META_VERSION = 5
# 单一视频按类别划分、以及类别缺失补位时使用固定规则；界面不再暴露随机种子参数。
SPLIT_SEED = 0
TRAIN_SEED = 0
FALLBACK_VAL_RATIO = 0.2
# 训练集少数类属性增强：按推荐类别占比推算配额，再按比例生成副本或减少图片；
# 正数最多 +100%（每张原图最多 1 个变体），负数最多 -100%（至少保留 1 张）。
BASE_RATIO_CLASS = "play_ball"
MAX_AUGMENT_PER_IMAGE = 1
MAX_REDUCE_RATIO = 1.0
AUGMENT_SEED = 0


# ======================================================================
# 扫描 / 划分（纯函数，界面和训练进程共用同一套规则）
# ======================================================================
def _resolved_path(path: str | Path) -> Path:
    target = Path(path).expanduser()
    try:
        return target.resolve()
    except OSError:
        return target


def _path_key(path: str | Path) -> str:
    return os.path.normcase(str(_resolved_path(path)))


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


def _dataset_action_files(
    folder: Path, sport: str = DEFAULT_SPORT
) -> dict[str, list[Path]]:
    """按当前运动项目的正式训练类别收集数据集图片；旧/额外类别文件夹按映射并入。"""
    actions = actions_for_sport(sport)
    files: dict[str, list[Path]] = {action: [] for action in actions}
    for action in actions:
        files[action].extend(_images_in(folder / action))
    for legacy_name, action in legacy_action_dirs_for_sport(sport).items():
        if legacy_name in files or action not in files:
            continue
        files[action].extend(_images_in(folder / legacy_name))
    for items in files.values():
        items.sort()
    return files


def scan_dataset(folder: str | Path, sport: str = DEFAULT_SPORT) -> dict:
    """统计一个数据集目录；按指定运动项目的训练类别统计（旧/额外类别目录并入），
    根目录/老旧 todo 记为未整理。"""
    folder = Path(folder)
    sport = normalize_sport(sport)
    actions = actions_for_sport(sport)
    files = _dataset_action_files(folder, sport)
    counts = {action: len(items) for action, items in files.items()}
    total = sum(counts.values())
    classes = [action for action in actions if counts[action] > 0]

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
        "sport": sport,
        "actions": list(actions),
        "counts": counts,
        "files": files,
        "total": total,
        "pending": pending,
        "classes": classes,
        "usable": usable,
        "reason": reason,
    }


def scan_datasets(
    output_root: str | Path,
    sport: str | None = None,
) -> list[dict]:
    """扫描指定运动项目导出目录下的 *_dataset 文件夹。

    sport 为 table_tennis 时只扫描 tt_datasets，为 badminton 时只扫描 dmt_datasets；
    sport 为 None 时扫描两个导出目录。旧版 datasets 不再参与训练扫描。
    每个数据集按所属运动项目的训练类别统计。
    """
    root = Path(output_root)
    if sport is None:
        export_roots = [(item, dataset_root(root, item)) for item in SPORTS]
    else:
        item = normalize_sport(sport)
        export_roots = [(item, dataset_root(root, item))]
    folders: list[tuple[str, Path]] = []
    for item, export_root in export_roots:
        if not export_root.is_dir():
            continue
        try:
            folders.extend(
                (item, path)
                for path in export_root.iterdir()
                if path.is_dir() and path.name.endswith("_dataset")
            )
        except OSError:
            continue
    folders.sort(key=lambda pair: (pair[1].name.lower(), str(pair[1]).lower()))
    return [scan_dataset(folder, item) for item, folder in folders]


def _move_files(
    plan_datasets: dict[str, dict],
    action: str,
    from_split: str,
    to_split: str,
    count: int,
    rng: random.Random,
) -> int:
    """从 from_split 的若干数据集里抽 count 张图补到同一数据集的 to_split。"""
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


def _clamp_augment_ratio(value: Any) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(ratio):
        return 0.0
    return max(
        -float(MAX_REDUCE_RATIO),
        min(float(MAX_AUGMENT_PER_IMAGE), ratio),
    )


def parse_augment_ratios(
    raw: Any, sport: str = DEFAULT_SPORT
) -> dict[str, float] | None:
    """解析整理 job 里的调整比例（-1~1，即 -100%~+100%）；None 表示使用推荐值。"""
    if raw is None or not isinstance(raw, dict):
        return None
    return {
        action: _clamp_augment_ratio(raw.get(action, 0.0))
        for action in actions_for_sport(sport)
    }


def recommended_augment_ratios(
    train_counts: dict | None, sport: str = DEFAULT_SPORT
) -> dict[str, float]:
    """按当前运动项目的推荐类别占比与训练集数量，计算各类别还缺多少增量（最多 +100%）。"""
    actions = actions_for_sport(sport)
    recommended = recommended_ratios_for_sport(sport)
    counts = {
        action: max(0, int((train_counts or {}).get(action) or 0))
        for action in actions
    }
    ratios = {action: 0.0 for action in actions}
    play_total = counts.get(BASE_RATIO_CLASS, 0)
    if play_total <= 0:
        return ratios
    target_ratio = float(recommended[BASE_RATIO_CLASS])
    target_total = round(play_total / target_ratio)
    for action in actions:
        current = counts[action]
        if current <= 0:
            continue
        quota = max(1, round(target_total * float(recommended[action])))
        deficit = quota - current
        if deficit <= 0:
            continue
        ratio = min(float(MAX_AUGMENT_PER_IMAGE), deficit / current)
        ratios[action] = round(ratio, 3)
    return ratios


def _augment_seed(action: str) -> int:
    key = f"{AUGMENT_SEED}:{action}".encode("utf-8", errors="replace")
    return zlib.crc32(key) & 0xFFFFFFFF


def _reduce_seed(action: str) -> int:
    key = f"{AUGMENT_SEED}:reduce:{action}".encode("utf-8", errors="replace")
    return zlib.crc32(key) & 0xFFFFFFFF


def _reduce_training_files(
    plan_datasets: dict[str, dict],
    action: str,
    ratio: float,
) -> int:
    """按负比例减少训练集图片，至少保留 1 张，返回实际删除数量。"""
    ratio = abs(_clamp_augment_ratio(ratio))
    entries: list[tuple[str, list]] = []
    for path, entry in plan_datasets.items():
        files = sorted(entry.get("train", {}).get(action) or [])
        if files:
            entries.append((path, files))
    total = sum(len(files) for _path, files in entries)
    if total <= 1 or ratio <= 0:
        return 0
    remove_total = min(total - 1, round(total * ratio))
    if remove_total <= 0:
        return 0
    flat = [(path, source) for path, files in entries for source in files]
    indexes = list(range(len(flat)))
    random.Random(_reduce_seed(action)).shuffle(indexes)
    remove_by_path: dict[str, set] = {}
    for index in indexes[:remove_total]:
        path, source = flat[index]
        remove_by_path.setdefault(path, set()).add(source)
    removed = 0
    for path, remove in remove_by_path.items():
        entry = plan_datasets[path]
        current = list(entry["train"].get(action) or [])
        kept = [source for source in current if source not in remove]
        removed += len(current) - len(kept)
        entry["train"][action] = kept
    return removed


def _augment_assignments(
    plan_datasets: dict[str, dict],
    action: str,
    ratio: float,
) -> list[tuple[str, str, int]]:
    """按比例给训练集每张原图分配增强副本数，每张最多 MAX_AUGMENT_PER_IMAGE 个。

    返回 [(源图路径, 文件名前缀, 副本数)]；比例 1.0 表示每张原图 +1 个，
    0.5 表示约一半原图各 +1 个，总量按四舍五入并受每张最多 +1 限制。
    """
    ratio = _clamp_augment_ratio(ratio)
    entries: list[tuple[str, str]] = []
    for path, entry in plan_datasets.items():
        files = entry.get("train", {}).get(action) or []
        if not files:
            continue
        prefix = _safe_name(
            str(entry.get("name") or Path(path).name).removesuffix("_dataset")
        )
        for source in sorted(files):
            entries.append((str(source), prefix))
    total_files = len(entries)
    if total_files <= 0 or ratio <= 0:
        return []
    copies_total = min(
        total_files * MAX_AUGMENT_PER_IMAGE,
        round(total_files * ratio),
    )
    if copies_total <= 0:
        return []
    base, extra = divmod(copies_total, total_files)
    order = list(range(total_files))
    random.Random(_augment_seed(action)).shuffle(order)
    extra_indexes = set(order[:extra])
    assignments: list[tuple[str, str, int]] = []
    for index, (source, prefix) in enumerate(entries):
        copies = base + (1 if index in extra_indexes else 0)
        if copies > 0:
            assignments.append((source, prefix, copies))
    return assignments


def _apply_augment_plan(
    plan_datasets: dict[str, dict],
    augment_ratios: dict[str, float] | None,
    sport: str = DEFAULT_SPORT,
) -> dict:
    """基于当前训练集规划数量调整：负比例先减少图片，正比例再生成属性增强副本。"""
    actions = actions_for_sport(sport)
    before = {
        action: sum(
            len(entry["train"].get(action) or []) for entry in plan_datasets.values()
        )
        for action in actions
    }
    recommended = recommended_augment_ratios(before, sport)
    if augment_ratios is None:
        ratios = dict(recommended)
    else:
        ratios = {
            action: _clamp_augment_ratio(augment_ratios.get(action, 0.0))
            for action in actions
        }
    removed = {action: 0 for action in actions}
    for action in actions:
        ratio = ratios.get(action, 0.0)
        if ratio < 0 and before.get(action, 0) > 0:
            removed[action] = _reduce_training_files(plan_datasets, action, ratio)
    added = {action: 0 for action in actions}
    for action in actions:
        ratio = ratios.get(action, 0.0)
        if ratio <= 0 or before.get(action, 0) <= 0:
            continue
        added[action] = sum(
            copies
            for _source, _prefix, copies in _augment_assignments(
                plan_datasets, action, ratio
            )
        )
    after = {
        action: max(
            0,
            before.get(action, 0)
            - removed.get(action, 0)
            + added.get(action, 0),
        )
        for action in actions
    }
    custom = any(
        abs(ratios.get(action, 0.0) - recommended.get(action, 0.0)) > 1e-9
        for action in actions
    )
    return {
        "enabled": any(
            added.get(action, 0) > 0 or removed.get(action, 0) > 0
            for action in actions
        ),
        "max_per_image": MAX_AUGMENT_PER_IMAGE,
        "max_reduce_ratio": MAX_REDUCE_RATIO,
        "recommended_ratios": recommended,
        "ratios": ratios,
        "custom": custom,
        "before": before,
        "removed": removed,
        "added": added,
        "after": after,
    }


def fmt_percent(ratio: Any) -> str:
    """把比例格式化为百分比文本，如 2 -> 200%，0.125 -> 12.5%，-0.2 -> -20%。"""
    try:
        value = float(ratio) * 100.0
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value):
        value = 0.0
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{text or '0'}%"


def augment_lines(augment: dict | None, sport: str = DEFAULT_SPORT) -> list[str]:
    """把训练集数量调整结果整理成中文摘要行。"""
    if not isinstance(augment, dict):
        return []
    ratios = augment.get("ratios") or {}
    before = augment.get("before") or {}
    removed = augment.get("removed") or {}
    added = augment.get("added") or {}
    after = augment.get("after") or {}
    max_per_image = int(augment.get("max_per_image") or MAX_AUGMENT_PER_IMAGE)
    parts: list[str] = []
    for action in actions_for_sport(sport):
        ratio = float(ratios.get(action) or 0.0)
        if abs(ratio) <= 1e-9:
            continue
        if ratio < 0:
            parts.append(
                f"{ACTION_ZH.get(action, action)} {fmt_percent(ratio)}"
                f"（{int(before.get(action) or 0)}→{int(after.get(action) or 0)} 张，"
                f"减少 {int(removed.get(action) or 0)} 张）"
            )
        else:
            parts.append(
                f"{ACTION_ZH.get(action, action)} +{fmt_percent(ratio)}"
                f"（{int(before.get(action) or 0)}→{int(after.get(action) or 0)} 张，"
                f"新增 {int(added.get(action) or 0)} 张）"
            )
    if not parts:
        return []
    return [
        "训练集数量调整（属性增强/减量，仅训练集，"
        f"每张原图最多 +{max_per_image} 个变体）：" + "；".join(parts)
    ]


def _infer_sport(datasets: list[dict], sport: str | None = None) -> str:
    """确定数据集计划使用的运动项目；优先用显式参数，其次取数据集自身的 sport。"""
    if sport:
        return normalize_sport(sport)
    for dataset in datasets or []:
        value = dataset.get("sport")
        if value:
            return normalize_sport(value)
    return DEFAULT_SPORT


def plan_split(
    datasets: list[dict],
    validation_paths: list[str] | tuple[str, ...] | set[str] = (),
    *,
    augment_ratios: dict[str, float] | None = None,
    sport: str | None = None,
) -> dict:
    """按用户指定的验证视频生成训练/验证数据集计划，不修改源数据集。

    - 多个可用数据集：勾选的视频整体进入验证集，其余整体进入训练集；
      某些类别只在验证视频或训练视频里出现时，再按类别补足并写入 warnings；
    - 只有一个可用数据集：无法按视频留出验证集，退化为按类别自动划分（固定规则）；
    - augment_ratios 为训练集各类别的数量调整比例（-1~1）：正数生成属性增强
      副本（每张最多 +1），负数减少该类别训练图片（至少保留 1 张）；
      None 表示按该运动项目的推荐配额自动计算；调整后的数量计入 counts["train"]。
    - sport 指定运动项目（决定使用 3 类还是 5 类）；省略时从数据集的 sport 字段推断。
    """
    sport = _infer_sport(datasets, sport)
    actions = actions_for_sport(sport)
    usable = [
        dataset
        for dataset in datasets
        if dataset.get("usable") is not False
        and int(dataset.get("total") or 0) > 0
        and dataset.get("files")
        and str(dataset.get("path") or "")
    ]
    validation_keys = {
        _path_key(path)
        for path in (validation_paths or [])
        if str(path or "").strip()
    }
    plan_datasets: dict[str, dict] = {}
    for dataset in usable:
        path = str(dataset.get("path") or "")
        if not path or path in plan_datasets:
            continue
        plan_datasets[path] = {
            "name": str(dataset.get("name") or Path(path).name),
            "role": "train",
            "train": {
                action: list((dataset.get("files") or {}).get(action) or [])
                for action in actions
            },
            "val": {action: [] for action in actions},
            "source_total": int(dataset.get("total") or 0),
            "source_counts": {
                action: int((dataset.get("counts") or {}).get(action) or 0)
                for action in actions
            },
            "source_pending": int(dataset.get("pending") or 0),
        }

    warnings: list[str] = []
    if not plan_datasets:
        return {
            "sport": sport,
            "actions": list(actions),
            "mode": "video",
            "validation_videos": [],
            "datasets": {},
            "dataset_info": [],
            "counts": {
                "train": {action: 0 for action in actions},
                "val": {action: 0 for action in actions},
            },
            "augment": None,
            "warnings": ["没有可用的数据集"],
        }

    validation_videos: list[str] = []
    if len(plan_datasets) == 1:
        mode = "random"
        entry = next(iter(plan_datasets.values()))
        entry["role"] = "both"
        warnings.append(
            "只有 1 个可训练数据集，无法按视频留出验证集，已按类别自动划分验证集"
        )
        for index, action in enumerate(actions):
            files = entry["train"][action]
            if not files:
                continue
            if len(files) < 2:
                warnings.append(
                    f"{ACTION_ZH.get(action, action)} 只有 1 张，无法同时分到训练和验证，已放入训练集"
                )
                continue
            rng = random.Random(SPLIT_SEED * 1000 + index)
            rng.shuffle(files)
            val_count = max(1, min(len(files) - 1, round(len(files) * FALLBACK_VAL_RATIO)))
            entry["val"][action] = files[:val_count]
            entry["train"][action] = files[val_count:]
    else:
        mode = "video"
        for path, entry in plan_datasets.items():
            if _path_key(path) in validation_keys:
                entry["role"] = "val"
                validation_videos.append(path)
                for action in actions:
                    entry["val"][action] = entry["train"][action]
                    entry["train"][action] = []

        # 没有选验证视频，或选满了所有视频（没有训练视频）时，不做补位，
        # 让 plan_problem 明确提示用户调整选择。
        if validation_videos and len(validation_videos) < len(plan_datasets):
            action_totals = {
                action: sum(
                    len(entry[split][action])
                    for entry in plan_datasets.values()
                    for split in ("train", "val")
                )
                for action in actions
            }
            # 按视频划分后，个别类别可能只出现在训练视频或验证视频里：按类别补足。
            for index, action in enumerate(actions):
                total_action = action_totals[action]
                if total_action <= 0:
                    continue
                has_train = any(entry["train"][action] for entry in plan_datasets.values())
                has_val = any(entry["val"][action] for entry in plan_datasets.values())
                if total_action == 1:
                    if not has_train:
                        _move_files(
                            plan_datasets, action, "val", "train", 1,
                            random.Random(SPLIT_SEED * 1000 + 100 + index),
                        )
                    warnings.append(
                        f"{ACTION_ZH.get(action, action)} 只有 1 张，无法同时分到训练和验证，已放入训练集"
                    )
                elif not has_val:
                    count = max(1, min(total_action - 1, round(total_action * FALLBACK_VAL_RATIO)))
                    moved = _move_files(
                        plan_datasets, action, "train", "val", count,
                        random.Random(SPLIT_SEED * 1000 + 100 + index),
                    )
                    if moved:
                        warnings.append(
                            f"{ACTION_ZH.get(action, action)}：验证视频里没有这个类别，"
                            f"已从训练视频抽 {moved} 张补到验证集"
                        )
                elif not has_train:
                    count = max(
                        1,
                        min(
                            total_action - 1,
                            total_action - round(total_action * FALLBACK_VAL_RATIO),
                        ),
                    )
                    moved = _move_files(
                        plan_datasets, action, "val", "train", count,
                        random.Random(SPLIT_SEED * 1000 + 100 + index),
                    )
                    if moved:
                        warnings.append(
                            f"{ACTION_ZH.get(action, action)}：训练视频里没有这个类别，"
                            f"已从验证视频抽 {moved} 张补到训练集"
                        )

    counts = {
        "train": {action: 0 for action in actions},
        "val": {action: 0 for action in actions},
    }
    for entry in plan_datasets.values():
        for split in ("train", "val"):
            for action in actions:
                counts[split][action] += len(entry[split][action])

    augment = _apply_augment_plan(plan_datasets, augment_ratios, sport)
    counts["train"] = dict(augment["after"])

    dataset_info = []
    for path, entry in plan_datasets.items():
        dataset_info.append({
            "name": entry["name"],
            "path": path,
            "role": entry["role"],
            "total": entry["source_total"],
            "counts": entry["source_counts"],
            "pending": entry["source_pending"],
        })

    result = {
        "sport": sport,
        "actions": list(actions),
        "mode": mode,
        "validation_videos": validation_videos,
        "datasets": plan_datasets,
        "dataset_info": dataset_info,
        "counts": counts,
        "augment": augment,
        "warnings": warnings,
    }
    return result


# ======================================================================
# 训练目录 / 持久化训练数据集
# ======================================================================
def _new_timestamp_dir(base: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = base / stamp
    index = 2
    while candidate.exists():
        candidate = base / f"{stamp}_{index}"
        index += 1
    return candidate


def training_sport_dir(
    output_root: str | Path,
    sport: str = DEFAULT_SPORT,
) -> Path:
    """单个运动项目的训练工作目录：{output}/training/<sport>。"""
    return Path(output_root) / TRAIN_ROOT_DIRNAME / normalize_sport(sport)


def new_run_dir(output_root: str | Path, sport: str = DEFAULT_SPORT) -> Path:
    """每次训练一个独立目录：{output}/training/<sport>/YYYYMMDD_HHMMSS[_2]。"""
    return _new_timestamp_dir(training_sport_dir(output_root, sport))


def training_prepare_dir(
    output_root: str | Path,
    sport: str = DEFAULT_SPORT,
) -> Path:
    """整理日志根目录：{output}/training/<sport>/prepare。"""
    return training_sport_dir(output_root, sport) / PREPARE_DIRNAME


def new_prepare_dir(output_root: str | Path, sport: str = DEFAULT_SPORT) -> Path:
    """整理日志目录：{output}/training/<sport>/prepare/YYYYMMDD_HHMMSS[_2]。"""
    return _new_timestamp_dir(training_prepare_dir(output_root, sport))


def prepared_dataset_dir(
    output_root: str | Path,
    sport: str = DEFAULT_SPORT,
) -> Path:
    """持久化训练数据集目录：{output}/training/<sport>/dataset。"""
    return training_sport_dir(output_root, sport) / PREPARED_DATASET_DIRNAME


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


def _augment_image(source: Path, variant: int, seed: int):
    """生成一个属性扰动副本（亮度/对比度/饱和度/色相/伽马/轻微模糊/噪点）。

    只做光度与轻微模糊变化，不裁剪、不改变姿态和构图，避免破坏动作语义。
    """
    import cv2
    import numpy as np

    try:
        data = np.fromfile(str(source), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None
    if image is None or image.size == 0:
        return None
    rng = np.random.default_rng(seed)
    strength = 1.0 if variant <= 1 else 1.25
    brightness = float(rng.uniform(-18.0, 18.0) * strength)
    contrast = 1.0 + float(rng.uniform(-0.12, 0.12) * strength)
    saturation = 1.0 + float(rng.uniform(-0.15, 0.15) * strength)
    hue_shift = float(rng.uniform(-3.0, 3.0) * strength)
    gamma = 1.0 + float(rng.uniform(-0.10, 0.10) * strength)
    blur = (
        float(rng.uniform(0.0, 0.6) * strength)
        if variant > 1
        else float(rng.uniform(0.0, 0.3))
    )
    noise = float(rng.uniform(1.0, 3.0) * strength)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = np.mod(hsv[..., 0] + hue_shift, 180.0)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0.0, 255.0)
    bgr = cv2.cvtColor(
        np.clip(hsv, 0.0, 255.0).astype(np.uint8), cv2.COLOR_HSV2BGR
    ).astype(np.float32)
    bgr = (bgr - 127.5) * contrast + 127.5 + brightness
    bgr = np.clip(bgr, 0.0, 255.0)
    bgr = np.power(bgr / 255.0, gamma) * 255.0
    if blur > 0.05:
        bgr = cv2.GaussianBlur(bgr, (0, 0), blur)
    if noise > 0:
        bgr = bgr + rng.normal(0.0, noise, bgr.shape)
    return np.clip(bgr, 0.0, 255.0).astype(np.uint8)


def _write_augmented_image(target: Path, image) -> bool:
    import cv2

    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return False
    try:
        encoded.tofile(str(target))
        return True
    except OSError:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def materialize_dataset(
    plan: dict,
    dataset_dir: str | Path,
    progress=None,
) -> tuple[Path, dict]:
    """把计划里的图片硬链接（失败时复制）到 dataset_dir/{train,val}/<action>/，
    并为训练集按比例生成属性增强副本或减少图片（仅写入整理结果，不改源图片）。
    """
    dataset_dir = Path(dataset_dir)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    sport = normalize_sport(plan.get("sport") or DEFAULT_SPORT)
    actions = actions_for_sport(sport)
    augment = plan.get("augment") or {}
    augment_ratios = augment.get("ratios") or {}
    augment_jobs: list[tuple[str, str, str, int]] = []
    for action in actions:
        ratio = float(augment_ratios.get(action) or 0.0)
        if ratio <= 0:
            continue
        for source, prefix, copies in _augment_assignments(
            plan.get("datasets") or {}, action, ratio
        ):
            augment_jobs.append((action, source, prefix, copies))
    original_total = sum(
        len(entry[split][action])
        for entry in plan.get("datasets", {}).values()
        for split in ("train", "val")
        for action in actions
    )
    augment_total = sum(copies for _action, _source, _prefix, copies in augment_jobs)
    removed_total = sum(
        int(value or 0) for value in (augment.get("removed") or {}).values()
    )
    total = original_total + augment_total
    done = 0
    linked = 0
    copied = 0
    missing = 0
    failed = 0
    augmented = 0
    augment_failed = 0
    actual = {
        "train": {action: 0 for action in actions},
        "val": {action: 0 for action in actions},
    }

    for entry in plan["datasets"].values():
        prefix = _safe_name(entry["name"].removesuffix("_dataset"))
        for split in ("train", "val"):
            for action in actions:
                files = entry[split].get(action) or []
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

    for action, source_text, prefix, copies in augment_jobs:
        source_path = Path(source_text)
        target_dir = dataset_dir / "train" / action
        target_dir.mkdir(parents=True, exist_ok=True)
        for variant in range(1, copies + 1):
            seed = zlib.crc32(
                f"{AUGMENT_SEED}:{action}:{source_text}:{variant}".encode(
                    "utf-8", errors="replace"
                )
            ) & 0xFFFFFFFF
            image = _augment_image(source_path, variant, seed)
            filename = f"{prefix}__aug{variant}__{source_path.stem}.jpg"
            target = _next_target(target_dir, filename)
            if image is not None and _write_augmented_image(target, image):
                augmented += 1
                actual["train"][action] += 1
            else:
                augment_failed += 1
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
        "removed": removed_total,
        "augmented": augmented,
        "augment_failed": augment_failed,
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


def counts_problem(
    train_counts: dict | None,
    val_counts: dict | None,
    sport: str = DEFAULT_SPORT,
) -> str | None:
    """检查训练/验证图片数能否训练；没问题返回 None，否则返回中文原因。"""
    train_counts = train_counts or {}
    val_counts = val_counts or {}
    actions = actions_for_sport(sport)
    train_classes = [
        action for action in actions if int(train_counts.get(action, 0) or 0) > 0
    ]
    train_total = sum(int(train_counts.get(action, 0) or 0) for action in actions)
    val_total = sum(int(val_counts.get(action, 0) or 0) for action in actions)
    if len(train_classes) < 2 or train_total < MIN_TOTAL_IMAGES:
        return f"训练集至少需要 2 个类别、{MIN_TOTAL_IMAGES} 张图片"
    if val_total <= 0:
        return "验证集没有图片，请至少勾选一个验证视频"
    return None


def plan_problem(plan: dict | None) -> str | None:
    """检查划分结果能否生成训练数据集；没问题返回 None，否则返回中文原因。"""
    if not plan:
        return "没有可用的数据集"
    plan_datasets = plan.get("datasets") or {}
    dataset_info = plan.get("dataset_info") or []
    if not plan_datasets and not dataset_info:
        return "没有可用的数据集"
    if plan.get("mode") == "video":
        if not (plan.get("validation_videos") or []):
            return "请至少勾选一个验证视频"
        if plan_datasets:
            has_train = any(
                entry.get("role") == "train" for entry in plan_datasets.values()
            )
        else:
            has_train = any(item.get("role") == "train" for item in dataset_info)
        if not has_train:
            return "至少保留一个训练视频"
    counts = plan.get("counts") or {}
    return counts_problem(
        counts.get("train"), counts.get("val"), plan.get("sport") or DEFAULT_SPORT
    )


def _validate_plan(plan: dict) -> None:
    problem = plan_problem(plan)
    if problem:
        raise RuntimeError(problem)


def build_prepared_dataset(
    output_root: str | Path,
    validation_paths: list[str] | tuple[str, ...] | set[str] = (),
    progress=None,
    *,
    augment_ratios: dict[str, float] | None = None,
    sport: str = DEFAULT_SPORT,
) -> tuple[Path, dict]:
    """按指定验证视频整理并持久化指定运动项目的训练数据集，随后训练直接复用。

    先写到同目录临时文件夹，全部完成后再整体换名为
    {output}/training_data/<sport>。
    """
    root = _resolved_path(output_root)
    sport = normalize_sport(sport)
    final_dir = prepared_dataset_dir(root, sport)
    usable = [
        dataset
        for dataset in scan_datasets(root, sport)
        if dataset.get("usable")
    ]
    if not usable:
        raise RuntimeError(
            "没有可用的训练数据集：请先把视频导出到 "
            f"{dataset_root(root, sport)}（{sport_label(sport)}）。"
        )
    plan = plan_split(
        usable,
        validation_paths=validation_paths,
        augment_ratios=augment_ratios,
        sport=sport,
    )
    _validate_plan(plan)

    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists() and not final_dir.is_dir():
        raise RuntimeError(f"训练数据集路径被同名文件占用：{final_dir}")
    tmp_dir = final_dir.parent / (
        f".{final_dir.name}.building-{os.getpid()}-{time.time_ns()}"
    )
    try:
        _, stats = materialize_dataset(plan, tmp_dir, progress=progress)
        problem = counts_problem(stats["train"], stats["val"], sport)
        if problem:
            raise RuntimeError(f"整理后的数据集无法训练：{problem}")
        meta = {
            "version": PREPARED_META_VERSION,
            "sport": sport,
            "actions": list(actions_for_sport(sport)),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "output_root": str(root),
            "dataset_dir": str(final_dir),
            "mode": plan["mode"],
            "validation_videos": list(plan.get("validation_videos") or []),
            "datasets": _plain(plan["dataset_info"]),
            "planned_train": _plain(plan["counts"]["train"]),
            "planned_val": _plain(plan["counts"]["val"]),
            "train": _plain(stats["train"]),
            "val": _plain(stats["val"]),
            "linked": stats["linked"],
            "copied": stats["copied"],
            "missing": stats["missing"],
            "failed": stats["failed"],
            "removed": stats["removed"],
            "augmented": stats["augmented"],
            "augment_failed": stats["augment_failed"],
            "warnings": list(plan.get("warnings") or []),
        }
        if plan.get("augment") is not None:
            meta["augment"] = _plain(plan["augment"])
        _write_json(tmp_dir / PREPARED_META_FILENAME, meta)

        backup_dir: Path | None = None
        if final_dir.exists():
            backup_dir = final_dir.parent / (
                f".{final_dir.name}.old-{time.time_ns()}"
            )
            final_dir.rename(backup_dir)
        try:
            tmp_dir.rename(final_dir)
        except BaseException:
            if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
                try:
                    backup_dir.rename(final_dir)
                except OSError:
                    pass
            raise
        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)
        return final_dir, meta
    except BaseException:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _load_prepared_meta(
    dataset_dir: str | Path,
    sport: str | None = None,
) -> dict | None:
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        return None
    if not (dataset_dir / "train").is_dir() or not (dataset_dir / "val").is_dir():
        return None
    meta_path = dataset_dir / PREPARED_META_FILENAME
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    try:
        version = int(meta.get("version") or 0)
    except (TypeError, ValueError):
        return None
    if version != PREPARED_META_VERSION:
        return None
    if not isinstance(meta.get("train"), dict) or not isinstance(meta.get("val"), dict):
        return None
    meta_sport = normalize_sport(meta.get("sport") or DEFAULT_SPORT)
    if sport is not None and normalize_sport(sport) != meta_sport:
        return None
    if sum(int(value or 0) for value in meta["train"].values()) <= 0:
        return None
    if sum(int(value or 0) for value in meta["val"].values()) <= 0:
        return None
    # 防止混入旧类别目录/统计（例如旧版 train/pick_ball 或羽毛球 5 类残留）。
    allowed = set(actions_for_sport(meta_sport))
    for split in ("train", "val"):
        if any(str(action) not in allowed for action in meta[split]):
            return None
        try:
            classes = {
                path.name for path in (dataset_dir / split).iterdir() if path.is_dir()
            }
        except OSError:
            return None
        if any(name not in allowed for name in classes):
            return None
    meta = dict(meta)
    meta["sport"] = meta_sport
    meta["actions"] = list(actions_for_sport(meta_sport))
    meta["dataset_dir"] = str(dataset_dir)
    meta["datasets"] = list(meta.get("datasets") or [])
    meta["validation_videos"] = list(meta.get("validation_videos") or [])
    meta["warnings"] = list(meta.get("warnings") or [])
    return meta


def load_prepared_dataset(
    output_root: str | Path,
    sport: str = DEFAULT_SPORT,
) -> dict | None:
    """读取指定运动项目已整理的持久化训练数据集信息；不存在/不完整返回 None。"""
    return _load_prepared_meta(
        prepared_dataset_dir(_resolved_path(output_root), sport),
        sport,
    )


def delete_prepared_dataset(
    output_root: str | Path,
    sport: str = DEFAULT_SPORT,
) -> bool:
    """删除指定运动项目已整理的训练数据集（不删除导出数据集源数据）。"""
    path = prepared_dataset_dir(_resolved_path(output_root), sport)
    if not path.exists():
        return False
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return True


# ======================================================================
# 旧版训练目录迁移（复制到新结构，不修改旧目录）
# ======================================================================
_LEGACY_RUN_DIR_RE = re.compile(r"^\d{8}_\d{6}(?:_\d+)?$")


def _copy_tree_if_absent(
    source: Path,
    target: Path,
    *,
    ignore_caches: bool = False,
) -> bool:
    """复制目录到不存在的新位置；先写到临时目录再改名，避免半成品。"""
    if not source.is_dir() or target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.parent / f".{target.name}.copying-{os.getpid()}-{time.time_ns()}"
    ignore = (
        shutil.ignore_patterns("*.cache", ".building-*", ".old-*")
        if ignore_caches
        else None
    )
    try:
        shutil.copytree(source, tmp_target, ignore=ignore)
        tmp_target.rename(target)
        return True
    except BaseException:
        shutil.rmtree(tmp_target, ignore_errors=True)
        raise


def _normalize_migrated_dataset_meta(dataset_dir: Path, sport: str) -> None:
    """把复制过来的旧版有效整理结果 meta 升级到当前版本。

    乒乓球旧版 v3/v4 仍为 5 类，可直接升级；羽毛球只接受当前 v5（3 类），
    旧 v4 是合并前的 5 类结果，保持原样让界面提示重新整理，避免误用。
    """
    meta_path = dataset_dir / PREPARED_META_FILENAME
    if not meta_path.is_file():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(meta, dict):
        return
    sport = normalize_sport(sport)
    try:
        version = int(meta.get("version") or 0)
    except (TypeError, ValueError):
        return
    if meta.get("sport") and normalize_sport(meta.get("sport")) != sport:
        return
    allowed = set(actions_for_sport(sport))
    train = meta.get("train")
    val = meta.get("val")
    if not isinstance(train, dict) or not isinstance(val, dict):
        return
    if any(str(action) not in allowed for action in train):
        return
    if any(str(action) not in allowed for action in val):
        return
    for split in ("train", "val"):
        try:
            classes = {
                path.name
                for path in (dataset_dir / split).iterdir()
                if path.is_dir()
            }
        except OSError:
            return
        if not classes or any(name not in allowed for name in classes):
            return
    if sport == SPORT_BADMINTON:
        if version != PREPARED_META_VERSION:
            return
    elif version not in (PREPARED_META_VERSION, 3, 4):
        return
    meta["version"] = PREPARED_META_VERSION
    meta["sport"] = sport
    meta["actions"] = list(actions_for_sport(sport))
    meta["dataset_dir"] = str(dataset_dir)
    try:
        _write_json(meta_path, meta)
    except OSError:
        pass


def migrate_legacy_training_layout(output_root: str | Path) -> dict[str, list[str]]:
    """把旧目录复制到 training/<sport>/{dataset,prepare,<时间>}，原目录保留。

    兼容：
    - 上一版两套目录：training_data/<sport>、training_prepare/<sport>/<时间>；
    - 更早单项目根目录：training_data、training_prepare/<时间>、training/<时间>，
      这些历史数据按乒乓球处理，复制到 training/table_tennis/ 下。
    已存在的目标不会被覆盖；返回复制与失败记录。
    """
    root = _resolved_path(output_root)
    copied: list[str] = []
    errors: list[str] = []

    def migrate_dataset(source: Path, sport: str) -> None:
        target = prepared_dataset_dir(root, sport)
        if not source.is_dir() or target.exists():
            return
        if not (source / "train").is_dir() or not (source / "val").is_dir():
            return
        try:
            if _copy_tree_if_absent(source, target, ignore_caches=True):
                _normalize_migrated_dataset_meta(target, sport)
                copied.append(f"{source} -> {target}")
        except OSError as exc:
            errors.append(f"{source}: {exc}")

    def migrate_prepare(source: Path, sport: str) -> None:
        if not source.is_dir() or not _LEGACY_RUN_DIR_RE.match(source.name):
            return
        target = training_prepare_dir(root, sport) / source.name
        if target.exists():
            return
        try:
            if _copy_tree_if_absent(source, target):
                copied.append(f"{source} -> {target}")
        except OSError as exc:
            errors.append(f"{source}: {exc}")

    def migrate_run(source: Path, sport: str) -> None:
        if not source.is_dir() or not _LEGACY_RUN_DIR_RE.match(source.name):
            return
        target = training_sport_dir(root, sport) / source.name
        if target.exists():
            return
        try:
            if _copy_tree_if_absent(source, target):
                copied.append(f"{source} -> {target}")
        except OSError as exc:
            errors.append(f"{source}: {exc}")

    # 上一版按运动项目分开的 training_data/<sport> 与 training_prepare/<sport>。
    for sport in SPORTS:
        migrate_dataset(root / "training_data" / sport, sport)
        sport_prepare = root / "training_prepare" / sport
        if sport_prepare.is_dir():
            try:
                children = sorted(sport_prepare.iterdir(), key=lambda p: p.name)
            except OSError:
                children = []
            for child in children:
                migrate_prepare(child, sport)

    # 更早的单项目（乒乓球）根目录数据：按乒乓球复制。
    migrate_dataset(root / "training_data", SPORT_TABLE_TENNIS)
    legacy_prepare = root / "training_prepare"
    if legacy_prepare.is_dir():
        try:
            children = sorted(legacy_prepare.iterdir(), key=lambda p: p.name)
        except OSError:
            children = []
        for child in children:
            if child.name in SPORTS:
                continue
            migrate_prepare(child, SPORT_TABLE_TENNIS)
    legacy_training = root / TRAIN_ROOT_DIRNAME
    if legacy_training.is_dir():
        try:
            children = sorted(legacy_training.iterdir(), key=lambda p: p.name)
        except OSError:
            children = []
        for child in children:
            if child.name in SPORTS:
                continue
            if child.name in {PREPARED_DATASET_DIRNAME, PREPARE_DIRNAME}:
                continue
            migrate_run(child, SPORT_TABLE_TENNIS)

    return {"copied": copied, "errors": errors}


_MIGRATED_TRAINING_ROOTS: set[str] = set()


def ensure_training_layout(output_root: str | Path) -> dict[str, list[str]]:
    """每个输出根目录只在当前进程里尝试迁移一次；有错误时下次可重试。"""
    root = _resolved_path(output_root)
    key = os.path.normcase(str(root))
    if key in _MIGRATED_TRAINING_ROOTS:
        return {"copied": [], "errors": []}
    result = migrate_legacy_training_layout(root)
    if not result["errors"]:
        _MIGRATED_TRAINING_ROOTS.add(key)
    return result


def _counts_text(counts: dict | None, sport: str = DEFAULT_SPORT) -> str:
    counts = counts or {}
    total = sum(int(value or 0) for value in counts.values())
    parts = []
    for action in actions_for_sport(sport):
        count = int(counts.get(action, 0) or 0)
        if count > 0:
            percent = f"{count * 100.0 / total:.1f}%" if total > 0 else "0.0%"
            parts.append(f"{ACTION_ZH.get(action, action)} {count}（{percent}）")
    return " · ".join(parts) if parts else "无"


def _log_plan(
    emitter: _Emitter,
    plan: dict,
    stats: dict | None = None,
) -> None:
    sport = normalize_sport(plan.get("sport") or DEFAULT_SPORT)
    actions = actions_for_sport(sport)
    emitter.log("参与训练的数据集：")
    for item in plan.get("dataset_info") or []:
        role = item.get("role")
        role_text = (
            "验证视频" if role == "val"
            else "训练视频" if role == "train"
            else "唯一数据集"
        )
        detail = " ".join(
            f"{ACTION_ZH.get(action, action)}{item['counts'].get(action, 0)}"
            for action in actions
            if item["counts"].get(action, 0) > 0
        )
        extra = f"，未整理 {item['pending']} 张" if item.get("pending") else ""
        emitter.log(f"  [{role_text}] {item['name']}：{item['total']} 张（{detail}）{extra}")
    if plan.get("mode") == "video":
        val_count = len(plan.get("validation_videos") or [])
        train_count = sum(
            1 for item in plan.get("dataset_info") or [] if item.get("role") == "train"
        )
        emitter.log(
            f"划分方式：按视频指定验证集（验证视频 {val_count} 个，训练视频 {train_count} 个）"
        )
    else:
        emitter.log("划分方式：只有 1 个数据集，按类别自动划分验证集")
    train_counts = plan["counts"]["train"]
    val_counts = plan["counts"]["val"]
    emitter.log(
        f"训练集 {sum(train_counts.values())} 张：{_counts_text(train_counts, sport)}"
    )
    emitter.log(
        f"验证集 {sum(val_counts.values())} 张：{_counts_text(val_counts, sport)}"
    )
    for line in augment_lines(plan.get("augment"), sport):
        emitter.log(line)
    if stats is not None:
        emitter.log(
            f"数据集写入：硬链接 {stats['linked']} 张，复制 {stats['copied']} 张"
            + (f"，减少 {stats['removed']} 张" if stats.get("removed") else "")
            + (f"，属性增强 {stats['augmented']} 张" if stats.get("augmented") else "")
            + (f"，缺失 {stats['missing']} 张" if stats["missing"] else "")
            + (f"，写入失败 {stats['failed']} 张" if stats["failed"] else "")
            + (
                f"，增强失败 {stats['augment_failed']} 张"
                if stats.get("augment_failed")
                else ""
            )
        )
    for warning in plan.get("warnings") or []:
        emitter.log(f"提示：{warning}", level="warning")


def _log_prepared_info(emitter: _Emitter, meta: dict) -> None:
    sport = normalize_sport(meta.get("sport") or DEFAULT_SPORT)
    emitter.log(
        f"使用已整理的训练数据集：{meta['dataset_dir']}"
        + (f"（整理时间 {meta['created_at']}）" if meta.get("created_at") else "")
    )
    datasets = meta.get("datasets") or []
    if meta.get("mode") == "video":
        val_names = [
            str(item.get("name") or "") for item in datasets if item.get("role") == "val"
        ]
        train_names = [
            str(item.get("name") or "") for item in datasets if item.get("role") == "train"
        ]
        emitter.log("验证视频：" + ("、".join(name for name in val_names if name) or "无"))
        emitter.log("训练视频：" + ("、".join(name for name in train_names if name) or "无"))
    else:
        emitter.log("划分方式：只有 1 个数据集，按类别自动划分验证集")
    emitter.log(
        f"训练集 {sum(meta['train'].values())} 张：{_counts_text(meta['train'], sport)}"
    )
    emitter.log(
        f"验证集 {sum(meta['val'].values())} 张：{_counts_text(meta['val'], sport)}"
    )
    for line in augment_lines(meta.get("augment"), sport):
        emitter.log(line)
    for warning in meta.get("warnings") or []:
        emitter.log(f"提示：{warning}", level="warning")


# ======================================================================
# 训练
# ======================================================================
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


def _numeric(value: Any) -> float | None:
    try:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "item"):
            value = value.item()
        number = float(value)
    except (TypeError, ValueError, RuntimeError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _fmt_metric_number(value: Any, fmt: str) -> str | None:
    number = _numeric(value)
    if number is None:
        return None
    return format(number, fmt)


def _metric_snapshot(metrics: Any) -> dict[str, float]:
    """提取指标里的数值字段，供 summary 记录最佳轮次的验证结果。"""
    snapshot: dict[str, float] = {}
    if not isinstance(metrics, dict):
        return snapshot
    for key, value in metrics.items():
        number = _numeric(value)
        if number is not None:
            snapshot[str(key)] = number
    return snapshot


def macro_f1_from_confusion(rows: Any) -> float | None:
    """由多分类混淆矩阵计算 Macro-F1。

    矩阵第 i 行第 j 列计数含义不限（行=真实或行=预测均可），
    对角线为各类 TP；每个类别 F1 = 2*TP / (行和+列和)，无样本的类别记 0。
    """
    try:
        if hasattr(rows, "tolist"):
            rows = rows.tolist()
        size = len(rows)
        if size <= 0:
            return None
        total = 0.0
        for index in range(size):
            row = rows[index]
            if len(row) != size:
                return None
            tp = float(row[index])
            row_sum = 0.0
            col_sum = 0.0
            for other in range(size):
                row_sum += float(row[other])
                col_sum += float(rows[other][index])
            denominator = row_sum + col_sum
            total += (2.0 * tp / denominator) if denominator > 0 else 0.0
        return total / size
    except (TypeError, ValueError, IndexError):
        return None


def metrics_line(prefix: str, metrics: dict | None) -> str:
    """把每轮验证/训练指标整理成一行日志，保留更多训练细节。"""
    metrics = metrics or {}
    parts = [prefix]

    def add(label: str, value: Any, fmt: str) -> None:
        text = _fmt_metric_number(value, fmt)
        if text is not None:
            parts.append(f"{label} {text}")

    add("train_loss", metrics.get("train/loss"), ".4f")
    add("val_loss", metrics.get("val/loss"), ".4f")
    top1 = _numeric(metrics.get("metrics/accuracy_top1"))
    if top1 is not None:
        parts.append(f"Top-1 {top1 * 100:.2f}%")
    macro_f1 = _numeric(metrics.get("metrics/macro_f1"))
    if macro_f1 is not None:
        parts.append(f"Macro-F1 {macro_f1 * 100:.2f}%")
    top5 = _numeric(metrics.get("metrics/accuracy_top5"))
    if top5 is not None:
        parts.append(f"Top-5 {top5 * 100:.2f}%")
    add("lr", metrics.get("lr/pg0"), ".6g")
    seconds = _fmt_metric_number(metrics.get("epoch_time"), ".1f")
    if seconds is not None:
        parts.append(f"用时 {seconds}s")
    return " · ".join(parts)


def _top1_fitness_trainer():
    """返回 Top-1 作为 fitness 的分类 Trainer，并额外保留 Macro-F1 最佳权重。

    Ultralytics 默认 fitness=(Top-1+Top-5)/2；类别较少时 Top-5 很快饱和，
    其波动会掩盖 Top-1 差异，影响 best.pt 选择与早停，因此这里改为仅用 Top-1。
    每个 epoch 仍会计算验证集 Macro-F1，并把 Macro-F1 最高的一轮保存为
    best_macro_f1.pt，两个最佳权重互不覆盖。
    """
    from copy import copy

    import torch
    from ultralytics.models.yolo.classify.train import ClassificationTrainer
    from ultralytics.models.yolo.classify.val import ClassificationValidator
    from ultralytics.utils.metrics import ClassifyMetrics

    class Top1ClassifyMetrics(ClassifyMetrics):
        def __init__(self) -> None:
            super().__init__()
            self.macro_f1 = 0.0

        @property
        def fitness(self) -> float:
            return float(self.top1)

    class Top1ClassificationValidator(ClassificationValidator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.metrics = Top1ClassifyMetrics()

        def get_stats(self) -> dict[str, float]:
            stats = super().get_stats()
            macro_f1 = 0.0
            if self.pred and self.targets:
                preds = torch.cat(self.pred)[:, 0].reshape(-1).to(torch.long).cpu()
                targets = torch.cat(self.targets).reshape(-1).to(torch.long).cpu()
                if preds.numel() == targets.numel() and targets.numel() > 0:
                    valid = (targets >= 0) & (preds >= 0)
                    targets = targets[valid]
                    preds = preds[valid]
                    if targets.numel() > 0:
                        nc = int(getattr(self, "nc", 0) or 0)
                        nc = max(
                            nc,
                            int(targets.max().item()) + 1,
                            int(preds.max().item()) + 1,
                        )
                        counts = [0] * (nc * nc)
                        for cell in (targets * nc + preds).tolist():
                            counts[cell] += 1
                        matrix = [
                            counts[row * nc : (row + 1) * nc] for row in range(nc)
                        ]
                        value = macro_f1_from_confusion(matrix)
                        if value is not None:
                            macro_f1 = value
            self.metrics.macro_f1 = macro_f1
            stats["metrics/macro_f1"] = macro_f1
            return stats

    class Top1ClassificationTrainer(ClassificationTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.best_top1 = -1.0
            self.best_top1_epoch = 0
            self.best_top1_metrics: dict[str, float] = {}
            self.best_macro_f1 = -1.0
            self.best_macro_f1_epoch = 0
            self.best_macro_f1_metrics: dict[str, float] = {}
            self.best_macro_path = Path(self.wdir) / "best_macro_f1.pt"

        def get_validator(self):
            return Top1ClassificationValidator(
                self.test_loader,
                self.save_dir,
                args=copy(self.args),
                _callbacks=self.callbacks,
            )

        def save_model(self):
            saved = super().save_model()
            if not saved:
                return saved
            metrics = _metric_snapshot(getattr(self, "metrics", None))
            epoch = int(getattr(self, "epoch", 0)) + 1
            top1 = _numeric(metrics.get("metrics/accuracy_top1"))
            if top1 is not None and top1 > self.best_top1:
                self.best_top1 = top1
                self.best_top1_epoch = epoch
                self.best_top1_metrics = metrics
            macro_f1 = _numeric(metrics.get("metrics/macro_f1"))
            if macro_f1 is not None and macro_f1 > self.best_macro_f1:
                self.best_macro_f1 = macro_f1
                self.best_macro_f1_epoch = epoch
                self.best_macro_f1_metrics = metrics
                # super().save_model() 刚把当前轮 EMA 权重写入 last.pt，
                # 复制一份作为 Macro-F1 最佳权重，训练结束后再剥离优化器状态。
                shutil.copyfile(self.last, self.best_macro_path)
            return saved

    return Top1ClassificationTrainer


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
        accumulate = int(
            job.get("accumulate")
            if job.get("accumulate") is not None
            else DEFAULT_ACCUMULATE
        )
    except (TypeError, ValueError):
        accumulate = DEFAULT_ACCUMULATE
    accumulate = max(1, min(64, accumulate))
    # Ultralytics 通过 nominal batch size (nbs) 控制梯度累积：
    # 内部 accumulate = round(nbs / batch)，这里让有效批大小 = batch * accumulate。
    nbs = batch * accumulate
    try:
        lr0 = float(job.get("lr0") if job.get("lr0") is not None else DEFAULT_LR0)
    except (TypeError, ValueError):
        lr0 = DEFAULT_LR0
    if lr0 <= 0:
        lr0 = DEFAULT_LR0
    lr0 = min(lr0, 1.0)
    try:
        dropout = float(
            job.get("dropout") if job.get("dropout") is not None else DEFAULT_DROPOUT
        )
    except (TypeError, ValueError):
        dropout = DEFAULT_DROPOUT
    dropout = max(0.0, min(0.9, dropout))
    try:
        weight_decay = float(
            job.get("weight_decay")
            if job.get("weight_decay") is not None
            else DEFAULT_WEIGHT_DECAY
        )
    except (TypeError, ValueError):
        weight_decay = DEFAULT_WEIGHT_DECAY
    weight_decay = max(0.0, min(1.0, weight_decay))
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
        f"开始训练：epochs={epochs} imgsz={imgsz} batch={batch} "
        f"accumulate={accumulate} nbs={nbs} optimizer={OPTIMIZER} "
        f"lr0={lr0:g} dropout={dropout:g} weight_decay={weight_decay:g} "
        f"patience={patience} workers={workers} cos_lr={cos_lr} "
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

    def on_fit_epoch_end(trainer) -> None:
        raw_metrics = _plain(getattr(trainer, "metrics", {}) or {})
        epoch = int(getattr(trainer, "epoch", 0))
        epochs_total = int(getattr(trainer, "epochs", epochs))
        # 训练循环里 trainer.epoch 与 on_train_epoch_end 记录的一致；
        # final_eval 会把 epoch 再 +1 后重跑这个回调，用来验证最佳模型。
        if getattr(trainer, "_arc_train_epoch", None) != epoch:
            emitter.log(metrics_line("最佳模型验证", raw_metrics))
            return
        if epoch >= epochs_total:
            return
        metrics = dict(raw_metrics)
        tloss = getattr(trainer, "tloss", None)
        if isinstance(tloss, dict):
            for key, value in tloss.items():
                number = _numeric(value)
                if number is not None:
                    metrics[f"train/{key}"] = number
        lr_values = getattr(trainer, "lr", None)
        if isinstance(lr_values, dict):
            for key, value in lr_values.items():
                number = _numeric(value)
                if number is not None:
                    metrics[str(key)] = number
        epoch_time = _numeric(getattr(trainer, "epoch_time", None))
        if epoch_time is not None:
            metrics["epoch_time"] = epoch_time
        metrics = _plain(metrics)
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
            emitter.log(f"训练循环结束，Top-1 最佳权重：{best}")
        macro_best = Path(getattr(trainer, "best_macro_path", "") or "")
        if macro_best.is_file():
            emitter.log(f"训练循环结束，Macro-F1 最佳权重：{macro_best}")

    # 在 on_train_epoch_end 里打一个标记，供 on_fit_epoch_end 区分训练循环与 final_eval。
    def mark_train_epoch(trainer) -> None:
        trainer._arc_train_epoch = int(getattr(trainer, "epoch", 0))

    model.add_callback("on_train_epoch_end", mark_train_epoch)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_end", on_train_end)

    trainer_cls = _top1_fitness_trainer()
    results = model.train(
        trainer=trainer_cls,
        data=str(dataset_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        nbs=nbs,
        device=device,
        workers=workers,
        project=str(job["run_dir"]),
        name="train",
        exist_ok=True,
        pretrained=True,
        optimizer=OPTIMIZER,
        lr0=lr0,
        dropout=dropout,
        weight_decay=weight_decay,
        patience=patience,
        seed=TRAIN_SEED,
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

    macro_best = Path(getattr(trainer, "best_macro_path", "") or "")
    if not macro_best.is_file():
        fallback = Path(job["run_dir"]) / "train" / "weights" / "best_macro_f1.pt"
        if fallback.is_file():
            macro_best = fallback
    macro_best_text = ""
    if macro_best.is_file():
        macro_best_text = str(macro_best)
        try:
            from ultralytics.utils.torch_utils import strip_optimizer

            strip_optimizer(macro_best)
        except Exception as exc:  # noqa: BLE001 - 清理优化器状态失败不影响权重可用
            emitter.log(
                f"提示：清理 Macro-F1 最佳权重优化器状态失败：{exc}",
                level="warning",
            )

    top1_epoch = int(getattr(trainer, "best_top1_epoch", 0) or 0)
    macro_f1_epoch = int(getattr(trainer, "best_macro_f1_epoch", 0) or 0)
    last = Path(getattr(trainer, "last", "") or "")
    metrics = _plain(getattr(trainer, "metrics", None) or (results if isinstance(results, dict) else {}))
    top1_metrics = _plain(getattr(trainer, "best_top1_metrics", {}) or {})
    if not top1_metrics:
        top1_metrics = metrics
    macro_metrics = _plain(getattr(trainer, "best_macro_f1_metrics", {}) or {})
    elapsed = round(time.time() - started_at, 1)
    summary = {
        "kind": "train",
        "sport": normalize_sport(job.get("sport")),
        "run_dir": str(job["run_dir"]),
        "dataset_dir": str(dataset_dir),
        "best": str(best),
        "best_macro_f1": macro_best_text,
        "best_top1_epoch": top1_epoch,
        "best_macro_f1_epoch": macro_f1_epoch,
        "best_top1_metrics": top1_metrics,
        "best_macro_f1_metrics": macro_metrics,
        "last": str(last) if str(last) and last.is_file() else "",
        "metrics": metrics,
        "epochs": epochs,
        "completed_epochs": int(trainer_state["completed"]),
        "train": plan["counts"]["train"],
        "val": plan["counts"]["val"],
        "datasets": plan.get("dataset_info") or [],
        "validation_videos": plan.get("validation_videos") or [],
        "mode": plan.get("mode") or "",
        "warnings": plan.get("warnings") or [],
        "args": {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "accumulate": accumulate,
            "nbs": nbs,
            "device": device,
            "model": str(model_path),
            "optimizer": OPTIMIZER,
            "lr0": lr0,
            "dropout": dropout,
            "weight_decay": weight_decay,
            "patience": patience,
            "workers": workers,
            "cos_lr": cos_lr,
            "augment": dict(AUGMENT_PRESET),
        },
        "elapsed": elapsed,
    }
    if plan.get("augment") is not None:
        summary["augment"] = plan["augment"]
    _write_json(Path(job["run_dir"]) / "summary.json", summary)
    top1_details: list[str] = []
    if top1_epoch:
        top1_details.append(f"Epoch {top1_epoch}")
    top1_value = _numeric(top1_metrics.get("metrics/accuracy_top1"))
    if top1_value is not None:
        top1_details.append(f"Top-1 {top1_value * 100:.2f}%")
    top1_suffix = f"（{'，'.join(top1_details)}）" if top1_details else ""
    emitter.log(f"Top-1 最佳模型：{best}{top1_suffix}")
    if macro_best_text:
        macro_details: list[str] = []
        if macro_f1_epoch:
            macro_details.append(f"Epoch {macro_f1_epoch}")
        macro_value = _numeric(macro_metrics.get("metrics/macro_f1"))
        if macro_value is not None:
            macro_details.append(f"Macro-F1 {macro_value * 100:.2f}%")
        macro_suffix = f"（{'，'.join(macro_details)}）" if macro_details else ""
        emitter.log(f"Macro-F1 最佳模型：{macro_best_text}{macro_suffix}")
    else:
        emitter.log("提示：未生成 Macro-F1 最佳权重。", level="warning")
    emitter.log(f"===== 训练结束，用时 {elapsed} 秒 =====")
    return summary


# ======================================================================
# 子进程入口
# ======================================================================
def prepare_main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    sport = normalize_sport(job.get("sport"))
    run_dir = Path(job_path).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    events_path = Path(job.get("events") or (run_dir / "events.jsonl"))
    log_path = Path(job.get("log") or (run_dir / "prepare.log"))
    emitter = _Emitter(events_path, log_path, title="训练数据集")

    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = _Redirect(emitter, "stdout")
    sys.stderr = _Redirect(emitter, "stderr")
    started_at = time.time()

    try:
        root_text = str(job.get("output_root") or "").strip()
        if not root_text:
            raise RuntimeError("缺少输出目录 output_root。")
        output_root = _resolved_path(root_text)
        validation_videos = [str(path) for path in (job.get("validation_videos") or [])]
        augment_ratios = parse_augment_ratios(job.get("augment_ratios"), sport)
        emitter.emit({
            "type": "run_start",
            "kind": "prepare",
            "sport": sport,
            "actions": list(actions_for_sport(sport)),
            "output_root": str(output_root),
            "dataset_dir": str(prepared_dataset_dir(output_root, sport)),
            "validation_videos": validation_videos,
            "augment_ratios": augment_ratios,
        })

        usable = [
            dataset
            for dataset in scan_datasets(output_root, sport)
            if dataset.get("usable")
        ]
        if not usable:
            raise RuntimeError(
                "没有可用的训练数据集：请先把视频导出到 "
                f"{dataset_root(output_root, sport)}（{sport_label(sport)}）。"
            )
        plan = plan_split(
            usable,
            validation_paths=validation_videos,
            augment_ratios=augment_ratios,
            sport=sport,
        )
        _validate_plan(plan)
        _log_plan(emitter, plan)

        hooks = _WorkerHooks(emitter)
        emitter.log("正在整理训练数据集（优先硬链接，失败时复制）…")
        final_dir, meta = build_prepared_dataset(
            output_root,
            validation_paths=validation_videos,
            progress=lambda done, total: hooks.progress("build", done, total),
            augment_ratios=augment_ratios,
            sport=sport,
        )
        emitter.log(f"训练数据集已整理：{final_dir}")
        if meta.get("missing") or meta.get("failed") or meta.get("augment_failed"):
            parts = []
            if meta.get("missing"):
                parts.append(f"{meta.get('missing', 0)} 张源图缺失")
            if meta.get("failed"):
                parts.append(f"{meta.get('failed', 0)} 张写入失败")
            if meta.get("augment_failed"):
                parts.append(f"{meta.get('augment_failed', 0)} 张增强失败")
            emitter.log(
                f"警告：有 {'、'.join(parts)}，已跳过。",
                level="warning",
            )
        elapsed = round(time.time() - started_at, 1)
        emitter.log(f"===== 训练数据集整理完成，用时 {elapsed} 秒 =====")
        emitter.emit({
            "type": "result",
            "kind": "prepare",
            "sport": sport,
            "dataset_dir": str(final_dir),
            "meta": meta,
            "elapsed": elapsed,
        })
        return 0

    except BaseException as exc:  # noqa: BLE001 - 需要把任何异常都回报给界面
        emitter.log(f"===== 训练数据集整理失败: {type(exc).__name__}: {exc} =====")
        emitter.emit({
            "type": "error",
            "sport": sport,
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


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    sport = normalize_sport(job.get("sport"))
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
        dataset_text = str(job.get("dataset_dir") or "").strip()
        if not dataset_text:
            raise RuntimeError(
                "还没有整理训练数据集：请先在训练页的『训练数据集』页生成。"
            )
        dataset_dir = _resolved_path(dataset_text)
        if not dataset_dir.is_dir():
            raise RuntimeError(
                f"训练数据集不存在：{dataset_dir}。请重新整理训练数据集。"
            )
        meta = _load_prepared_meta(dataset_dir, sport)
        if meta is None:
            raise RuntimeError(
                f"训练数据集不完整或缺少 {PREPARED_META_FILENAME}：{dataset_dir}。"
                "请重新整理训练数据集。"
            )
        actions = actions_for_sport(sport)
        counts = {
            "train": {
                action: int((meta.get("train") or {}).get(action, 0) or 0)
                for action in actions
            },
            "val": {
                action: int((meta.get("val") or {}).get(action, 0) or 0)
                for action in actions
            },
        }
        problem = counts_problem(counts["train"], counts["val"], sport)
        if problem:
            raise RuntimeError(
                f"训练数据集不可用：{problem}。请重新整理训练数据集。"
            )
        plan = {
            "sport": sport,
            "actions": list(actions),
            "mode": meta.get("mode") or "video",
            "counts": counts,
            "dataset_info": meta.get("datasets") or [],
            "validation_videos": meta.get("validation_videos") or [],
            "warnings": meta.get("warnings") or [],
        }
        if meta.get("augment") is not None:
            plan["augment"] = meta["augment"]
        _log_prepared_info(emitter, meta)

        emitter.emit({
            "type": "run_start",
            "kind": "train",
            "sport": sport,
            "run_dir": str(run_dir),
            "dataset_dir": str(dataset_dir),
            "counts": counts,
            "mode": plan["mode"],
            "epochs": int(job.get("epochs") or DEFAULT_EPOCHS),
            "imgsz": int(job.get("imgsz") or DEFAULT_IMGSZ),
            "batch": int(job.get("batch") or DEFAULT_BATCH),
            "accumulate": int(job.get("accumulate") or DEFAULT_ACCUMULATE),
            "dropout": float(
                job.get("dropout") if job.get("dropout") is not None else DEFAULT_DROPOUT
            ),
            "weight_decay": float(
                job.get("weight_decay")
                if job.get("weight_decay") is not None
                else DEFAULT_WEIGHT_DECAY
            ),
            "device": str(job.get("device") or "auto"),
        })

        hooks = _WorkerHooks(emitter)
        summary = train_model(job, plan, dataset_dir, emitter, hooks, started_at)
        emitter.emit({"type": "result", **summary})
        return 0

    except BaseException as exc:  # noqa: BLE001 - 需要把任何异常都回报给界面
        emitter.log(f"===== 训练失败: {type(exc).__name__}: {exc} =====")
        emitter.emit({
            "type": "error",
            "sport": sport,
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
    args = sys.argv[1:]
    if not args:
        print(
            "用法: python -m codes.pipeline.train_action [--prepare] <job.json>",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if args[0] == "--prepare":
        if len(args) < 2:
            print("--prepare 需要 job.json 路径", file=sys.stderr)
            raise SystemExit(2)
        raise SystemExit(prepare_main(args[1]))
    raise SystemExit(main(args[-1]))
