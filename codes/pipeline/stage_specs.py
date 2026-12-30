# codes/pipeline/stage_specs.py
# 流水线阶段与产物路径的唯一来源：runner 与界面共用，新增阶段时只改这里。
# 纯数据模块，不依赖 Qt / torch / cv2。
from __future__ import annotations

from pathlib import Path

FRAMES_DIR_PREFIX = "frames_"
SEGMENTS_DIR_NAME = "segments"

# 阶段 key -> 中文名；字典顺序即执行顺序。
STAGE_LABELS = {
    "frames": "抽帧",
    "predict": "人物检测",
    "players": "选区找人",
    "action": "动作分类",
    "frame": "帧状态",
    "smooth": "状态平滑",
    "vote": "滑动投票",
    "segments": "回合分段",
    "merge": "合成成片",
    "annotate": "标注视频",
}
STAGE_SPECS = list(STAGE_LABELS.items())

# 可选阶段：key -> 控制开关的配置字段名；未开启时不出现在阶段列表里。
OPTIONAL_STAGES = {"annotate": "annotate"}

# 双击这些阶段时，先把 JSON 结果画成抽样预览图，而不是直接打开产物文件。
PREVIEW_STAGES = frozenset({"predict", "players", "action"})


def stage_label(key) -> str:
    key = str(key)
    return STAGE_LABELS.get(key, key)


def stage_keys(annotate: bool = False) -> list[str]:
    return [
        key for key in STAGE_LABELS
        if key not in OPTIONAL_STAGES or bool(annotate)
    ]


def predict_json_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_1_person_predict.json"


def players_json_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_2_roi_players.json"


def action_json_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_3_classify_action.json"


def frame_json_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_4_classify_frame.json"


def smooth_json_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_5_smooth.json"


def vote_json_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_6_vote.json"


def annotated_video_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_4_3_class_frame_vote_annotated.mp4"


def merged_video_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_cliped.mp4"


def segments_dir(work: Path) -> Path:
    return Path(work) / SEGMENTS_DIR_NAME


def rallies_csv_path(work: Path, stem: str) -> Path:
    return Path(work) / f"{stem}_rallies.csv"


def frame_dirs(work: Path) -> list[Path]:
    return sorted(path for path in Path(work).glob(f"{FRAMES_DIR_PREFIX}*") if path.exists())


def segment_files(work: Path) -> list[Path]:
    folder = segments_dir(work)
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.glob("segment_*.mp4") if path.is_file())


def stage_artifacts(work: Path, stem: str, key, cfg: dict | None = None) -> list[Path]:
    """某个阶段在任务目录里的产物列表（只返回磁盘上已存在的路径）。"""
    work = Path(work)
    if key == "frames":
        return frame_dirs(work)
    mapping = {
        "predict": [predict_json_path(work, stem)],
        "players": [players_json_path(work, stem)],
        "action": [action_json_path(work, stem)],
        "frame": [frame_json_path(work, stem)],
        "smooth": [smooth_json_path(work, stem)],
        "vote": [vote_json_path(work, stem)],
        "annotate": [annotated_video_path(work, stem)],
    }
    if key == "segments":
        return segment_files(work)
    if key == "merge":
        merged = merged_video_path(work, stem)
        return [merged] if merged.exists() else []
    return [path for path in mapping.get(key, []) if path.exists()]
