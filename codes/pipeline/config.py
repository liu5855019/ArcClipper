# codes/pipeline/config.py
# 流水线参数（纯数据，不 import torch / cv2）；界面负责编辑和序列化，worker 负责执行。
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

TASK_NAME = "task.json"

# 旧羽毛球配置把参数放在 clip 里，编辑/读取时映射到新的 badminton_clip。
LEGACY_BADMINTON_CLIP_FIELDS = {
    "play_min_seconds": "play_min_seconds",
    "play_tail_seconds": "play_tail_seconds",
    "no_fire_head_seconds": "play_head_seconds",
}

# 选区多边形的顶点数范围：用户可以在界面上选 4 / 5 / 6 个点。
MIN_ROI_POINTS = 4
MAX_ROI_POINTS = 6


@dataclass
class ClipParams:
    """乒乓球回合切分参数，对应 clip_video.py 顶部的常量。"""

    serve_head_seconds: float = 1.5       # 发球前额外保留
    no_fire_head_seconds: float = 2.0     # 没检测到发球时，打球前保留
    play_tail_seconds: float = 1.0        # 打球后保留
    max_fire_seconds: float = 4.0         # 最大发球时长
    play_min_seconds: float = 0.5         # 有效回合的最短打球时长
    fire_play_gap_seconds: float = 2.0    # 发球结束到打球开始的最大间隔
    pre_min_seconds: float = 1.0          # 无发球时，前奏段的最短时长


@dataclass
class BadmintonClipParams:
    """羽毛球回合切分参数（只看 play_ball / standup）。"""

    play_min_seconds: float = 2.0         # 有效回合内至少一段连续打球达到该时长
    play_gap_seconds: float = 1.0         # 同一回合允许的 standup 中断时长
    play_head_seconds: float = 2.0        # 回合开始前额外保留
    play_tail_seconds: float = 1.5        # 回合结束后额外保留


@dataclass
class PipelineConfig:
    video_path: str = ""
    work_dir: str = ""

    detect_model: str = ""
    action_model: str = ""

    frame_interval: int = 10       # 每 N 帧取一帧
    imgsz: int = 640               # YOLO 推理尺寸
    conf: float = 0.30             # 检测框置信度阈值
    device: str = "auto"           # auto / cpu / cuda:0
    vote_window: int = 7           # 帧状态滑动投票窗口

    resize_width: int = 1280       # 标注视频用的缩放宽度
    annotate: bool = False         # 生成带状态色条的标注视频（慢）

    # 球员活动区域：归一化坐标 [[x, y], ...]，4~6 个点组成的多边形，整段视频共用。
    # 新方案只保留中心点落在这个区域内的 person 检测框。
    roi: list[list[float]] = field(default_factory=list)

    clip: ClipParams = field(default_factory=ClipParams)
    badminton_clip: BadmintonClipParams = field(default_factory=BadmintonClipParams)

    # ---------- 序列化 ----------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict, sport: str | None = None) -> PipelineConfig:
        data = dict(data or {})
        # 兼容旧任务：原来的姿态模型字段改名为检测模型。
        if not data.get("detect_model") and data.get("pose_model"):
            data["detect_model"] = data["pose_model"]
        clip_data = data.pop("clip", None) or {}
        badminton_clip_data = data.pop("badminton_clip", None)
        known = {f.name for f in fields(cls)} - {"clip", "badminton_clip"}
        kwargs = {k: v for k, v in data.items() if k in known}
        cfg = cls(**kwargs)
        if clip_data:
            clip_known = {f.name for f in fields(ClipParams)}
            cfg.clip = ClipParams(**{k: v for k, v in clip_data.items() if k in clip_known})
        if badminton_clip_data is None and clip_data and _is_badminton(sport):
            badminton_clip_data = {
                new_key: clip_data[old_key]
                for old_key, new_key in LEGACY_BADMINTON_CLIP_FIELDS.items()
                if old_key in clip_data
            }
        if badminton_clip_data:
            badminton_known = {f.name for f in fields(BadmintonClipParams)}
            cfg.badminton_clip = BadmintonClipParams(**{
                k: v for k, v in badminton_clip_data.items() if k in badminton_known
            })
        return cfg

    # ---------- 校验 ----------
    def validate(self) -> list[str]:
        """返回问题列表；空列表表示可以开始。"""
        problems: list[str] = []

        video = Path(self.video_path)
        if not self.video_path:
            problems.append("没有指定视频文件")
        elif not video.is_file():
            problems.append(f"视频不存在: {video}")

        if not self.work_dir:
            problems.append("没有指定输出目录")

        if self.frame_interval < 1:
            problems.append("抽帧间隔必须 >= 1")
        if self.imgsz < 320:
            problems.append("推理尺寸不能小于 320")
        if not (0.0 < self.conf < 1.0):
            problems.append("置信度必须在 0 和 1 之间")
        if self.vote_window < 1:
            problems.append("投票窗口必须 >= 1")
        if self.resize_width < 160:
            problems.append("标注视频宽度不能小于 160")

        if not self.roi:
            problems.append("没有设置选区（需要 4~6 个点围成的多边形）")
        else:
            problems.extend(_validate_roi(self.roi))

        for label, value in (
            ("发球前保留", self.clip.serve_head_seconds),
            ("无发球前保留", self.clip.no_fire_head_seconds),
            ("打球后保留", self.clip.play_tail_seconds),
            ("最大发球时长", self.clip.max_fire_seconds),
            ("最短回合", self.clip.play_min_seconds),
            ("发球-击球间隔", self.clip.fire_play_gap_seconds),
            ("发球前奏最短", self.clip.pre_min_seconds),
            ("羽毛球有效回合最短时长", self.badminton_clip.play_min_seconds),
            ("羽毛球回合内最大中断", self.badminton_clip.play_gap_seconds),
            ("羽毛球回合前保留", self.badminton_clip.play_head_seconds),
            ("羽毛球回合后保留", self.badminton_clip.play_tail_seconds),
        ):
            if value < 0:
                problems.append(f"{label}不能为负数")

        if not self.action_model:
            problems.append("没有指定动作预测模型")
        elif not Path(self.action_model).is_file():
            problems.append(f"动作预测模型不存在: {self.action_model}")

        if not self.detect_model:
            problems.append("没有指定人物检测模型（yolo26n.pt）")
        elif _looks_like_path(self.detect_model) and not Path(self.detect_model).is_file():
            problems.append(f"人物检测模型不存在: {self.detect_model}")

        return problems


def default_pipeline_config(sport: str | None = None) -> PipelineConfig:
    """生成默认配置；乒乓球/羽毛球回合参数分别使用 clip / badminton_clip 默认值。"""
    return PipelineConfig()


def _is_badminton(sport) -> bool:
    if not isinstance(sport, str):
        return False
    return sport.strip().lower() in ("badminton", "羽毛球")


def _looks_like_path(value: str) -> bool:
    return ("/" in value) or ("\\" in value) or Path(value).is_absolute()


def validate_roi(roi: list) -> list[str]:
    """校验归一化选区；界面可以在拖动时调用，返回空列表表示可用。"""
    return _validate_roi(roi)


def _validate_roi(roi: list) -> list[str]:
    if not (MIN_ROI_POINTS <= len(roi) <= MAX_ROI_POINTS):
        return [
            (
                f"选区需要 {MIN_ROI_POINTS}~{MAX_ROI_POINTS} 个点"
                f"（当前 {len(roi)} 个）"
            )
        ]
    points: list[tuple[float, float]] = []
    for index, point in enumerate(roi, start=1):
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            return [f"选区第 {index} 个点格式不正确"]
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return [f"选区第 {index} 个点超出画面范围"]
        points.append((x, y))

    if _polygon_self_intersects(points):
        return ["选区的边交叉了，请按顺时针或逆时针顺序拖动各个点"]
    if _polygon_area(points) < 1e-4:
        return ["选区面积太小（各点可能重合或共线）"]
    return []


def _polygon_area(points: list[tuple[float, float]]) -> float:
    """鞋带公式算归一化面积。"""
    total = 0.0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _polygon_self_intersects(points: list[tuple[float, float]]) -> bool:
    """多边形只要两条不相邻的边相交，就是“蝴蝶结”选区。"""
    count = len(points)
    if count < 4:
        return False
    for first in range(count):
        a = points[first]
        b = points[(first + 1) % count]
        for second in range(first + 1, count):
            # 相邻边共享端点，不算相交。
            if second == first or (second + 1) % count == first or (first + 1) % count == second:
                continue
            c = points[second]
            d = points[(second + 1) % count]
            if _segments_intersect(a, b, c, d):
                return True
    return False


def _segments_intersect(a, b, c, d) -> bool:
    def cross(o, p, q) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    def straddles(p, q, r, s) -> bool:
        return (cross(p, q, r) > 0) != (cross(p, q, s) > 0)

    return straddles(a, b, c, d) and straddles(c, d, a, b)


def _recorded_video(work_dir: Path) -> str:
    """工作目录里记录的视频来源：以 task.json 为准。"""
    task_path = work_dir / TASK_NAME
    if not task_path.is_file():
        return ""
    try:
        task = json.loads(task_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(task, dict):
        return ""
    return str((task.get("video") or {}).get("path", "")).strip()


def resolve_work_dir(out_root: str | Path, video_path: str | Path) -> Path:
    """给视频分配工作目录：<输出根>/<视频名>，同名不同源时追加 _2、_3。"""
    stem = Path(video_path).stem
    base = Path(out_root) / stem
    cand = base
    index = 2
    while True:
        recorded = _recorded_video(cand)
        if not recorded:
            return cand
        try:
            same = Path(recorded).resolve() == Path(video_path).resolve()
        except OSError:
            same = recorded == str(video_path)
        if same:
            return cand
        cand = base.with_name(f"{stem}_{index}")
        index += 1
