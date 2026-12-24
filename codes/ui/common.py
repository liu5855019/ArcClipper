# codes/ui/common.py
# 主窗口共用的常量、选区默认值与展示/产物辅助函数；不依赖任何页面类。

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from codes.pipeline import task as task_store

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".wmv", ".m4v", ".ts", ".webm"}

STATUS_COLORS = {
    task_store.STATUS_PENDING: None,
    task_store.STATUS_RUNNING: "#0969da",
    task_store.STATUS_DONE: "#1a7f37",
    task_store.STATUS_FAILED: "#cf222e",
    task_store.STATUS_CANCELLED: "#6e7781",
}

STAGE_STATUS_COLORS = {
    "等待中": None,
    "运行中": "#0969da",
    "已完成": "#1a7f37",
    "已跳过": "#6e7781",
    "失败": "#cf222e",
    "已取消": "#6e7781",
}

STAGE_SPECS = [
    ("frames", "抽帧"),
    ("predict", "人物检测"),
    ("players", "选区找人"),
    ("action", "动作分类"),
    ("frame", "帧状态"),
    ("smooth", "状态平滑"),
    ("vote", "滑动投票"),
    ("annotate", "标注视频"),
    ("segments", "回合分段"),
    ("merge", "合成成片"),
]

STEP_TITLES = ["1  视频与选区", "2  参数与输出"]

# 新建任务时的默认选区：画面居中、占比 0.8 的四点矩形（左右上下各留 10%）。
DEFAULT_ROI_MARGIN = 0.1

# 双击这些阶段时，先把 JSON 结果画成抽样预览图，而不是直接打开产物文件。
PREVIEW_STAGES = {"predict", "players", "action"}

def _table_tennis_icon() -> QIcon:
    """画一个乒乓球拍 + 球的图标，避免依赖外部图片资源。"""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    painter.save()
    painter.translate(27, 29)
    painter.rotate(35)
    painter.setPen(QPen(QColor("#8a4b1f"), 2))
    painter.setBrush(QColor("#d79b5b"))
    painter.drawRoundedRect(QRectF(-5.5, 12, 11, 28), 4, 4)
    painter.setPen(QPen(QColor("#9e1c28"), 2))
    painter.setBrush(QColor("#e5484d"))
    painter.drawEllipse(QRectF(-20, -25, 40, 44))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255, 55))
    painter.drawEllipse(QRectF(-15, -20, 13, 22))
    painter.restore()

    painter.setPen(QPen(QColor("#c77700"), 2))
    painter.setBrush(QColor("#ffb020"))
    painter.drawEllipse(QPointF(49, 15), 7.5, 7.5)
    painter.end()
    return QIcon(pixmap)


def _badminton_icon() -> QIcon:
    """画一个羽毛球拍 + 羽毛球的图标，避免依赖外部图片资源。"""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    painter.save()
    painter.translate(27, 28)
    painter.rotate(35)
    painter.setPen(QPen(QColor("#7a4a21"), 2))
    painter.setBrush(QColor("#d79b5b"))
    painter.drawRoundedRect(QRectF(-4.5, 17, 9, 32), 3.5, 3.5)
    painter.setPen(QPen(QColor(255, 255, 255, 110), 1.3))
    for y in range(22, 45, 6):
        painter.drawLine(QPointF(-3.5, y), QPointF(3.5, y))

    painter.setPen(QPen(QColor("#0969da"), 2.5))
    painter.setBrush(QColor("#ddf4ff"))
    head = QRectF(-15, -21, 30, 38)
    painter.drawEllipse(head)
    painter.setPen(QPen(QColor("#54aeff"), 1.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    clip = QPainterPath()
    clip.addEllipse(head)
    painter.setClipPath(clip)
    for x in range(-12, 13, 4):
        painter.drawLine(QPointF(x, -23), QPointF(x, 19))
    for y in range(-18, 18, 4):
        painter.drawLine(QPointF(-17, y), QPointF(17, y))
    painter.restore()

    painter.save()
    painter.translate(50, 14)
    painter.rotate(35)
    painter.setPen(QPen(QColor("#8c959f"), 1.5))
    painter.setBrush(QColor("#ffffff"))
    cone = QPainterPath()
    cone.moveTo(-6, -14)
    cone.lineTo(6, -14)
    cone.lineTo(3.5, 2)
    cone.lineTo(-3.5, 2)
    cone.closeSubpath()
    painter.drawPath(cone)
    painter.setPen(QPen(QColor("#9a6700"), 1.5))
    painter.setBrush(QColor("#ffd33d"))
    painter.drawEllipse(QPointF(0, 3.5), 4.2, 4.2)
    painter.restore()
    painter.end()
    return QIcon(pixmap)


@lru_cache(maxsize=2)
def sport_icon(sport: str) -> QIcon:
    """按运动项目返回对应的自制图标（乒乓球拍 / 羽毛球拍）。"""
    if task_store.normalize_sport(sport) == task_store.SPORT_BADMINTON:
        return _badminton_icon()
    return _table_tennis_icon()


def _default_roi() -> list[list[float]]:
    """新建任务默认的选区：居中、占画面 0.8 的四点矩形。"""
    far = 1.0 - DEFAULT_ROI_MARGIN
    margin = DEFAULT_ROI_MARGIN
    return [[margin, margin], [far, margin], [far, far], [margin, far]]

def _default_roi_frame(info: dict | None) -> dict:
    """新建任务时选区默认停在视频中间那一帧。"""
    info = info or {}
    try:
        duration = float(info.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    seconds = max(duration / 2.0, 0.0)
    return {"seconds": round(seconds, 3)}

# ======================================================================
def _task_key(path: str | Path) -> str:
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)

def _status_text(task: dict) -> str:
    status = str(task.get("status") or task_store.STATUS_PENDING)
    if status == task_store.STATUS_RUNNING:
        progress = task.get("progress")
        if progress is not None:
            return f"{status} {int(progress)}%"
    return status

def _task_stem(task: dict) -> str:
    video = task.get("video") or {}
    path = str(video.get("path", ""))
    return Path(path).stem if path else str(video.get("name", "video")).rsplit(".", 1)[0]

def _default_stage_list(cfg: dict) -> list[dict]:
    annotate = bool(cfg.get("annotate"))
    return [
        {"key": key, "label": label, "status": "等待中", "elapsed": None, "message": ""}
        for key, label in STAGE_SPECS
        if key != "annotate" or annotate
    ]

def _stages_for_task(task: dict, work: Path) -> list[dict]:
    """按当前配置生成阶段表，并把任务里记录的状态合并进来。

    旧任务可能是在没有标注视频阶段时创建的；这里按 config 补全，避免
    「勾了生成标注视频，详情页却看不到这个阶段」。
    """
    cfg = task.get("config") or {}
    stages = _default_stage_list(cfg)
    recorded = {str(item.get("key")): item for item in (task.get("stages") or [])}
    stem = _task_stem(task)
    if recorded:
        for stage in stages:
            old = recorded.get(stage["key"])
            if old is None:
                # 旧任务没有这个阶段的记录（比如「回合分段」「合成成片」是新拆出来的）：
                # 有产物就先当作已完成，避免详情页一片空白。
                if _stage_artifacts(work, stem, stage["key"], cfg):
                    stage["status"] = "已完成"
                continue
            stage["status"] = old.get("status", stage["status"])
            stage["elapsed"] = old.get("elapsed")
            stage["message"] = old.get("message", "")
        return stages

    for stage in stages:
        if _stage_artifacts(work, stem, stage["key"], cfg):
            stage["status"] = "已完成"
    return stages

def _annotated_path(task: dict, work: Path) -> str:
    """优先读任务结果里的标注视频路径，旧任务回退到阶段产物。"""
    result = task.get("result") or {}
    path = str(result.get("annotated") or "")
    if path and Path(path).is_file():
        return path
    artifacts = _stage_artifacts(work, _task_stem(task), "annotate", task.get("config") or {})
    return str(artifacts[0]) if artifacts else ""

def _segment_files(work: Path) -> list[Path]:
    """任务目录下的回合分段文件（按文件名排序）。"""
    seg_dir = work / "segments"
    if not seg_dir.is_dir():
        return []
    return sorted(path for path in seg_dir.glob("segment_*.mp4") if path.is_file())

def _stage_artifacts(work: Path, stem: str, key, cfg: dict) -> list[Path]:
    if key == "frames":
        return sorted(path for path in work.glob("frames_*") if path.exists())
    mapping = {
        "predict": [work / f"{stem}_1_person_predict.json"],
        "players": [work / f"{stem}_2_roi_players.json"],
        "action": [work / f"{stem}_3_classify_action.json"],
        "frame": [work / f"{stem}_4_classify_frame.json"],
        "smooth": [work / f"{stem}_4_2_class_frame_smooth.json"],
        "vote": [work / f"{stem}_4_3_class_frame_vote.json"],
        "annotate": [work / f"{stem}_4_3_class_frame_vote_annotated.mp4"],
    }
    if key == "segments":
        return _segment_files(work)
    if key == "merge":
        merged = work / f"{stem}_cliped.mp4"
        return [merged] if merged.exists() else []
    return [path for path in mapping.get(key, []) if path.exists()]

def _task_log_path(work: Path) -> Path:
    """每个任务一个日志文件，界面上显示的就是它的内容。"""
    return work / ".run" / "task.log"

def _read_task_log(work: Path) -> str:
    path = _task_log_path(work)
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    # 旧任务没有 task.log，退回到事件文件里抽日志行
    events_path = work / ".run" / "events.jsonl"
    lines: list[str] = []
    if events_path.is_file():
        try:
            for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    payload = json.loads(line)
                except ValueError:
                    continue
                if isinstance(payload, dict) and payload.get("type") == "log":
                    text = str(payload.get("text", "")).rstrip()
                    if text:
                        lines.append(text)
        except OSError:
            lines = []
    return "\n".join(lines)

def _path_size_text(path: Path) -> str:
    """产物大小：文件取 st_size，目录递归累加所有文件。"""
    path = Path(path)
    try:
        if path.is_file():
            total = path.stat().st_size
        elif path.is_dir():
            total = 0
            for child in path.rglob("*"):
                if child.is_file():
                    try:
                        total += child.stat().st_size
                    except OSError:
                        continue
        else:
            return ""
    except OSError:
        return ""
    return _fmt_bytes(total)

def _fmt_bytes(size: float) -> str:
    size = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"

def _detail_meta_text(task: dict) -> str:
    video = task.get("video") or {}
    cfg = task.get("config") or {}
    info = [
        task_store.sport_label(task_store.task_sport(task)),
        _fmt_resolution(video),
        _fmt_fps(video),
        _fmt_duration(video.get("duration")) or "-",
        _fmt_size(video.get("size_mb")),
    ]
    info = [item for item in info if item and item != "-"]
    roi = task.get("roi") or []
    if len(roi) >= 4:
        info.append(f"选区 {len(roi)} 点")
    if cfg.get("frame_interval") is not None:
        info.append(f"抽帧 {cfg.get('frame_interval')} 帧")
    if cfg.get("conf") is not None:
        info.append(f"置信度 {cfg.get('conf')}")
    path = str(video.get("path", ""))
    return f"路径：{path}\n" + " · ".join(info)

def _make_selectable(label: QLabel) -> QLabel:
    """让只读文字标签可以用鼠标选中复制。"""
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label

def _page_header(title: str, subtitle: str) -> QWidget:
    box = QWidget()
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(2)
    title_label = _make_selectable(QLabel(title))
    title_label.setStyleSheet("font-size:20px; font-weight:bold;")
    sub_label = _make_selectable(QLabel(subtitle))
    sub_label.setStyleSheet("color:#6e7781;")
    sub_label.setWordWrap(True)
    layout.addWidget(title_label)
    layout.addWidget(sub_label)
    return box

def _video_summary(path: Path, info: dict) -> str:
    parts = [path.name]
    resolution = _fmt_resolution(info)
    if resolution != "-":
        parts.append(resolution)
    duration = _fmt_duration(info.get("duration"))
    if duration:
        parts.append(duration)
    return "  ·  ".join(parts)

def _fmt_duration(seconds) -> str:
    if seconds is None:
        return ""
    try:
        seconds = round(float(seconds))
    except (TypeError, ValueError):
        return ""
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"

def _fmt_resolution(info: dict) -> str:
    width, height = info.get("width"), info.get("height")
    return f"{width} x {height}" if width and height else "-"

def _fmt_fps(info: dict) -> str:
    fps = info.get("fps")
    return f"{float(fps):g} fps" if fps else "-"

def _fmt_size(size_mb) -> str:
    return f"{float(size_mb):g} MB" if size_mb else "-"

