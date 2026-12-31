# codes/pipeline/visualize.py
# 可视化：阶段预览图（人物框 / 选区 / 动作）和带叠加层的标注视频。
# 只依赖 cv2 / numpy / ffmpeg，不参与检测和分类计算。
from __future__ import annotations

import bisect
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ..tools.video_utils import h264_quality_args, resolve_h264_encoder
from .errors import Cancelled
from .stage_specs import annotated_video_path, rallies_csv_path

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

ACTION_EN = {
    "fire_ball": "FIRE",
    "play_ball": "PLAY",
    "pre_play_ball": "PRE",
    "pick_ball": "PICK",
    "standup": "STAND",
    "other": "OTHER",
    "background": "BACKGROUND",
}

# 顶部状态条沿用旧版标注视频的 30 秒色带：颜色 / 名称 / 窗口长度。
# 人物框也用这套颜色，保持“框的颜色 = 该人的动作 = 色带颜色”一致。
BAR_SECONDS = 30
BADMINTON_BAR_SECONDS = 60
STATE_COLORS = {
    "fire_ball": (0, 0, 255),
    "play_ball": (0, 255, 0),
    "pre_play_ball": (255, 200, 0),
    "pick_ball": (0, 200, 255),
    "standup": (180, 180, 180),
    # 身份类（非动作）：裁判 / 球童 / 观众等，下游忽略；色带不会用到，只给框和标签用。
    "other": (128, 0, 128),
    "background": (0, 255, 255),
}
STATE_NAMES = {
    "fire_ball": "FIRE BALL",
    "play_ball": "PLAY BALL",
    "pre_play_ball": "PRE PLAY",
    "pick_ball": "PICK BALL",
    "standup": "STANDUP",
    "background": "BACKGROUND",
}

KEPT_COLOR = (40, 200, 40)
DROPPED_COLOR = (150, 150, 150)
ROI_COLOR = (200, 40, 200)
TEXT_COLOR = (255, 255, 255)

# 状态条下面的两条时间线：上=回合（每个回合轮换颜色），下=分段（蓝色）。
TRACK_BASE_COLOR = (180, 180, 180)
TRACK_OUTLINE_COLOR = (30, 30, 30)
TRACK_RALLY_PALETTE = (
    (0, 200, 255),
    (0, 100, 255),
    (60, 60, 255),
    (180, 0, 255),
    (255, 0, 200),
    (255, 0, 120),
    (200, 255, 0),
    (0, 255, 128),
    (0, 255, 255),
    (80, 255, 80),
)
TRACK_SEGMENT_COLOR = (255, 160, 0)


def _load(path: Path) -> list:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _frame_no(record: dict) -> int:
    try:
        return int(record.get("frame_index"))
    except (TypeError, ValueError):
        return 0


def _text_on(color: tuple[int, int, int]) -> tuple[int, int, int]:
    """浅色底配黑字、深色底配白字，保证动作标签可读。"""
    b, g, r = color
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return (0, 0, 0) if luminance > 140 else TEXT_COLOR


def _label(img, x: int, y: int, text: str, color: tuple[int, int, int],
           scale: float = 0.5) -> None:
    """在 (x, y) 处画带背景的小标签，y 是文字基线。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    x = max(0, x)
    y = max(th + 6, y)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + base), color, -1)
    cv2.putText(img, text, (x + 2, y - 2), font, scale, _text_on(color), 1, cv2.LINE_AA)


def _box(img, bbox, color, thickness: int = 2) -> tuple[int, int] | None:
    if not bbox or len(bbox) < 4:
        return None
    x1, y1, x2, y2 = (round(float(v)) for v in bbox[:4])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return x1, y1


def _draw_roi(img, roi) -> None:
    if not roi or len(roi) < 4:
        return
    h, w = img.shape[:2]
    points = np.array(
        [[round(float(p[0]) * w), round(float(p[1]) * h)] for p in roi],
        dtype=np.int32,
    )
    cv2.polylines(img, [points], True, ROI_COLOR, 2, cv2.LINE_AA)


def _action_text(person: dict) -> str:
    action = person.get("action")
    text = f"P{person.get('track_id', 0)} {ACTION_EN.get(action, action or '?')}"
    conf = person.get("action_conf")
    if isinstance(conf, (int, float)):
        text += f" {conf:.2f}"
    return text


def _action_color(action) -> tuple[int, int, int]:
    """动作对应的框颜色：和顶部状态条共用一套色；没有动作信息时按 other 处理。"""
    return STATE_COLORS.get(str(action or ""), STATE_COLORS["other"])


def _state_text(record: dict | None) -> str:
    if not record:
        return "BACKGROUND"
    state = record.get("frame_state")
    text = ACTION_EN.get(state, state or "BACKGROUND")
    conf = record.get("frame_conf")
    if isinstance(conf, (int, float)):
        text += f" {conf:.2f}"
    return text


def _draw_header(img, text: str, color: tuple[int, int, int] = (40, 40, 40)) -> None:
    _label(img, 8, 24, text, color, 0.55)


def render_stage_preview(work: str | Path, stem: str, key: str,
                         max_images: int = 40, force: bool = False,
                         roi: list | None = None) -> Path:
    """把某个阶段的 JSON 结果画成抽样预览图，返回图片目录。

    key: predict=所有 person 检测框；players=选区 + 保留/丢弃；
         action=保留运动员 + 动作标签 + 帧状态。
    """
    if key not in ("predict", "players", "action"):
        raise ValueError(f"不支持预览的阶段: {key}")

    work = Path(work)
    out = work / f"{stem}_preview_{key}"
    predict = _load(work / f"{stem}_1_person_predict.json")
    players = _load(work / f"{stem}_2_roi_players.json") if key != "predict" else []
    actions = _load(work / f"{stem}_3_classify_action.json") if key == "action" else []
    votes = _load(work / f"{stem}_6_vote.json") if key == "action" else []

    main = {"predict": predict, "players": players, "action": actions}[key]
    if not main:
        raise RuntimeError("还没有可用的阶段结果，先完成任务")

    sources = [work / f"{stem}_1_person_predict.json"]
    if key != "predict":
        sources.append(work / f"{stem}_2_roi_players.json")
    if key == "action":
        sources += [work / f"{stem}_3_classify_action.json", work / f"{stem}_6_vote.json"]

    images = sorted(out.glob("*.jpg")) if out.is_dir() else []
    if images and not force:
        newest = max((p.stat().st_mtime for p in sources if p.exists()), default=0)
        if out.stat().st_mtime >= newest:
            return out

    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    predict_by_frame = {_frame_no(item): item for item in predict}
    vote_by_frame = {_frame_no(item): item for item in votes}
    roi = roi if isinstance(roi, list) and len(roi) >= 4 else _roi_from_config(work)

    count = min(max(1, max_images), len(main))
    if count == 1:
        positions = [0]
    else:
        positions = sorted({round(i * (len(main) - 1) / (count - 1)) for i in range(count)})

    saved = 0
    for position in positions:
        record = main[position]
        image_path = str(record.get("image_path") or "")
        img = cv2.imread(image_path) if image_path else None
        if img is None:
            continue
        frame_no = _frame_no(record)

        if key == "predict":
            for person in record.get("people") or []:
                point = _box(img, person.get("bbox"), (30, 160, 230), 2)
                if point is not None:
                    conf = person.get("bbox_conf")
                    text = f"person {conf:.2f}" if isinstance(conf, (int, float)) else "person"
                    _label(img, point[0], point[1] - 2, text, (30, 130, 200), 0.45)
            _draw_header(img, f"DETECTED {len(record.get('people') or [])}  frame {frame_no}")
        elif key == "players":
            predicted = predict_by_frame.get(frame_no) or {}
            for person in predicted.get("people") or []:
                _box(img, person.get("bbox"), DROPPED_COLOR, 1)
            _draw_roi(img, roi)
            for person in record.get("people") or []:
                point = _box(img, person.get("bbox"), KEPT_COLOR, 3)
                if point is not None:
                    _label(img, point[0], point[1] - 2,
                           f"P{person.get('track_id', 0)}", KEPT_COLOR, 0.55)
            _draw_header(
                img,
                f"KEPT {len(record.get('people') or [])}  frame {frame_no}",
                (40, 120, 40),
            )
        else:
            _draw_roi(img, roi)
            for person in record.get("people") or []:
                color = _action_color(person.get("action"))
                point = _box(img, person.get("bbox"), color, 3)
                if point is not None:
                    _label(img, point[0], point[1] - 2, _action_text(person), color, 0.5)
            vote = vote_by_frame.get(frame_no)
            _draw_header(img, f"{_state_text(vote)}  frame {frame_no}", (40, 40, 40))

        target = out / f"{key}_{frame_no:06d}.jpg"
        cv2.imwrite(str(target), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved += 1

    if saved == 0:
        raise RuntimeError("没有可用的帧图片，无法生成预览")
    return out


def _roi_from_config(work: Path) -> list:
    """阶段预览没有直接拿到配置，从同目录 task.json 里读选区。"""
    task = _load_task(work / "task.json")
    roi = task.get("roi") or (task.get("config") or {}).get("roi") or []
    return roi if isinstance(roi, list) and len(roi) >= 4 else []


def _load_task(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _lookup(keys: list[int], mapping: dict[int, dict], frame_index: int) -> dict | None:
    if not keys:
        return None
    position = bisect.bisect_right(keys, frame_index) - 1
    if position < 0:
        return None
    return mapping[keys[position]]


def _format_bar_time(seconds: float) -> str:
    """把秒数格式化为 MM:SS.d（如 00:01.5），四舍五入后避免出现 00:60.0。"""
    tenths = max(0, round(float(seconds) * 10))
    minutes, tenths = divmod(tenths, 600)
    secs, tenth = divmod(tenths, 10)
    return f"{minutes:02d}:{secs:02d}.{tenth}"


def _build_bar_grid(bar_h: int, out_w: int, win_idx: int,
                    vote_keys: list[int], vote_map: dict[int, dict],
                    fps: float, bar_seconds: int = BAR_SECONDS) -> np.ndarray:
    """生成一个窗口的状态色带：每个横坐标对应窗口内一个时刻。"""
    grid = np.empty((bar_h, out_w, 3), dtype=np.uint8)
    win_start = win_idx * bar_seconds
    for x in range(out_w):
        seconds = win_start + (x / max(1, out_w)) * bar_seconds
        record = _lookup(vote_keys, vote_map, int(seconds * fps))
        state = (record or {}).get("frame_state") or "background"
        grid[:, x] = STATE_COLORS.get(state, STATE_COLORS["background"])
    return grid


def _parse_track_time(value) -> float | None:
    """把 CSV 里的 分:秒.毫秒 解析回秒数。"""
    text = str(value or "").strip()
    if ":" not in text:
        return None
    minutes_text, seconds_text = text.split(":", 1)
    try:
        minutes = int(minutes_text)
        seconds = float(seconds_text)
    except ValueError:
        return None
    if minutes < 0 or seconds < 0:
        return None
    return minutes * 60 + seconds


def _load_rally_tracks(path: Path) -> dict[str, list[tuple[float, float]]] | None:
    """读取 rallies.csv，返回 {类型: [(开始秒, 结束秒), ...]}；没有文件返回 None。"""
    if not path.is_file():
        return None
    tracks: dict[str, list[tuple[float, float]]] = {"回合": [], "分段": []}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                kind = str(row.get("类型") or "").strip()
                if kind not in tracks:
                    continue
                start = _parse_track_time(row.get("开始时间"))
                end = _parse_track_time(row.get("结束时间"))
                if start is None or end is None or end <= start:
                    continue
                tracks[kind].append((start, end))
    except OSError:
        return None
    return tracks


def _window_track_segments(
    tracks: dict[str, list[tuple[float, float]]],
    win_idx: int,
    out_w: int,
    bar_seconds: int = BAR_SECONDS,
) -> dict:
    """计算当前窗口内要画的横线和原始回合边界；每个回合同色轮换。"""
    win_start = win_idx * bar_seconds
    win_end = win_start + bar_seconds

    def to_x(seconds: float) -> int:
        x = round((seconds - win_start) / bar_seconds * out_w)
        return max(0, min(out_w - 1, x))

    def span_x(start: float, end: float) -> tuple[int, int]:
        x1 = to_x(start)
        x2 = max(x1, to_x(end))
        if x2 <= x1:
            x2 = min(out_w - 1, x1 + 1)
        return x1, x2

    def clipped(kind: str) -> list[tuple[int, float, float]]:
        items = []
        for idx, (start, end) in enumerate(tracks.get(kind) or []):
            start = max(start, win_start)
            end = min(end, win_end)
            if end > start:
                items.append((idx, start, end))
        return items

    draws = []
    edges = []
    for idx, start, end in clipped("回合"):
        x1, x2 = span_x(start, end)
        color = TRACK_RALLY_PALETTE[idx % len(TRACK_RALLY_PALETTE)]
        draws.append((x1, x2, 0, color))
        edges.append((x1, x2))
    for _idx, start, end in clipped("分段"):
        x1, x2 = span_x(start, end)
        draws.append((x1, x2, 1, TRACK_SEGMENT_COLOR))
    return {"draws": draws, "rallies": edges}


def video_readable(path: str | Path) -> bool:
    """产物是不是一个能正常打开、至少有一帧的视频。"""
    try:
        if not Path(path).is_file() or Path(path).stat().st_size == 0:
            return False
    except OSError:
        return False
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return False
        return bool(cap.read()[0])
    finally:
        cap.release()


def render_annotated_video(video_path: str | Path, work: str | Path, stem: str, *,
                           roi: list, width: int = 1280, hooks=None,
                           cancel=None, bar_seconds: int = BAR_SECONDS) -> Path:
    """生成带人物框、选区、动作标签和帧状态的标注视频，返回输出路径。

    直接读原始视频，避免先生成 resize 中间文件（旧实现中断后会留下损坏的
    resize.mp4，后续又被当成有效缓存复用）。先写 .part，确认可播放后再改名。
    """
    from .selfcheck import _resolve_ffmpeg

    bar_seconds = max(1, int(bar_seconds))
    work = Path(work)
    action = _load(work / f"{stem}_3_classify_action.json")
    vote = _load(work / f"{stem}_6_vote.json")
    predict = _load(work / f"{stem}_1_person_predict.json")
    if not vote:
        raise RuntimeError("还没有帧状态结果（滑动投票），无法生成标注视频")
    rally_tracks = _load_rally_tracks(rallies_csv_path(work, stem))

    action_map = {_frame_no(item): item for item in action}
    vote_map = {_frame_no(item): item for item in vote}
    predict_map = {_frame_no(item): item for item in predict}
    action_keys = sorted(action_map)
    vote_keys = sorted(vote_map)
    predict_keys = sorted(predict_map)

    ffmpeg, _ = _resolve_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("找不到 ffmpeg，无法生成标注视频")
    encoder = resolve_h264_encoder()
    if hooks is not None:
        hooks.log(f"标注视频编码器: {encoder}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("视频没有可读的帧")

    # OpenCV 在 Windows 上会自动应用旋转元数据，这里的宽高已经是“摆正”后的。
    src_h, src_w = frame.shape[:2]
    out_w = max(160, min(int(width), src_w))
    out_w -= out_w % 2
    out_h = max(2, int(round(src_h * out_w / src_w / 2) * 2))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    output = annotated_video_path(work, stem)
    part = output.with_name(output.name + ".part")
    for path in (output, part):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-",
        "-i", str(video_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", encoder, *h264_quality_args(encoder, 23),
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-f", "mp4",
        str(part),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=CREATE_NO_WINDOW,
    )

    processed = 0
    frame_index = 0
    step = max(1, total // 200) if total else 30
    bar_h = max(18, int(out_h * 0.08))
    bar_grids: dict[int, np.ndarray] = {}
    track_windows: dict[int, dict] = {}
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled("已取消")

            win_idx = int(frame_index / fps // bar_seconds) if fps else 0
            bar_grid = bar_grids.get(win_idx)
            if bar_grid is None:
                bar_grid = _build_bar_grid(
                    bar_h, out_w, win_idx, vote_keys, vote_map, fps,
                    bar_seconds=bar_seconds,
                )
                bar_grids[win_idx] = bar_grid

            track_segments = None
            if rally_tracks is not None:
                if win_idx not in track_windows:
                    track_windows[win_idx] = _window_track_segments(
                        rally_tracks, win_idx, out_w, bar_seconds=bar_seconds,
                    )
                track_segments = track_windows[win_idx]

            img = _render_frame(
                frame, frame_index, src_w, src_h, out_w, out_h,
                predict=_lookup(predict_keys, predict_map, frame_index),
                action=_lookup(action_keys, action_map, frame_index),
                vote=_lookup(vote_keys, vote_map, frame_index),
                roi=roi, fps=fps, bar_grid=bar_grid, bar_h=bar_h,
                track_segments=track_segments, bar_seconds=bar_seconds,
            )
            if proc.stdin is None:
                raise RuntimeError("ffmpeg 管道不可用")
            proc.stdin.write(img.tobytes())

            processed += 1
            if hooks is not None and total and (processed % step == 0 or processed == total):
                hooks.progress("annotate", processed, total)

            frame_index += 1
            ok, frame = cap.read()
            if not ok:
                break

        if proc.stdin is not None:
            proc.stdin.close()
        code = proc.wait()
        error_text = ""
        if proc.stderr is not None:
            error_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
    except BaseException as exc:
        try:
            proc.kill()
        except OSError:
            pass
        stderr_text = ""
        try:
            if proc.stderr is not None:
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
        except OSError:
            pass
        for path in (output, part):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if stderr_text and isinstance(exc, (BrokenPipeError, OSError)):
            raise RuntimeError(f"ffmpeg 提前退出：{stderr_text[-400:]}") from exc
        raise
    finally:
        cap.release()

    if code != 0 or not part.is_file() or not video_readable(part):
        for path in (output, part):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        detail = f"：{error_text[-400:]}" if error_text else ""
        raise RuntimeError(f"ffmpeg 编码失败（code={code}）{detail}")

    part.replace(output)
    if hooks is not None:
        hooks.progress("annotate", total or processed, total or processed)
    return output


def _render_frame(frame, frame_index: int, src_w: int, src_h: int,
                  out_w: int, out_h: int, *,
                  predict: dict | None, action: dict | None, vote: dict | None,
                  roi: list, fps: float,
                  bar_grid: np.ndarray | None = None, bar_h: int = 0,
                  track_segments: list | None = None,
                  bar_seconds: int = BAR_SECONDS):
    """返回缩放并画好标注的一帧（BGR）。bbox 使用原始帧像素坐标。"""
    img = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
    sx = out_w / max(1, src_w)
    sy = out_h / max(1, src_h)

    # 所有 person 检测框：细灰框，方便看清选区外的人被丢弃。
    if predict is not None:
        for person in predict.get("people") or []:
            _box(img, _scaled_bbox(person.get("bbox"), sx, sy), DROPPED_COLOR, 1)

    _draw_roi(img, roi)

    kept: list = []
    for source in (vote, action):
        kept = list((source or {}).get("people") or [])
        if kept:
            break
    for person in kept:
        color = _action_color(person.get("action"))
        point = _box(img, _scaled_bbox(person.get("bbox"), sx, sy), color, 2)
        if point is not None:
            _label(img, point[0], point[1] - 2, _action_text(person), color, 0.5)

    # 顶部状态条：窗口色带 + 当前进度竖线 + 状态文字。
    if bar_grid is not None and bar_h > 0:
        timestamp = frame_index / fps if fps else 0.0
        win_start = int(timestamp // bar_seconds) * bar_seconds
        win_end = win_start + bar_seconds
        progress_x = int(((timestamp - win_start) / bar_seconds) * out_w)
        progress_x = max(0, min(out_w - 1, progress_x))

        overlay = img.copy()
        overlay[0:bar_h, :] = bar_grid
        cv2.line(overlay, (progress_x, 0), (progress_x, bar_h), (255, 255, 255), 3)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

        state = (vote or {}).get("frame_state") or "background"
        name = STATE_NAMES.get(state, "?")
        conf = (vote or {}).get("frame_conf")
        conf_str = f" {conf:.2f}" if isinstance(conf, (int, float)) else ""
        text = (f"[{win_start // 60:.0f}:{win_start % 60:02.0f}-"
                f"{win_end // 60:.0f}:{win_end % 60:02.0f}] "
                f"{name}{conf_str} {_format_bar_time(timestamp)}")
        font_scale = max(0.5, min(1.0, out_w / 1280))
        thickness = max(2, int(font_scale * 2))
        (_, text_h), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness,
        )
        text_y = (bar_h + text_h) // 2
        cv2.putText(img, text, (8, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thickness)

        # 状态条下方两条时间线：上=回合（每个回合不同颜色），下=分段；当前窗口内有则着色。
        if track_segments is not None:
            line_thickness = max(3, round(out_h * 0.006))
            line_gap = max(3, round(out_h * 0.004))
            y_rally = bar_h + line_gap + line_thickness // 2
            y_segment = y_rally + line_thickness + line_gap
            for y in (y_rally, y_segment):
                cv2.line(img, (0, y), (out_w - 1, y),
                         TRACK_OUTLINE_COLOR, line_thickness + 2, cv2.LINE_AA)
                cv2.line(img, (0, y), (out_w - 1, y),
                         TRACK_BASE_COLOR, line_thickness, cv2.LINE_AA)
            for x1, x2, row, color in track_segments.get("draws", []):
                y = y_rally if row == 0 else y_segment
                cv2.line(img, (x1, y), (x2, y),
                         color, line_thickness, cv2.LINE_AA)
            # 回合线标出每个原始回合的起止边界（重叠区域内部也能看到分界）。
            tick_half = line_thickness // 2 + 1
            for x1, x2 in track_segments.get("rallies", []):
                for x in (x1, x2):
                    if 0 < x < out_w - 1:
                        cv2.line(img, (x, y_rally - tick_half),
                                 (x, y_rally + tick_half),
                                 TRACK_OUTLINE_COLOR, 2, cv2.LINE_AA)
    return img


def _scaled_bbox(bbox, sx: float, sy: float):
    if not bbox or len(bbox) < 4:
        return None
    return [float(bbox[0]) * sx, float(bbox[1]) * sy,
            float(bbox[2]) * sx, float(bbox[3]) * sy]
