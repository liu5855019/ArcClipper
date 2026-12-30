# codes/pipeline/runner.py
# 把一长串处理步骤抽成带回调的流水线；界面 / 测试共用。
# 约定：所有中间产物都写在 work_dir 下，文件名与各模块默认输出保持一致，方便复用旧结果。
from __future__ import annotations

import gc
import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import PipelineConfig
from .errors import Cancelled
from .selfcheck import probe_video
from .stage_specs import (
    action_json_path,
    annotated_video_path,
    frame_dirs,
    frame_json_path,
    merged_video_path,
    players_json_path,
    predict_json_path,
    rallies_csv_path,
    segments_dir,
    smooth_json_path,
    stage_keys,
    stage_label,
    vote_json_path,
)
from .task import DEFAULT_SPORT, SPORT_BADMINTON, normalize_sport


class Hooks:
    """事件回调。worker 把它转成 JSONL，测试里可以直接打印。"""

    def run_start(self, stages: list[dict]) -> None: ...
    def stage(self, key: str, label: str, status: str, index: int, total: int,
              elapsed: float | None = None, message: str = "") -> None: ...
    def progress(self, key: str, current: int, total: int) -> None: ...
    def log(self, text: str, level: str = "info") -> None: ...


@dataclass
class Context:
    cfg: PipelineConfig
    work: Path
    stem: str
    frames_dir: Path | None = None
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    sport: str = DEFAULT_SPORT

    # ---- 产物路径（统一由 stage_specs 提供）----
    @property
    def predict_json(self) -> Path:
        return predict_json_path(self.work, self.stem)

    @property
    def players_json(self) -> Path:
        return players_json_path(self.work, self.stem)

    @property
    def action_json(self) -> Path:
        return action_json_path(self.work, self.stem)

    @property
    def frame_json(self) -> Path:
        return frame_json_path(self.work, self.stem)

    @property
    def smooth_json(self) -> Path:
        return smooth_json_path(self.work, self.stem)

    @property
    def vote_json(self) -> Path:
        return vote_json_path(self.work, self.stem)

    @property
    def annotated_mp4(self) -> Path:
        return annotated_video_path(self.work, self.stem)

    @property
    def merged_mp4(self) -> Path:
        return merged_video_path(self.work, self.stem)

    @property
    def segments_dir(self) -> Path:
        return segments_dir(self.work)

    @property
    def rallies_csv(self) -> Path:
        return rallies_csv_path(self.work, self.stem)


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _ready_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _ready_json(path: Path) -> bool:
    """JSON 产物必须能完整解析（防止中断留下的半截文件被当成缓存）。"""
    if not _ready_file(path):
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, (list, dict)) and bool(data)


def _ready_video(path: Path) -> bool:
    """视频产物必须能被 OpenCV 打开（防止把中断留下的半个文件当成缓存）。"""
    if not _ready_file(path):
        return False
    from .visualize import video_readable

    return video_readable(path)


def _segment_files(work: Path) -> list[Path]:
    from .clip import list_segment_files

    return list_segment_files(work)


def _ready_segments(ctx: Context) -> bool:
    """每个分段都必须是可播放视频，避免中断留下的半个文件被复用。"""
    from .clip import list_segment_files

    files = list_segment_files(ctx.work)
    return bool(files) and all(_ready_video(path) for path in files)


def _ready_merge(ctx: Context) -> bool:
    """成片可播放、音画时长正常，且当前所有分段都可播放（分段被删/被改时需重合成）。"""
    from .clip import list_segment_files, merged_video_timing_ok

    if not _ready_video(ctx.merged_mp4):
        return False
    if not merged_video_timing_ok(ctx.merged_mp4):
        return False
    files = list_segment_files(ctx.work)
    if not files:
        return False
    return all(_ready_video(path) for path in files)


def _remove(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()
    except OSError:
        pass


def _newest_frames(work: Path) -> Path | None:
    dirs = [
        path for path in frame_dirs(work)
        if path.is_dir() and any(path.iterdir())
    ]
    return dirs[-1] if dirs else None


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("已取消")


# --------------------------------------------------------------------------
# 各阶段：只做薄封装，算法本身仍在原模块里
# --------------------------------------------------------------------------
def _run_frames(ctx: Context, hooks: Hooks, cancel) -> None:
    from codes.tools.video_to_frames import video_to_frames

    _check_cancel(cancel)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ctx.work / f"frames_{ts}"
    hooks.log(f"开始抽帧：每 {ctx.cfg.frame_interval} 帧取 1 帧")
    ctx.frames_dir = Path(
        video_to_frames(
            ctx.cfg.video_path,
            frame_interval=ctx.cfg.frame_interval,
            out_dir=out_dir,
            progress=lambda current, total: hooks.progress("frames", current, total),
        )
    )
    count = len(list(ctx.frames_dir.glob("*.jpg")))
    hooks.log(f"抽帧完成：保存 {count} 帧到 {ctx.frames_dir}")


def _run_predict(ctx: Context, hooks: Hooks, cancel) -> None:
    from ultralytics import YOLO

    if ctx.frames_dir is None:
        raise RuntimeError("没有可用的帧目录")
    images = [p for p in ctx.frames_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
    total = len(images)
    if total == 0:
        raise RuntimeError(f"帧目录为空: {ctx.frames_dir}")

    hooks.log(f"加载检测模型: {ctx.cfg.detect_model}")
    model = YOLO(ctx.cfg.detect_model)
    names = getattr(model, "names", {}) or {}
    person_ids = [int(cid) for cid, name in names.items() if str(name).lower() == "person"]
    if not person_ids:
        raise RuntimeError(f"检测模型里没有 person 类别: {names}")
    hooks.log(f"只检测 person（class_id={person_ids}）")

    kwargs = {
        "save": False,
        "imgsz": ctx.cfg.imgsz,
        "conf": ctx.cfg.conf,
        "classes": person_ids,
        "stream": True,
        "verbose": False,
    }
    if ctx.cfg.device and ctx.cfg.device != "auto":
        kwargs["device"] = ctx.cfg.device

    results = model.predict(str(ctx.frames_dir), **kwargs)
    all_frames = []
    marked = 0
    for index, result in enumerate(results):
        _check_cancel(cancel)
        stem = Path(result.path).stem
        try:
            frame_no = int(stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            frame_no = len(all_frames)

        people = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                if cls_id not in person_ids:
                    continue
                conf = float(box.conf.item())
                if conf < ctx.cfg.conf:
                    continue
                people.append({
                    "bbox": box.xyxy.tolist()[0],
                    "bbox_conf": conf,
                })
        people.sort(key=lambda p: p["bbox_conf"], reverse=True)
        marked += len(people)
        all_frames.append({
            "frame_index": frame_no,
            "image_path": str(result.path),
            "people": people,
        })
        if total:
            hooks.progress("predict", index + 1, total)

    tmp = ctx.predict_json.with_name(ctx.predict_json.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(all_frames, f, indent=2, ensure_ascii=False)
    tmp.replace(ctx.predict_json)
    hooks.log(f"人物检测结果已保存: {ctx.predict_json}（{marked} 人次）")

    del all_frames, model, results
    gc.collect()


def _point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    """射线法判断归一化点是否落在四边形内。"""
    inside = False
    count = len(polygon)
    j = count - 1
    for i in range(count):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _frame_size(ctx: Context) -> tuple[int, int]:
    """优先读实际抽出的帧，确保和检测框坐标系完全一致。

    ffprobe 报的是编码尺寸；带 90/270° 旋转元数据的视频，OpenCV 读出来是
    旋转后的尺寸，直接用 ffprobe 的宽高会让选区筛选整体错位。
    """
    import cv2

    if ctx.frames_dir is not None:
        for path in sorted(ctx.frames_dir.iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            img = cv2.imread(str(path))
            if img is not None:
                height, width = img.shape[:2]
                return int(width), int(height)
    if ctx.width and ctx.height:
        return int(ctx.width), int(ctx.height)
    raise RuntimeError("无法确定视频分辨率，不能按选区筛选运动员")


def _run_players(ctx: Context, hooks: Hooks, cancel) -> None:
    """选区找人：保留判断点落在选区内（4~6 点多边形）的 person。

    乒乓球使用检测框中心点；羽毛球使用检测框底边中心（脚点）。
    """
    if not ctx.cfg.roi:
        raise RuntimeError("没有设置选区，无法按选区筛选运动员")
    _check_cancel(cancel)
    try:
        frames = json.loads(ctx.predict_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"读取人物检测结果失败: {exc}") from exc

    width, height = _frame_size(ctx)
    polygon = [(float(point[0]), float(point[1])) for point in ctx.cfg.roi]
    use_feet = normalize_sport(ctx.sport) == SPORT_BADMINTON
    kept = 0
    for frame in frames:
        players = []
        for person in frame.get("people") or []:
            bbox = person.get("bbox") or []
            if len(bbox) < 4:
                continue
            x1, y1, x2, y2 = (float(value) for value in bbox[:4])
            cx = (x1 + x2) / 2.0 / width
            cy = (y2 if use_feet else (y1 + y2) / 2.0) / height
            if not _point_in_polygon(cx, cy, polygon):
                continue
            players.append(person)
        # 固定镜头下按画面从左到右编号，给下游动作统计一个稳定的 track_id。
        players.sort(key=lambda p: float(p["bbox"][0]) + float(p["bbox"][2]))
        for index, person in enumerate(players):
            person["track_id"] = index
        frame["people"] = players
        kept += len(players)

    tmp = ctx.players_json.with_name(ctx.players_json.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(frames, f, indent=2, ensure_ascii=False)
    tmp.replace(ctx.players_json)
    hooks.log(f"选区筛选完成: 保留 {kept} 人次 -> {ctx.players_json}")


def _run_action(ctx: Context, hooks: Hooks, cancel) -> None:
    from .classify_action import run as action_run

    _check_cancel(cancel)
    hooks.log("开始动作分类（逐球员实例推理，耗时取决于人数）…")
    action_run(
        str(ctx.players_json),
        str(ctx.action_json),
        model_path=ctx.cfg.action_model,
        progress=lambda current, total: hooks.progress("action", current, total),
    )
    hooks.log(f"动作分类完成：{ctx.action_json}")


def _run_frame(ctx: Context, hooks: Hooks, cancel) -> None:
    from .classify_frame import main as frame_main

    frame_main(str(ctx.action_json), str(ctx.frame_json), sport=ctx.sport)


def _run_smooth(ctx: Context, hooks: Hooks, cancel) -> None:
    from .classify_frame import smooth_main

    smooth_main(str(ctx.frame_json), str(ctx.smooth_json), sport=ctx.sport)


def _run_vote(ctx: Context, hooks: Hooks, cancel) -> None:
    from .classify_frame import vote_main

    vote_main(
        str(ctx.smooth_json),
        str(ctx.vote_json),
        vote_window=ctx.cfg.vote_window,
        sport=ctx.sport,
    )


def _run_annotate(ctx: Context, hooks: Hooks, cancel) -> None:
    """生成标注视频：人物框 + 选区 + 动作标签 + 帧状态。

    直接读原始视频，不再先生成 resize 中间文件。旧实现被取消后会留下损坏的
    resize.mp4，续跑时又被当成有效缓存，导致「勾选了标注视频却没有产物」。
    """
    from .visualize import BADMINTON_BAR_SECONDS, BAR_SECONDS, render_annotated_video

    _check_cancel(cancel)
    if not ctx.cfg.roi:
        raise RuntimeError("没有设置选区，无法生成标注视频")
    hooks.log(f"生成标注视频（宽 {ctx.cfg.resize_width}px，人物框 + 选区 + 动作）…")
    if not ctx.rallies_csv.is_file():
        try:
            _save_rallies_report(ctx, hooks, _timeline_rallies(ctx))
        except Exception as exc:  # noqa: BLE001 - 结果文件失败不影响标注
            hooks.log(f"生成回合结果文件失败（不影响标注）: {exc}", "warning")
    bar_seconds = (
        BADMINTON_BAR_SECONDS
        if normalize_sport(ctx.sport) == SPORT_BADMINTON
        else BAR_SECONDS
    )
    render_annotated_video(
        ctx.cfg.video_path,
        ctx.work,
        ctx.stem,
        roi=ctx.cfg.roi,
        width=ctx.cfg.resize_width,
        hooks=hooks,
        cancel=cancel,
        bar_seconds=bar_seconds,
    )
    hooks.log(f"标注视频已生成: {ctx.annotated_mp4}")


def _timeline_rallies(ctx: Context):
    """按当前运动项目和参数从投票结果计算候选回合列表。"""
    from .clip_video import detect_rallies_for_sport, load_state_timeline

    fps = ctx.fps
    if not fps:
        import cv2

        cap = cv2.VideoCapture(ctx.cfg.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
    timeline = load_state_timeline(str(ctx.vote_json), fps)
    return detect_rallies_for_sport(
        timeline,
        ctx.sport,
        clip_params=ctx.cfg.clip,
        badminton_clip_params=ctx.cfg.badminton_clip,
    )


def _save_rallies_report(ctx: Context, hooks: Hooks, rallies) -> None:
    from .clip_video import write_rallies_report

    try:
        write_rallies_report(ctx.rallies_csv, rallies)
    except OSError as exc:
        hooks.log(f"保存回合结果文件失败（不影响裁剪）: {exc}", "warning")
        return
    hooks.log(f"回合结果文件已保存: {ctx.rallies_csv}")


def _run_segments(ctx: Context, hooks: Hooks, cancel) -> None:
    """回合分段：只切出每个回合的独立片段，成片留给「合成成片」阶段。"""
    from .clip_video import clip_segments, detect_target_bitrate

    _check_cancel(cancel)
    hooks.log("正在按回合切分视频…")
    rallies = _timeline_rallies(ctx)
    _save_rallies_report(ctx, hooks, rallies)
    hooks.log(f"检测到 {len(rallies)} 个回合")
    if not rallies:
        raise RuntimeError("没有检测到可剪辑的回合，可以试着调小「最短回合时长」或降低置信度")

    maxrate, bufsize = detect_target_bitrate(ctx.cfg.video_path)
    hooks.log(f"输出码率档位: maxrate={maxrate} bufsize={bufsize}")
    saved = clip_segments(ctx.cfg.video_path, rallies, str(ctx.segments_dir), maxrate, bufsize)
    if not saved:
        raise RuntimeError("分段全部裁剪失败，请查看上面的 ffmpeg 输出")
    hooks.log(f"分段完成：{len(saved)} 段 -> {ctx.segments_dir}")


def _run_merge(ctx: Context, hooks: Hooks, cancel) -> None:
    """合成成片：把手里的分段按顺序拼成一个视频。"""
    from .clip import list_segment_files, merge_segment_files

    _check_cancel(cancel)
    segments = list_segment_files(ctx.work)
    if not segments:
        raise RuntimeError("没有可合成的分段文件，请先完成「回合分段」")
    hooks.log(f"正在合成 {len(segments)} 个分段…")
    merge_segment_files(segments, ctx.merged_mp4)
    hooks.log(f"合成完成: {ctx.merged_mp4}")
    hooks.log(f"保留 {len(segments)} 个分段文件：{ctx.segments_dir}")


def _count_rallies(ctx: Context, hooks: Hooks) -> int | None:
    """统计回合数：复用 clip_video 的时间线逻辑，纯 JSON 计算，很快。"""
    try:
        return len(_timeline_rallies(ctx))
    except Exception as exc:  # noqa: BLE001 - 统计失败不影响任务结果
        hooks.log(f"统计回合数失败（不影响裁剪）: {exc}")
        return None


# --------------------------------------------------------------------------
# 阶段定义：顺序、产物
# --------------------------------------------------------------------------
@dataclass
class StageDef:
    key: str
    label: str
    run: Callable
    rdy: Callable[[Context], bool]
    artifacts: Callable[[Context], list[Path]]


def _stage_defs(cfg: PipelineConfig) -> list[StageDef]:
    defs = {
        "frames": StageDef(
            "frames", stage_label("frames"), _run_frames,
            lambda c: c.frames_dir is not None and any(c.frames_dir.iterdir()),
            lambda c: list(c.work.glob("frames_*")),
        ),
        "predict": StageDef(
            "predict", stage_label("predict"), _run_predict,
            lambda c: _ready_json(c.predict_json),
            lambda c: [c.predict_json],
        ),
        "players": StageDef(
            "players", stage_label("players"), _run_players,
            lambda c: _ready_json(c.players_json),
            lambda c: [c.players_json],
        ),
        "action": StageDef(
            "action", stage_label("action"), _run_action,
            lambda c: _ready_json(c.action_json),
            lambda c: [c.action_json],
        ),
        "frame": StageDef(
            "frame", stage_label("frame"), _run_frame,
            lambda c: _ready_json(c.frame_json),
            lambda c: [c.frame_json],
        ),
        "smooth": StageDef(
            "smooth", stage_label("smooth"), _run_smooth,
            lambda c: _ready_json(c.smooth_json),
            lambda c: [c.smooth_json],
        ),
        "vote": StageDef(
            "vote", stage_label("vote"), _run_vote,
            lambda c: _ready_json(c.vote_json),
            lambda c: [c.vote_json],
        ),
        "segments": StageDef(
            "segments", stage_label("segments"), _run_segments,
            _ready_segments,
            lambda c: [c.segments_dir, c.rallies_csv],
        ),
        "merge": StageDef(
            "merge", stage_label("merge"), _run_merge,
            _ready_merge,
            lambda c: [c.merged_mp4],
        ),
        "annotate": StageDef(
            "annotate", stage_label("annotate"), _run_annotate,
            lambda c: _ready_video(c.annotated_mp4),
            lambda c: [c.annotated_mp4],
        ),
    }
    return [defs[key] for key in stage_keys(bool(cfg.annotate))]


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def run_pipeline(cfg: PipelineConfig, hooks: Hooks | None = None, cancel=None,
                 sport: str | None = None) -> dict:
    hooks = hooks or Hooks()
    sport = normalize_sport(sport)
    cfg = PipelineConfig.from_dict(cfg.to_dict(), sport=sport)  # 深拷贝，避免调用方后续修改

    problems = cfg.validate()
    if problems:
        raise ValueError("参数不合法: " + "; ".join(problems))

    work = Path(cfg.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    stem = Path(cfg.video_path).stem

    info = probe_video(cfg.video_path) or {}
    ctx = Context(cfg=cfg, work=work, stem=stem,
                  frames_dir=_newest_frames(work), fps=info.get("fps"),
                  width=info.get("width"), height=info.get("height"),
                  sport=sport)

    defs = _stage_defs(cfg)
    hooks.run_start([{"key": d.key, "label": d.label} for d in defs])
    hooks.log(f"视频: {cfg.video_path}")
    hooks.log(f"工作目录: {work}")

    started = time.time()
    total = len(defs)

    for index, stage in enumerate(defs):
        _check_cancel(cancel)

        # 不做签名比较：产物齐全可读就复用，缺文件/损坏才重跑。
        if stage.rdy(ctx):
            hooks.stage(stage.key, stage.label, "skip", index, total,
                        message="复用已有结果")
            continue

        for path in stage.artifacts(ctx):
            _remove(path)
        if stage.key == "frames":
            ctx.frames_dir = None

        hooks.stage(stage.key, stage.label, "start", index, total)
        t0 = time.time()
        try:
            stage.run(ctx, hooks, cancel)
        except Cancelled:
            raise
        except SystemExit as exc:
            err = RuntimeError(f"阶段「{stage.label}」提前退出（code={exc.code}）")
            hooks.stage(stage.key, stage.label, "error", index, total,
                        elapsed=time.time() - t0, message=str(err))
            raise err from exc
        except Exception as exc:
            hooks.stage(stage.key, stage.label, "error", index, total,
                        elapsed=time.time() - t0, message=f"{type(exc).__name__}: {exc}")
            raise

        hooks.stage(stage.key, stage.label, "done", index, total,
                    elapsed=round(time.time() - t0, 1))

    segments = [path for path in _segment_files(work) if _ready_video(path)]
    rallies = _count_rallies(ctx, hooks)
    if rallies is not None and not ctx.rallies_csv.is_file():
        try:
            _save_rallies_report(ctx, hooks, _timeline_rallies(ctx))
        except Exception as exc:  # noqa: BLE001 - 结果文件失败不影响任务结果
            hooks.log(f"生成回合结果文件失败（不影响任务结果）: {exc}", "warning")
    return {
        "work_dir": str(work),
        "output": str(ctx.merged_mp4) if _ready_video(ctx.merged_mp4) else None,
        "annotated": str(ctx.annotated_mp4) if ctx.cfg.annotate and _ready_video(ctx.annotated_mp4) else None,
        "segments": [str(p) for p in segments],
        "rallies": rallies if rallies is not None else len(segments),
        "elapsed": round(time.time() - started, 1),
    }
