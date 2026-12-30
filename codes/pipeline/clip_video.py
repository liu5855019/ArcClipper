# codes/pipeline/clip_video.py
# 根据 players json 中每帧的 frame_state 分段回合：乒乓球走发球/打球逻辑，
# 羽毛球只看 play_ball（见 detect_rallies_badminton）。
# 乒乓球回合规则:
#   1. 找连续的 play_ball 段 (时长 >= play_min_seconds), 只要满足即视为有效回合, 必定保留
#   2. 向前回溯最近的 fire_ball 段 (允许中间夹 pre_play_ball/pick_ball)
#   3. 若 fire_ball 结束与 play_ball 开始间隔 <= fire_play_gap_seconds, 则把发球并入回合
#   4. 回合区间 = fire_ball 开始 ~ play_ball 结束, 前后各留 reserve 秒
#   5. 找不到发球段时退化为: 起点 = play_ball 开始 - no_fire_head_seconds, 终点不变



# ========================= 参数配置（集中在此，改这里即可调参） =========================
# SERVE_HEAD_SECONDS: 发球前保留的秒数（发球开始前再多保留的时长）
SERVE_HEAD_SECONDS = 1.5
# NO_FIRE_HEAD_SECONDS: 未检测到发球时，打球开始前保留的秒数
NO_FIRE_HEAD_SECONDS = 2.0
# PLAY_TAIL_SECONDS: 打球后保留的秒数（打球结束后再多保留的时长）
PLAY_TAIL_SECONDS = 1.0
# MAX_FIRE_SECONDS: 最大发球时间；从打球开始往前，发球段(含发球前保留)总长超过它则截断
MAX_FIRE_SECONDS = 4.0
# OUTPUT_DIR: 输出目录；None 表示写到 players json 同目录下的 segments 文件夹
OUTPUT_DIR = None
# PLAY_MIN_SECONDS: 连续 play_ball 最短时长，短于此视为误检/回放，不算回合
PLAY_MIN_SECONDS = 0.5
# FIRE_PLAY_GAP_SECONDS: fire_ball 段结束到 play_ball 段开始的最大间隔，超过则不认为同回合
FIRE_PLAY_GAP_SECONDS = 2.0
# PRE_MIN_SECONDS: 未检测到 fire_ball 时，紧邻 play 的 pre_play_ball 段需持续的最短时长（发球被误判成准备）
PRE_MIN_SECONDS = 1.0
# ======================================================================================

import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

from codes.pipeline.clip import SEGMENT_AUDIO_BITRATE
from codes.pipeline.config import BadmintonClipParams, ClipParams
from codes.pipeline.task import SPORT_BADMINTON, normalize_sport
from codes.tools.video_utils import (
    CREATE_NO_WINDOW,
    ffmpeg_path,
    ffprobe_path,
    h264_quality_args,
    resolve_h264_encoder,
)


def frame_no(f):
    m = re.search(r"_(\d+)\.jpg$", str(f["image_path"]).replace("\\", "/"))
    return int(m.group(1)) if m else f.get("frame_index", 0)


def load_state_timeline(players_json, fps):
    """按真实帧号排序, 返回 [(frame_index, seconds, state), ...]"""
    with open(players_json, encoding="utf-8") as f:
        data = json.load(f)
    data.sort(key=frame_no)
    return [(frame_no(x), frame_no(x) / fps, x.get("frame_state", "standup")) for x in data]


def find_runs(timeline):
    """把连续相同状态压成段: [(state, start_sec, end_sec), ...]"""
    runs = []
    if not timeline:
        return runs
    cur = timeline[0][2]
    run_start_sec = timeline[0][1]
    last_sec = timeline[0][1]
    for _, sec, st in timeline[1:]:
        if st != cur:
            runs.append((cur, run_start_sec, last_sec))
            cur, run_start_sec = st, sec
        last_sec = sec
    runs.append((cur, run_start_sec, last_sec))
    return runs


def detect_rallies_table_tennis(timeline, play_min_seconds=PLAY_MIN_SECONDS, fire_play_gap_seconds=FIRE_PLAY_GAP_SECONDS,
                                pre_min_seconds=PRE_MIN_SECONDS,
                                serve_head_seconds=SERVE_HEAD_SECONDS, play_tail_seconds=PLAY_TAIL_SECONDS,
                                max_fire_seconds=MAX_FIRE_SECONDS, no_fire_head_seconds=NO_FIRE_HEAD_SECONDS):
    runs = find_runs(timeline)
    rallies = []  # (start_sec, end_sec, fire_start, fire_end, play_start, play_end)
    # 遍历每个 run, 抽出足长的 play_ball 段(时长 >= play_min_seconds), 再为它回溯发球段
    for i, (st, ps, pe) in enumerate(runs):
        if st != "play_ball" or (pe - ps) < play_min_seconds:
            continue
        # 向前回溯: 找最近的 fire_ball 段
        fire_s, fire_e = None, None
        for j in range(i - 1, -1, -1):
            fst, fs, fe = runs[j]
            if fst == "fire_ball":
                gap = ps - fe
                if gap <= fire_play_gap_seconds:
                    fire_s, fire_e = fs, fe
                    # 允许 fire 前夹 pre_play_ball, 回退到 pre 段起点
                    if j > 0 and runs[j - 1][0] == "pre_play_ball" and fe - runs[j - 1][2] <= fire_play_gap_seconds:
                        fire_s = runs[j - 1][1]
                break
            # 3. 未找到 fire: 若紧邻持续足够长的 pre_play_ball(发球可能被检测成准备), 也视为前奏
            if fst == "pre_play_ball" and fe - fs >= pre_min_seconds:
                fire_s, fire_e = fs, fe
                break
            # 跳过短过渡(standup/pre_play_ball/pick_ball), 不阻断回溯
            if fst in ("pick_ball", "standup", "pre_play_ball"):
                continue
            break
        # 没有可用发球段也保留: play_ball 已足够长, 本身就是有效回合。
        # 起点改由 no_fire_head_seconds 决定(见下方边界计算)。
        rallies.append([fire_s, pe, fire_s, fire_e, ps, pe])

    # 计算每回合的起止时间
    # 发球时长 fire_duration = 打球开始play_s - 发球开始fire_s
    # 起点规则(以打球开始往前推):
    #   1. 发球时长 > 最大发球时长    → 完整保留发球, 起点 = 发球开始 fire_s
    #   2. 发球时长+发球前保留>最大    → 用最大发球时长, 起点 = 打球开始 - 最大发球时长
    #   3. 否则                     → 起点 = 发球开始 - 发球前保留
    # 终点 = 打球结束 play_e + 打球后保留 play_tail。
    out = []
    for fs, pe, fire_s, fire_e, play_s, play_e in rallies:
        if fire_s is None:
            # 无发球段: 以打球开始前 no_fire_head_seconds 作为起点
            start = play_s - no_fire_head_seconds
        else:
            fire_duration = play_s - fire_s
            if fire_duration > max_fire_seconds:
                start = fire_s
            elif fire_duration + serve_head_seconds > max_fire_seconds:
                start = play_s - max_fire_seconds
            else:
                start = fire_s - serve_head_seconds
        start = max(start, 0.0)
        end = pe + play_tail_seconds
        out.append((start, end, fire_s if fire_s is not None else play_s,
                    fire_e if fire_e is not None else play_s, play_s, play_e))
    return out


def detect_rallies_badminton(timeline, play_min_seconds=2.0, play_gap_seconds=1.0,
                             play_head_seconds=2.0, play_tail_seconds=1.5):
    """羽毛球回合切分：只看 play_ball 段，不处理发球/前奏。

    规则:
    1. 相邻 play_ball 段之间 standup 间隔 <= play_gap_seconds 时合并为同组；
    2. 组内至少有一段连续 play_ball 时长 >= play_min_seconds，否则整组丢弃；
    3. start = 组内首个 play_ball 开始 - play_head_seconds，
       end = 组内最后一个 play_ball 结束 + play_tail_seconds。
    返回结构与乒乓球一致；羽毛球的发球字段为 None。
    """
    runs = find_runs(timeline)
    groups = []  # [first_play_start, last_play_end, max_continuous_play_duration]
    for state, play_s, play_e in runs:
        if state != "play_ball":
            continue
        duration = play_e - play_s
        if groups and play_s - groups[-1][1] <= play_gap_seconds:
            group = groups[-1]
            group[1] = max(group[1], play_e)
            group[2] = max(group[2], duration)
        else:
            groups.append([play_s, play_e, duration])

    out = []
    for play_s, play_e, max_run in groups:
        if max_run < play_min_seconds:
            continue
        start = max(0.0, play_s - play_head_seconds)
        end = play_e + play_tail_seconds
        out.append((start, end, None, None, play_s, play_e))
    return out


# 兼容旧的调用方；乒乓球逻辑保留在 detect_rallies_table_tennis。
detect_rallies = detect_rallies_table_tennis


def detect_rallies_for_sport(timeline, sport, clip_params=None, badminton_clip_params=None):
    """按运动项目分发回合检测，参数分别来自 ClipParams / BadmintonClipParams。"""
    if normalize_sport(sport) == SPORT_BADMINTON:
        params = badminton_clip_params or BadmintonClipParams()
        return detect_rallies_badminton(
            timeline,
            play_min_seconds=params.play_min_seconds,
            play_gap_seconds=params.play_gap_seconds,
            play_head_seconds=params.play_head_seconds,
            play_tail_seconds=params.play_tail_seconds,
        )
    params = clip_params or ClipParams()
    return detect_rallies_table_tennis(
        timeline,
        play_min_seconds=params.play_min_seconds,
        fire_play_gap_seconds=params.fire_play_gap_seconds,
        pre_min_seconds=params.pre_min_seconds,
        serve_head_seconds=params.serve_head_seconds,
        play_tail_seconds=params.play_tail_seconds,
        max_fire_seconds=params.max_fire_seconds,
        no_fire_head_seconds=params.no_fire_head_seconds,
    )


def to_time_str(sec):
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def _to_time_ms(sec):
    """把秒格式化为 分:秒.毫秒，例如 00:03.010。"""
    total_ms = max(0, round(float(sec) * 1000))
    minutes, rem_ms = divmod(total_ms, 60_000)
    seconds, ms = divmod(rem_ms, 1000)
    return f"{minutes:02d}:{seconds:02d}.{ms:03d}"


def write_rallies_report(out_path, rallies):
    """写出回合/分段结果 CSV：类型、序号、开始时间、结束时间、持续时间。

    回合为 detect_rallies 返回的原始候选回合；分段为按重叠合并后实际剪出的区间。
    """
    segments = merge_intervals(rallies)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["类型", "序号", "开始时间", "结束时间", "持续时间"])
        for kind, items in (("回合", rallies), ("分段", segments)):
            for index, item in enumerate(items, start=1):
                start, end = float(item[0]), float(item[1])
                writer.writerow([
                    kind,
                    index,
                    _to_time_ms(start),
                    _to_time_ms(end),
                    _to_time_ms(end - start),
                ])
    tmp.replace(out_path)
    return out_path


def detect_target_bitrate(video_path):
    """探测源视频码率, 返回 (maxrate, bufsize)。

    输出统一为 H.264（软件编码器效率约为 HEVC 的一半）:
    源是 HEVC 时目标码率 ≈ 源码率×2, 其它编码按源码率本身,
    从而使输出码率与源同档、画质不显著下降。
    探测失败或源码率异常低时回退到默认 8M。
    """
    b = None
    probe = subprocess.run(
        [ffprobe_path, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,bit_rate",
         "-of", "csv=p=0", video_path],
        check=False, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    if probe.returncode == 0 and probe.stdout.strip():
        parts = probe.stdout.strip().split(",")
        codec = (parts[0] or "").lower()
        codec_b = parts[1] if len(parts) > 1 else ""
        if codec_b and codec_b not in ("N/A", "0"):
            b = int(codec_b)
            if codec in ("hevc", "h265"):
                b *= 2  # H.264 需约 2 倍码率才能保持同等画质
    if not b or b < 6_000_000:  # 探测失败或码率异常低 -> 默认档
        b = 8_000_000
    return f"{b // 1000}k", f"{b * 2 // 1000}k"


def merge_intervals(rallies):
    """按起点排序, 把重叠或相接的区间合并为连续区间。

    重叠的重复帧只保留一份, 合并后区间数可能少于原始回合数;
    元数据(发球/打球时间)保留区间内第一个回合的, 仅用于展示。
    """
    rallies = sorted(rallies, key=lambda r: r[0])
    merged = []
    for r in rallies:
        if merged and r[0] <= merged[-1][1] + 1e-6:
            prev = merged[-1]
            merged[-1] = (prev[0], max(prev[1], r[1]), *prev[2:])
        else:
            merged.append(tuple(r))
    return merged


def _cut_segment(video_path, s, e, out_path, encoder, quality, maxrate, bufsize):
    """裁剪单个回合片段：视频重编码、音频重编码为 AAC，时间戳从 0 开始。

    不能用 `-c:a copy`：input seeking 时 AAC 可能带上关键帧前的预卷（负 PTS），
    后续按时间戳拼接成片会在触点出现异常音频包和帧间隔，播放时表现为卡顿。
    `setpts=PTS-STARTPTS` 保证视频首帧从 0 开始（不同关键帧/编码器下 input seek
    的首帧 PTS 可能是 0，也可能是 0.0167 左右）。
    """
    dur = e - s
    cmd = [ffmpeg_path, "-y", "-v", "error",
           "-ss", f"{s:.3f}", "-t", f"{dur:.3f}", "-i", str(video_path),
           "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", "setpts=PTS-STARTPTS",
           # 10bit 源（如手机 HEVC yuv420p10le）直接交给 h264_nvenc 会报
           # “10 bit encode not supported”；统一转成 8bit yuv420p，兼容所有编码器。
           "-pix_fmt", "yuv420p",
           "-c:v", encoder, *quality,
           "-maxrate", maxrate, "-bufsize", bufsize,
           "-c:a", "aac", "-b:a", SEGMENT_AUDIO_BITRATE,
           str(out_path)]
    return subprocess.run(cmd, check=False, capture_output=True, text=True,
                          creationflags=CREATE_NO_WINDOW)


def merge_segments(video_path, rallies, out_path, maxrate, bufsize):
    """把分段的回合视频按时间顺序拼接成一个视频。

    相邻区间若有重叠(重复帧)则去掉重复部分, 只保留一份;
    区间之间若有间隙, 间隙部分被丢弃(不上片头片尾留白)。
    """
    rallies = merge_intervals(rallies)
    intervals = [(r[0], r[1]) for r in rallies]
    if not intervals:
        print("没有可合并的分段")
        return None

    # 先打印合并后的分段列表, 再开始裁剪
    print(f"合并后共 {len(intervals)} 段:")
    for i, (s, e) in enumerate(intervals):
        print(f"[{i:03d}] {to_time_str(s)} - {to_time_str(e)} ({(e - s):5.2f}s)")

    # 每段用 input seeking(-ss 在 -i 前)裁剪, 快速且自动定位到最近关键帧；
    # 视频按现有编码策略重编码（首帧即关键帧），音频重编码成 AAC 并统一时间戳，
    # 再用 merge_segment_files 标准化后拼接，避免音频预卷/首帧偏移在接缝处造成卡顿。
    # 编码器按“速度优先”探测（nvenc → qsv → amf → libx264 → mf → libopenh264）；
    # 部分 ffmpeg 构建没有 libx264，会自动退到硬件编码或 libopenh264。
    # 每段都是独立编码、首帧即关键帧，concat 拼接不会缺 IDR。
    # h264_qsv 不支持 -maxrate/-bufsize 标准码率控制的问题只在 GPU 路径上出现, 这里仍统一传 maxrate/bufsize,
    # 软件编码时有效, 硬件编码时由驱动忽略或按其自身码控处理, 至少不会因编码器不存在而失败。
    # 质量策略: crf 20 兜底画质(不低于此档), -maxrate/-bufsize 由 detect_target_bitrate 按源码率给出,
    #           使输出码率与源大致同档, 既不显著降画质也不比源文件大太多。
    # 注意: 不要加 -force_key_frames, 它与 input seeking 组合会严重损害画质(整片发糊)。
    from .clip import merge_segment_files

    encoder = resolve_h264_encoder()
    quality = h264_quality_args(encoder, 20, preset="fast")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        parts = []
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None
        it = tqdm(intervals, desc="裁剪分段", unit="段") if tqdm else intervals
        for i, (s, e) in enumerate(it):
            part = tmp_dir / f"part_{i:03d}.mp4"
            sub_ok = _cut_segment(video_path, s, e, part, encoder, quality, maxrate, bufsize)
            if sub_ok.returncode != 0:
                print(f"第 {i} 段裁剪失败: {sub_ok.stderr[-300:]}")
                continue
            parts.append(part)
        if not parts:
            return None

        try:
            merge_segment_files(parts, Path(out_path))
        except (RuntimeError, ValueError) as exc:
            print(f"合并失败: {exc}")
            return None
    total_dur = sum(e - s for s, e in intervals)
    print(f"合并完成: {len(parts)} 段 -> {out_path} (总时长 {total_dur:.2f}s)")
    return str(out_path)


def clip_segments(video_path, rallies, out_dir, maxrate, bufsize):
    """保存每个回合为独立视频片段(debug 用, 与合并视频使用相同编码参数)。

    使用合并后的连续区间, 因此分段数量与最终合并视频一一对应。
    """
    rally_count = len(rallies)
    rallies = merge_intervals(rallies)
    print(f"共 {rally_count} 个回合，{len(rallies)} 个分段")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 清掉上一次的分段和临时文件, 避免合并后段数变少时残留旧文件
    for pattern in ("segment_*.mp4", ".part_*.mp4"):
        for old in out_dir.glob(pattern):
            old.unlink()
    saved = []
    encoder = resolve_h264_encoder()
    quality = h264_quality_args(encoder, 20, preset="fast")
    for i, (s, e, fs, fe, ps, pe) in enumerate(rallies):
        dur = e - s
        out = out_dir / f"segment_{i:03d}_s{s:.2f}-{e:.2f}.mp4"
        # 先写临时文件，成功后再改名，避免失败时留下 0 字节/半截分段
        part = out_dir / f".part_{i:03d}.mp4"
        sub_ok = _cut_segment(video_path, s, e, part, encoder, quality, maxrate, bufsize)
        if sub_ok.returncode == 0 and part.is_file() and part.stat().st_size > 0:
            part.replace(out)
            saved.append(str(out))
            if fs is None:
                detail = f"打球{ps:.2f}-{pe:.2f}"
            else:
                detail = f"发球{fs:.2f}-{fe:.2f} 打球{ps:.2f}-{pe:.2f}"
            print(f"[{i:03d}] {to_time_str(s)} - {to_time_str(e)} ({dur:5.2f}s)  {detail}")
        else:
            part.unlink(missing_ok=True)
            detail = (sub_ok.stderr or "").strip()[-300:] or "输出文件为空"
            print(f"[{i:03d}] 裁剪失败: {detail}")
    return saved


def main(players_json, video, out_dir=OUTPUT_DIR,
         play_min_seconds=PLAY_MIN_SECONDS, fire_play_gap_seconds=FIRE_PLAY_GAP_SECONDS,
         pre_min_seconds=PRE_MIN_SECONDS,
         serve_head_seconds=SERVE_HEAD_SECONDS, play_tail_seconds=PLAY_TAIL_SECONDS,
         max_fire_seconds=MAX_FIRE_SECONDS, no_fire_head_seconds=NO_FIRE_HEAD_SECONDS,
         debug=False, fps=None, clear_cache=False):
    """按回合切分乒乓球视频，输出合并后的视频（可选保存各分段）。

    Args:
        players_json: players json 路径
        video: 视频路径(必传)
        out_dir: 输出目录; None 表示 json 同目录下 segments 文件夹
        play_min_seconds: 连续 play_ball 最短时长
        fire_play_gap_seconds: fire→play 最大间隔
        pre_min_seconds: 无 fire 时 pre_play_ball 最短时长(视为前奏)
        serve_head_seconds: 发球前保留秒数
        play_tail_seconds: 打球后保留秒数
        max_fire_seconds: 最大发球时长(秒)
        no_fire_head_seconds: 未检测到发球时打球前保留秒数
        debug: True 时额外保存每个分段视频(segment_XXX.mp4)
        fps: 视频帧率, None 则从视频检测
        clear_cache: True 时删除已有输出并重新计算
    """
    if not video or not Path(video).exists():
        print("需要提供视频路径")
        sys.exit(1)

    # 视频帧率优先从输入视频检测，无视频则需手动传入
    vpath = video
    if fps is None:
        cap = cv2.VideoCapture(vpath)
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        cap.release()
        if fps is None:
            print("无法确定视频帧率，请传入 fps 参数")
            sys.exit(1)

    # 检查输出是否已存在
    out_dir_path = Path(out_dir) if out_dir else Path(players_json).parent
    stem = Path(video).stem if video else "merged"
    merged_path = out_dir_path / f"{stem}_cliped.mp4"
    seg_dir = out_dir_path / "segments"

    if clear_cache:
        if merged_path.exists():
            merged_path.unlink()
            print(f"已删除: {merged_path}")
        if seg_dir.exists():
            shutil.rmtree(seg_dir)
            print(f"已删除: {seg_dir}")

    if merged_path.exists():
        print(f"跳过 clip_video，输出已存在: {merged_path}")
        return str(merged_path)

    rallies = detect_rallies(
        load_state_timeline(players_json, fps),
        play_min_seconds=play_min_seconds, fire_play_gap_seconds=fire_play_gap_seconds,
        pre_min_seconds=pre_min_seconds,
        serve_head_seconds=serve_head_seconds, play_tail_seconds=play_tail_seconds,
        max_fire_seconds=max_fire_seconds, no_fire_head_seconds=no_fire_head_seconds,
    )
    print(f"共检测到 {len(rallies)} 个回合:")
    for i, (s, e, fs, fe, ps, pe) in enumerate(rallies):
        print(f"[{i:03d}] {to_time_str(s)} - {to_time_str(e)} ({(e - s):5.2f}s)")

    if rallies:
        out_dir_path.mkdir(parents=True, exist_ok=True)
        maxrate, bufsize = detect_target_bitrate(vpath)
        print(f"输出码率档位: maxrate={maxrate} bufsize={bufsize}")
        merge_segments(vpath, rallies, str(merged_path), maxrate, bufsize)
        if debug:
            clip_segments(vpath, rallies, seg_dir, maxrate, bufsize)
    return str(merged_path)
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None,
         sys.argv[2] if len(sys.argv) > 2 else None)