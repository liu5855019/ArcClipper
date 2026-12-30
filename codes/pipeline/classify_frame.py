# codes/pipeline/classify_frame.py
# 根据当前帧有效球员的 action 判断帧状态（乒乓球按优先级，羽毛球按有效球员聚合）
# 乒乓球优先级: fire_ball > play_ball > pre_play_ball > pick_ball > standup > other
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from .task import SPORT_BADMINTON, SPORT_TABLE_TENNIS, normalize_sport

ACTION_ZH = {
    "fire_ball": "发球",
    "play_ball": "打球",
    "pre_play_ball": "准备打球",
    "pick_ball": "捡球",
    "standup": "站立",
    "other": "其他",
}

# 优先级: 数字越小优先级越高
PRIORITY = {
    "fire_ball": 0,
    "play_ball": 1,
    "pre_play_ball": 2,
    "pick_ball": 3,
    "standup": 4,
    "other": 5,
}

# 平滑时各状态累计分的每帧衰减因子（越小对新状态越敏感，越大越平滑）
SMOOTH_DECAY = 0.75

def frame_no(frame):
    """从 image_path 提取真实视频帧号（图片名 {stem}_{frame_no}.jpg）。
    注意: json 的 frame_index 是预测输出枚举号, 不代表时间。"""
    m = re.search(r"_(\d+)\.jpg$", str(frame["image_path"]).replace("\\", "/"))
    return int(m.group(1)) if m else frame.get("frame_index", 0)

# 羽毛球单帧状态只使用这两个动作；other / 空动作 / 未知动作不参与计算。
_BADMINTON_ACTIONS = ("play_ball", "standup")
# 当前模型实际会产生（或平滑会用到）的状态，供调试表只输出需要的列。
# 乒乓球旧 pick_ball 已并入 standup；羽毛球忽略 other。
_SMOOTH_STATES = {
    SPORT_TABLE_TENNIS: (
        "fire_ball", "play_ball", "pre_play_ball", "standup", "other",
    ),
    SPORT_BADMINTON: _BADMINTON_ACTIONS,
}


def _player_conf(player):
    """读取球员动作置信度并裁剪到 [0,1]；非数值（含 bool）按 0 处理。"""
    raw_conf = player.get("action_conf")
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        return 0.0
    return max(0.0, min(1.0, float(raw_conf)))


def _classify_frame_badminton(frame):
    """羽毛球单帧原始状态：支持单打/双打任意有效人数，忽略 other。

    状态：有效球员中任意一个为 play_ball 即 play_ball，否则为 standup。
    置信度：同状态球员按 1 - Π(1-conf) 合并加分；不同状态球员按置信度占比
    share = S / (S + O) 削弱，最终 frame_conf = agree * share。
    """
    players = []
    for p in frame.get("people") or []:
        action = p.get("action")
        if action not in _BADMINTON_ACTIONS:
            continue
        players.append((action, _player_conf(p)))
    if not players:
        return None, None

    state = "play_ball" if any(action == "play_ball" for action, _ in players) else "standup"
    same = [conf for action, conf in players if action == state]
    others = [conf for action, conf in players if action != state]
    support = sum(same)
    oppose = sum(others)

    no_agree = 1.0
    for conf in same:
        no_agree *= 1.0 - conf
    agree = 1.0 - no_agree
    share = support / (support + oppose) if support + oppose > 0 else 0.0
    frame_conf = round(max(0.0, min(1.0, agree * share)), 4)
    return state, frame_conf


def classify_frame(frame, sport=None):
    """计算单帧原始状态与置信度；sport 为 badminton 时使用羽毛球算法。"""
    if normalize_sport(sport) == SPORT_BADMINTON:
        return _classify_frame_badminton(frame)
    players = []
    for p in frame.get("people") or []:
        action = p.get("action")
        if action:
            players.append((action, _player_conf(p)))
    if not players:
        return None, None
    players.sort(key=lambda x: PRIORITY.get(x[0], 99))
    best_action, best_conf = players[0]
    if len(players) >= 2:
        _, other_conf = players[1]
        frame_conf = best_conf * 0.7 + other_conf * 0.3
    else:
        frame_conf = best_conf
    return best_action, round(frame_conf, 4)


def smooth_state(scores, cur_state, cur_conf, decay=SMOOTH_DECAY):
    """指数衰减累计分数平滑：每个状态的历史累计分每帧按 decay 衰减，
    当前帧检测到的状态加上 cur_conf。累计分最高的状态胜出。
    这样一段稳定的历史状态分数高，孤立抖动帧很难将其翻转。
    scores: dict[str, float]，返回 (平滑状态, 该状态累计分, 新 scores)。"""
    new_scores = {}
    for state, v in scores.items():
        nv = v * decay
        if nv > 1e-3:               # 清掉衰减到接近零的陈旧状态
            new_scores[state] = nv
    if cur_state is not None:
        new_scores[cur_state] = new_scores.get(cur_state, 0) + (cur_conf or 0)
    if not new_scores:
        return None, None, new_scores
    best = max(new_scores, key=new_scores.get)
    return best, round(new_scores[best], 4), new_scores


def smooth_frames(data, sport=None):
    """对整组帧应用逐帧平滑（smooth_state），就地写回 frame_state/zh/conf。
    frame_conf 为胜出状态累计分占全部状态累计分的比例（0~1）。
    返回平滑后的『帧状态』统计 dict。"""
    data.sort(key=frame_no)
    stats = {}
    scores = {}
    for frame in data:
        state, conf = classify_frame(frame, sport)
        state, best_score, scores = smooth_state(scores, state, conf)
        frame["frame_state"] = state
        frame["frame_state_zh"] = ACTION_ZH.get(state) if state else None
        if best_score is None:
            frame_conf = None
        else:
            total = sum(scores.values())
            frame_conf = round(best_score / total, 4) if total > 0 else 0.0
        frame["frame_conf"] = frame_conf
        if state:
            stats[state] = stats.get(state, 0) + 1
    return stats


def vote_frames(data, vote_window=7, sport=None):
    """滑动窗口多数投票，消除孤立误判。
    优先使用输入帧已有的 frame_state（如状态平滑的结果），缺失时再用
    classify_frame 重算；就地写回 frame_state/frame_state_zh/frame_conf，
    返回统计 dict。"""
    data.sort(key=frame_no)

    raw_states = []
    raw_confs = []
    for frame in data:
        if "frame_state" in frame:
            state = frame.get("frame_state")
            conf = frame.get("frame_conf")
        else:
            state, conf = classify_frame(frame, sport)
        raw_states.append(state)
        raw_confs.append(conf)

    n = len(data)
    if n == 0:
        return {}

    half_w = vote_window // 2
    result = list(raw_states)
    vote_confs = list(raw_confs)
    for i in range(n):
        start = max(0, i - half_w)
        end = min(n, i + half_w + 1)
        window = [raw_states[j] for j in range(start, end) if raw_states[j] is not None]
        if not window:
            continue
        most_common, count = Counter(window).most_common(1)[0]
        result[i] = most_common
        vote_confs[i] = round(count / len(window), 4)

    stats = {}
    for i, frame in enumerate(data):
        state = result[i]
        frame["frame_state"] = state
        frame["frame_state_zh"] = ACTION_ZH.get(state) if state else None
        frame["frame_conf"] = vote_confs[i]
        if state:
            stats[state] = stats.get(state, 0) + 1
    return stats


def _prune_frame_data(data):
    """精简帧数据：只保留后续步骤(标注视频/clip_video)实际消费的字段。

    - frame_state_zh / num_people: 均无消费者, 删除;
    - people: 进入本阶段前已按选区只保留运动员。
    """
    for frame in data:
        frame.pop("frame_state_zh", None)
        frame.pop("num_people", None)
        frame["people"] = list(frame.get("people") or [])


def main(input_path=None, output_path=None, sport=None):
    if input_path is None:
        input_path = "test/260406_vs_wly_1/frames_20260812_214603_players.json"
    if output_path is None:
        output_path = str(Path(input_path).parent / f"{Path(input_path).parent.name}_4_classify_frame.json")

    if Path(output_path).exists():
        print(f"跳过 classify_frame，输出已存在: {output_path}")
        return output_path

    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    stats = {}
    combos = {}
    is_badminton = normalize_sport(sport) == SPORT_BADMINTON
    for frame in data:
        state, conf = classify_frame(frame, sport)
        frame["frame_state"] = state
        frame["frame_state_zh"] = ACTION_ZH.get(state) if state else None
        frame["frame_conf"] = conf
        if state:
            stats[state] = stats.get(state, 0) + 1

        if is_badminton:
            continue
        # 乒乓球统计两个运动员的 action 组合
        players = [p for p in (frame.get("people") or []) if p.get("action")]
        players.sort(key=lambda p: p.get("track_id", 0))
        names = [ACTION_ZH.get(p["action"], p["action"]) for p in players]
        if len(players) >= 2:
            a1, a2 = names[0], names[1]
            key = f"{a1} + {a2}" if a1 <= a2 else f"{a2} + {a1}"
        elif len(players) == 1:
            key = names[0]
        else:
            key = "无"
        state_zh = ACTION_ZH.get(state, state) if state else "-"
        combos[(key, state_zh)] = combos.get((key, state_zh), 0) + 1

    _prune_frame_data(data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"共 {len(data)} 帧\n")
    print("【帧状态】")
    for action, cnt in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"  {ACTION_ZH.get(action, action):6s}: {cnt:>4}帧")

    if not is_badminton:
        print("\n【运动员组合 → 帧状态】")
        for (combo, state_zh), cnt in sorted(combos.items(), key=lambda x: -x[1]):
            print(f"  {combo:20s} → {state_zh:6s}  {cnt:>4}帧")

    print(f"\n已保存到 {output_path}")
    return output_path


def smooth_main(input_path=None, output_path=None, sport=None):
    if input_path is None:
        input_path = "test/260406_vs_wly_1/frames_20260812_214603_players.json"
    if output_path is None:
        output_path = str(Path(input_path).parent / f"{Path(input_path).parent.name}_5_smooth.json")

    if Path(output_path).exists():
        print(f"跳过 smooth_main，输出已存在: {output_path}")
        return output_path

    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    stats = smooth_frames(data, sport)

    # 拿到的是全量中间帧数据, 写出前精简(见 _prune_frame_data)
    _prune_frame_data(data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"共 {len(data)} 帧\n")
    print("【平滑后帧状态】")
    for action, cnt in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"  {ACTION_ZH.get(action, action):6s}: {cnt:>4}帧")

    print(f"\n已保存到 {output_path}")
    return output_path


def debug_smooth_main(input_path=None, output_path=None, sport=None):
    """导出状态平滑调试表：每帧的原始状态、各状态累计分变化和平滑结果。"""
    if input_path is None:
        input_path = "test/260406_vs_wly_1/frames_20260812_214603_players.json"
    if output_path is None:
        output_path = str(Path(input_path).with_name(f"{Path(input_path).stem}_debug.csv"))

    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)
    data.sort(key=frame_no)

    # CSV 表头：帧号、原始状态、conf、当前项目实际会用到的各状态累计分、平滑后
    states = _SMOOTH_STATES[normalize_sport(sport)]
    zh = ACTION_ZH
    header = ["frame_no", "raw_state", "raw_conf"] + [f"{zh[s]}({s})" for s in states] + ["smoothed"]

    rows = []
    scores = {}
    for frame in data:
        state, conf = classify_frame(frame, sport)
        old_scores = scores
        smoothed, _, scores = smooth_state(scores, state, conf)

        row = [frame_no(frame), zh.get(state, "None") if state else "None",
               f"{conf:.3f}" if conf is not None else ""]
        for s in states:
            old = old_scores.get(s, 0)
            decayed = old * SMOOTH_DECAY
            new = scores.get(s, 0)
            if state == s:
                row.append(f"{decayed:.3f}+{conf:.3f}={new:.3f}")
            else:
                row.append(f"{old:.3f}->{new:.3f}")
        row.append(zh.get(smoothed, "None") if smoothed else "None")
        rows.append(row)

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"平滑调试表已写入: {output_path} ({len(rows)} 行)")
    return output_path


def vote_main(input_path=None, output_path=None, vote_window=7, sport=None):
    if input_path is None:
        input_path = "test/260406_vs_wly_1/frames_20260812_214603_players.json"
    if output_path is None:
        output_path = str(Path(input_path).parent / f"{Path(input_path).parent.name}_6_vote.json")

    if Path(output_path).exists():
        print(f"跳过 vote_main，输出已存在: {output_path}")
        return output_path

    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    stats = vote_frames(data, vote_window, sport)

    # 拿到的是全量中间帧数据, 写出前精简(见 _prune_frame_data)
    _prune_frame_data(data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"共 {len(data)} 帧\n")
    print("【投票后帧状态】")
    for action, cnt in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"  {ACTION_ZH.get(action, action):6s}: {cnt:>4}帧")

    print(f"\n已保存到 {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="帧状态分类 / 状态平滑 / 滑动投票")
    parser.add_argument("input_path", nargs="?", help="输入 JSON")
    parser.add_argument("output_path", nargs="?", help="输出路径")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smooth", action="store_true", help="只做状态平滑")
    mode.add_argument(
        "--debug-smooth", action="store_true", help="导出状态平滑调试 CSV",
    )
    mode.add_argument("--vote", action="store_true", help="只做滑动投票")
    parser.add_argument(
        "--sport", choices=("table_tennis", "tt", "badminton", "乒乓球", "羽毛球"),
        default=None, help="运动项目（默认乒乓球）",
    )
    parser.add_argument("--vote-window", type=int, default=7, help="投票窗口帧数")
    ns = parser.parse_args()
    if ns.debug_smooth:
        debug_smooth_main(ns.input_path, ns.output_path, sport=ns.sport)
    elif ns.vote:
        vote_main(
            ns.input_path,
            ns.output_path,
            vote_window=ns.vote_window,
            sport=ns.sport,
        )
    elif ns.smooth:
        smooth_main(ns.input_path, ns.output_path, sport=ns.sport)
    else:
        main(ns.input_path, ns.output_path, sport=ns.sport)
