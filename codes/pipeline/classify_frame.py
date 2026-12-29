# codes/pipeline/classify_frame.py
# 根据当前帧有效球员的 action 判断帧状态（乒乓球按优先级，羽毛球按有效球员聚合）
# 乒乓球优先级: fire_ball > play_ball > pre_play_ball > pick_ball > standup > other
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from .task import SPORT_BADMINTON, normalize_sport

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

# 中文名 -> 优先级数字，用于组合展示时稳定比较（未知状态统一排在最后）
_ZH_PRIORITY = {zh: PRIORITY.get(action, 99) for action, zh in ACTION_ZH.items()}

# 平滑时各状态累计分的每帧衰减因子（越小对新状态越敏感，越大越平滑）
SMOOTH_DECAY = 0.75

def frame_no(frame):
    """从 image_path 提取真实视频帧号（图片名 {stem}_{frame_no}.jpg）。
    注意: json 的 frame_index 是预测输出枚举号, 不代表时间。"""
    m = re.search(r"_(\d+)\.jpg$", str(frame["image_path"]).replace("\\", "/"))
    return int(m.group(1)) if m else frame.get("frame_index", 0)

# 羽毛球单帧状态只使用这两个动作；other / 空动作 / 未知动作不参与计算。
_BADMINTON_ACTIONS = ("play_ball", "standup")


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
        raw_conf = p.get("action_conf")
        if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
            conf = 0.0
        else:
            conf = max(0.0, min(1.0, float(raw_conf)))
        players.append((action, conf))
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
    for p in frame["people"]:
        if p.get("action"):
            players.append((p["action"], p.get("action_conf", 0)))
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
    返回平滑后的『帧状态』统计 dict。"""
    data.sort(key=frame_no)
    stats = {}
    scores = {}
    for frame in data:
        state, conf = classify_frame(frame, sport)
        state, _, scores = smooth_state(scores, state, conf)
        frame["frame_state"] = state
        frame["frame_state_zh"] = ACTION_ZH.get(state) if state else None
        frame["frame_conf"] = conf
        if state:
            stats[state] = stats.get(state, 0) + 1
    return stats


def vote_frames(data, vote_window=7, sport=None):
    """滑动窗口多数投票，消除孤立误判。
    就地写回 frame_state/frame_state_zh/frame_conf，返回统计 dict。"""
    data.sort(key=frame_no)

    raw_states = []
    raw_confs = []
    for frame in data:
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
    for frame in data:
        state, conf = classify_frame(frame, sport)
        frame["frame_state"] = state
        frame["frame_state_zh"] = ACTION_ZH.get(state) if state else None
        frame["frame_conf"] = conf
        if state:
            stats[state] = stats.get(state, 0) + 1

        # 统计两个运动员的 action 组合
        players = [p for p in frame["people"] if p.get("action")]
        players.sort(key=lambda p: p.get("track_id", 0))
        if len(players) >= 2:
            a1 = ACTION_ZH.get(players[0]["action"], players[0]["action"])
            a2 = ACTION_ZH.get(players[1]["action"], players[1]["action"])
            key = f"{a1} + {a2}" if a1 <= a2 else f"{a2} + {a1}"
        elif len(players) == 1:
            key = ACTION_ZH.get(players[0]["action"], players[0]["action"])
        else:
            key = "无"
        combos[key] = combos.get(key, 0) + 1

    _prune_frame_data(data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"共 {len(data)} 帧\n")
    print("【帧状态】")
    for action, cnt in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"  {ACTION_ZH.get(action, action):6s}: {cnt:>4}帧")

    print("\n【运动员组合 → 帧状态】")
    for combo, cnt in sorted(combos.items(), key=lambda x: -x[1]):
        # 从 combo 推导帧状态
        parts = combo.replace(" ", "").split("+")
        if len(parts) == 2:
            best = min(parts, key=lambda a: _ZH_PRIORITY.get(a, 99))
            state_zh = best
        elif len(parts) == 1 and parts[0] != "无":
            state_zh = parts[0]
        else:
            state_zh = "-"
        print(f"  {combo:20s} → {state_zh:6s}  {cnt:>4}帧")

    print(f"\n已保存到 {output_path}")
    return output_path


def smooth_main(input_path=None, output_path=None, sport=None):
    if input_path is None:
        input_path = "test/260406_vs_wly_1/frames_20260812_214603_players.json"
    if output_path is None:
        output_path = str(Path(input_path).parent / f"{Path(input_path).parent.name}_4_2_class_frame_smooth.json")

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


def debug_main(input_path=None, output_path=None, sport=None):
    if input_path is None:
        input_path = "test/260406_vs_wly_1/frames_20260812_214603_players.json"
    if output_path is None:
        output_path = str(Path(input_path).with_name(f"{Path(input_path).stem}_debug.csv"))

    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)
    data.sort(key=frame_no)

    # CSV 表头：帧号、原始状态、conf、各状态累计分、平滑后
    states = list(ACTION_ZH.keys())
    zh = ACTION_ZH
    header = ["frame_no", "raw_state", "raw_conf"] + [f"{zh[s]}({s})" for s in states] + ["smoothed"]

    rows = []
    scores = {}
    # 与 smooth_state() 相同的指数衰减逻辑, 这里内联复制不是为了复用, 而是
    # 需要逐帧导出 old->new 的过程值(旧分/frames的下一个)供人工核对平滑效果。
    for frame in data:
        state, conf = classify_frame(frame, sport)
        old = dict(scores)
        new_scores = {}
        for s, v in scores.items():
            nv = v * SMOOTH_DECAY
            if nv > 1e-3:
                new_scores[s] = nv
        if state is not None:
            new_scores[state] = new_scores.get(state, 0) + (conf or 0)
        scores = new_scores
        if not scores:
            best = None
        else:
            best = max(scores, key=scores.get)

        row = [frame_no(frame), zh.get(state, "None") if state else "None",
               f"{conf:.3f}" if conf is not None else ""]
        for s in states:
            ov = old.get(s, 0)
            nv = scores.get(s, 0)
            if state == s:
                row.append(f"{ov:.3f}+{conf:.3f}={nv:.3f}")
            else:
                row.append(f"{ov:.3f}->{nv:.3f}")
        row.append(zh.get(best, "None") if best else "None")
        rows.append(row)

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"调试表已写入: {output_path} ({len(rows)} 行)")
    return output_path


def vote_main(input_path=None, output_path=None, vote_window=7, sport=None):
    if input_path is None:
        input_path = "test/260406_vs_wly_1/frames_20260812_214603_players.json"
    if output_path is None:
        output_path = str(Path(input_path).parent / f"{Path(input_path).parent.name}_4_3_class_frame_vote.json")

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
    args = [a for a in sys.argv[1:] if a not in ("--smooth", "--debug", "--vote")]
    smooth = "--smooth" in sys.argv
    debug = "--debug" in sys.argv
    vote = "--vote" in sys.argv
    input_path = args[0] if len(args) > 0 else None
    output_path = args[1] if len(args) > 1 else None
    if debug:
        debug_main(input_path, output_path)
    elif vote:
        vote_main(input_path, output_path)
    elif smooth:
        smooth_main(input_path, output_path)
    else:
        main(input_path, output_path)
