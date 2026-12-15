# codes/pipeline/classify_action.py
# 裁剪运动员(bbox+20%)喂给 player_action 分类模型，把模型预测类别存为 action
# 用法: python -m codes.pipeline.classify_action [input_players_json [output_json [model_path]]]
#   缺省 input=test/val/fireball_players.json, output=input(就地加 action 字段), model=models/player_action.pt
import json
import re
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import cv2
from ultralytics import YOLO


def frame_no(path):
    m = re.search(r"_(\d+)\.jpg$", path)
    return int(m.group(1))

MODEL_PATH = "models/player_action.pt"
PAD_RATIO = 0.2

ACTION_ZH = {"fire_ball": "发球", "pick_ball": "捡球", "play_ball": "打球",
             "pre_play_ball": "准备打球", "standup": "站立"}

def run(input_path, output_path=None, model_path=MODEL_PATH,
        progress: Callable[[int, int], None] | None = None):
    if output_path is None:
        output_path = str(Path(input_path).parent / f"{Path(input_path).parent.name}_3_classify_action.json")
    if Path(output_path).exists():
        print(f"跳过 classify_action，输出已存在: {output_path}")
        return output_path
    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)
    data.sort(key=lambda x: frame_no(x["image_path"]))

    print(f"加载模型 {model_path} ...")
    model = YOLO(model_path)

    # 边裁剪边推理：逐帧读图→裁剪→预测→释放，避免累积所有裁剪图占用内存
    total = 0
    pending = []    # [(person, crop_img)]

    def flush_pending():
        nonlocal total
        if not pending:
            return
        results = model.predict([c for _, c in pending], verbose=False)
        for (p, _), r in zip(pending, results):
            p["action"] = r.names[r.probs.top1]
            p["action_conf"] = round(float(r.probs.top1conf), 4)
        total += len(pending)
        pending.clear()

    frame_total = len(data)
    processed = 0
    for frame in data:
        img = cv2.imread(frame["image_path"])
        if img is None:
            print(f"警告: 无法读取 {frame['image_path']}")
            for p in frame["people"]:
                if p.get("is_player"):
                    p["action"] = None
                    p["action_conf"] = None
        else:
            h, w = img.shape[:2]
            for p in frame["people"]:
                if not p.get("is_player"):
                    continue
                x1, y1, x2, y2 = p["bbox"]
                bw, bh = x2 - x1, y2 - y1
                px, py = bw * PAD_RATIO, bh * PAD_RATIO
                nx1 = max(int(x1 - px), 0); ny1 = max(int(y1 - py), 0)
                nx2 = min(int(x2 + px), w - 1); ny2 = min(int(y2 + py), h - 1)
                crop = img[ny1:ny2 + 1, nx1:nx2 + 1]
                if crop.size == 0:
                    p["action"] = None
                    p["action_conf"] = None
                    continue
                pending.append((p, crop))
            del img
            if len(pending) >= 8:
                flush_pending()
        processed += 1
        if progress is not None:
            progress(processed, frame_total)

    flush_pending()

    for frame in data:
        for p in frame["people"]:
            if not p.get("is_player"):
                p["action"] = None
                p["action_conf"] = None

    print(f"共推理 {total} 个运动员实例")

    # 统计
    by_tid = defaultdict(lambda: defaultdict(int))
    for frame in data:
        for p in frame["people"]:
            if p.get("is_player") and p.get("action"):
                by_tid[p["track_id"]][p["action"]] += 1
    for tid, cnt in by_tid.items():
        parts = " ".join(f"{ACTION_ZH.get(k,k)}={v}" for k, v in sorted(cnt.items()))
        print(f"tid={tid}: {parts}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return output_path

if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else "test/val/fireball_players.json"
    out = sys.argv[2] if len(sys.argv) > 2 else None
    mdl = sys.argv[3] if len(sys.argv) > 3 else MODEL_PATH
    run(inp, out, mdl)