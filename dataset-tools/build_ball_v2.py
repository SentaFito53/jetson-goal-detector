#!/usr/bin/env python3
"""Build data/ball_v2: hand labels + corrected auto-labels, split by capture burst, augmented training set.

  .venv/bin/python dataset-tools/build_ball_v2.py   (run from the project folder)

Hand labels come from labels/export_ls. The other images use labels/preannotations.json (auto-label model best.pt),
corrected with the lists below after every image was looked at. Validation images are never augmented.
"""
import json, os, re, shutil
import cv2
import numpy as np

RAW, OUT, COPIES = "dataset/raw", "data/ball_v2", 3
W, H = 1280, 720
# Whole capture bursts held out, so no near-identical frame is in both sets.
VAL = [(57, 64), (91, 105), (297, 312), (331, 347)]
# Ball only a faint sliver at the image edge: neither a fair positive nor a fair negative.
EXCLUDE = {11, 21, 157, 160, 161, 252, 271, 313, 349}
CAP = range(202, 215)            # white cap at the top left was detected as a ball
BOTTOM_BALL = (759, 672, 911, 720)
TWO_BALLS = [(914, 618, 1140, 720), (1137, 615, 1280, 720)]
ADD = {202: [BOTTOM_BALL], 212: [BOTTOM_BALL], 333: [(669, 640, 861, 720)],
       **{i: TWO_BALLS for i in range(326, 331)}, **{i: [(440, 676, 592, 720)] for i in (294, 295, 296)}}


def core(name):
    return re.search(r"img_\d+_.*", name).group(0)


def auto_boxes(idx, result):
    boxes = []
    for r in result:
        v = r["value"]
        x, y, w, h = v["x"] * W / 100, v["y"] * H / 100, v["width"] * W / 100, v["height"] * H / 100
        if idx in CAP and x < 5 and y < 5:
            continue
        if idx == 207 and x > 500 and y < 20:      # fingers
            continue
        boxes.append([x, y, x + w, y + h])
    if idx in (208, 209, 212):                     # one ball split into two boxes: merge
        ball = [b for b in boxes if b[1] < 400]
        boxes = [b for b in boxes if b[1] >= 400]
        boxes.append([min(b[0] for b in ball), min(b[1] for b in ball), max(b[2] for b in ball), max(b[3] for b in ball)])
    return boxes + [list(b) for b in ADD.get(idx, [])]


def to_yolo(b):
    x1, y1, x2, y2 = max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)
    return f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}"


def augment(img, rng):
    """Lighting, colour, blur and noise changes. The ball does not move, so its boxes stay valid."""
    x = img.astype(np.float32) / 255
    x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.5) * rng.uniform(0.5, 1.25)
    x *= rng.uniform(0.85, 1.15, 3)                                    # white balance
    grey = x.mean(2, keepdims=True)
    x = grey + (x - grey) * rng.uniform(0.3, 1.3)                      # saturation
    if rng.random() < 0.5:                                             # soft shadow band
        a, c = rng.uniform(0, np.pi), rng.uniform(-300, 300)
        yy, xx = np.mgrid[0:H, 0:W]
        d = np.abs((xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a) - c)
        x *= (1 - rng.uniform(0.2, 0.5) / (1 + np.exp((d - rng.uniform(60, 220)) / 15)))[..., None]
    if rng.random() < 0.5:                                             # motion blur
        k = int(rng.integers(5, 16))
        m = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        line = np.zeros((k, k), np.float32); line[k // 2] = 1
        line = cv2.warpAffine(line, m, (k, k))
        x = cv2.filter2D(x.astype(np.float32), -1, line / line.sum(), borderType=cv2.BORDER_REFLECT)
    x = x + rng.normal(0, rng.uniform(0, 0.04), x.shape)
    x = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", x, [1, int(rng.integers(40, 90))])[1], 1)


def main():
    hand = {core(f): f for f in os.listdir("labels/export_ls/images")}
    auto = {os.path.basename(t["data"]["image"]): t["predictions"][0]["result"] for t in json.load(open("labels/preannotations.json"))}
    shutil.rmtree(OUT, ignore_errors=True)
    for s in ("train", "val"):
        os.makedirs(f"{OUT}/images/{s}"); os.makedirs(f"{OUT}/labels/{s}")
    rng = np.random.default_rng(0)
    stats = {s: dict(originals=0, hand=0, no_ball=0, balls=0, files=0) for s in ("train", "val")}
    for name in sorted(f for f in os.listdir(RAW) if f.endswith(".jpg")):
        idx = int(name[4:9])
        if idx in EXCLUDE and name not in hand:
            continue
        split = "val" if any(a <= idx <= b for a, b in VAL) else "train"
        if name in hand:
            lines = open(f"labels/export_ls/labels/{hand[name][:-4]}.txt").read().split("\n")
            lines = [l for l in lines if l.strip()]
        else:
            lines = [to_yolo(b) for b in auto_boxes(idx, auto[name])]
        img = cv2.imread(f"{RAW}/{name}")
        assert img is not None and img.shape == (H, W, 3), name
        text = "".join(l + "\n" for l in lines)
        shutil.copy2(f"{RAW}/{name}", f"{OUT}/images/{split}/{name}")
        open(f"{OUT}/labels/{split}/{name[:-4]}.txt", "w").write(text)
        n = COPIES if split == "train" else 0
        for k in range(n):
            cv2.imwrite(f"{OUT}/images/{split}/{name[:-4]}_aug{k}.jpg", augment(img, rng), [1, 92])
            open(f"{OUT}/labels/{split}/{name[:-4]}_aug{k}.txt", "w").write(text)
        s = stats[split]
        s["originals"] += 1; s["hand"] += name in hand; s["no_ball"] += not lines; s["balls"] += len(lines); s["files"] += 1 + n
    open(f"{OUT}/data.yaml", "w").write("train: images/train\nval: images/val\nnames:\n  0: ball\n")
    for s, v in stats.items():
        print(s, v)


if __name__ == "__main__":
    main()
