#!/usr/bin/env python3
"""Mac: turn one long recording into two small, distinct photo sets (train and test) with auto-labels for Label Studio.

  python prepare_recording.py --images dataset/day2_train --name day2      (run from the project folder, with its .venv)

1. Runs the auto-label model on every photo.
2. Drops photos that look the same as one already kept (same picture and same ball positions).
3. Splits by capture moment (a pause of more than 4 s starts a new moment), so no moment is in both sets.
Originals are not changed. Writes dataset/<name>_label_train, dataset/<name>_label_test and one JSON for each.
"""
import argparse, json, subprocess, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image

P = argparse.ArgumentParser()
P.add_argument("--images", required=True); P.add_argument("--name", required=True)
P.add_argument("--model", default="runs/detect/ball_v2_yolo26s/weights/best.pt")
P.add_argument("--test-share", type=float, default=0.2)
P.add_argument("--conf", type=float, default=0.25); P.add_argument("--device", default="mps")
P.add_argument("--line", type=int, nargs=2, default=None, help="top and bottom y of the goal line in pixels: long flat boxes inside it are false and are dropped")
a = P.parse_args()
ROOT = Path.cwd(); SRC = Path(a.images).resolve(); SRC.relative_to(ROOT)
files = sorted(SRC.glob("*.jpg"))
cache = ROOT / "dataset" / f"{a.name}_detections.json"

if cache.exists() and set(json.loads(cache.read_text())) == {f.name for f in files}:
    det = json.loads(cache.read_text())
else:
    from ultralytics import YOLO
    model, det = YOLO(a.model), {}
    for i in range(0, len(files), 16):
        for f, r in zip(files[i:i+16], model.predict([str(f) for f in files[i:i+16]], conf=a.conf, imgsz=640, device=a.device, verbose=False)):
            det[f.name] = dict(size=[r.orig_shape[1], r.orig_shape[0]], boxes=[[round(v, 1) for v in b] + [round(s, 3)] for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())])
    cache.write_text(json.dumps(det))
    print(f"auto-labeled {len(det)} photos")

if a.line:
    n = 0
    for d in det.values():
        good = [b for b in d["boxes"] if not (b[1] >= a.line[0] and b[3] <= a.line[1] and b[2]-b[0] > 2*(b[3]-b[1]))]
        n += len(d["boxes"]) - len(good); d["boxes"] = good
    print(f"dropped {n} long flat boxes on the goal line")

def small(f):
    x = Image.open(f); x.draft("RGB", (320, 180)); x = np.asarray(x.convert("RGB").resize((96, 54)), np.float32)
    return x - np.median(x, axis=(0, 1), keepdims=True)
from concurrent.futures import ThreadPoolExecutor
S = list(ThreadPoolExecutor(8).map(small, files))
time = [datetime.strptime("-".join(f.stem.split("_")[2:]), "%Y%m%d-%H%M%S-%f") for f in files]
moment = [0]
for p, q in zip(time, time[1:]): moment.append(moment[-1] + ((q - p).total_seconds() > 4))

def centers(f): return [((b[0]+b[2])/2, (b[1]+b[3])/2) for b in det[f.name]["boxes"]]
def same(i, j):
    if (np.abs(S[i] - S[j]).max(-1) > 45).mean() > 0.005: return False       # another picture
    A, B = centers(files[i]), centers(files[j])
    return len(A) == len(B) and all(min((np.hypot(x-u, y-v) for u, v in B)) < 15 for x, y in A)
keep = []
for i in range(len(files)):
    if not any(same(i, j) for j in keep): keep.append(i)

# Test: whole moments, spread evenly over the recording, until the wanted share is reached.
per = {}
for i in keep: per.setdefault(moment[i], []).append(i)
ms, test, step = sorted(per), set(), 5
for start in (2, 0, 4, 1, 3):
    for m in ms[start::step]:
        if sum(len(per[t]) for t in test) + len(per[m]) <= a.test_share * len(keep) * 1.05: test.add(m)
    if sum(len(per[t]) for t in test) >= a.test_share * len(keep) * 0.9: break

print(f"{len(files)} photos, {moment[-1]+1} moments, {len(keep)} distinct photos kept")
for part, idx in (("train", [i for i in keep if moment[i] not in test]), ("test", [i for i in keep if moment[i] in test])):
    out = ROOT / "dataset" / f"{a.name}_label_{part}"
    if out.exists(): sys.exit(f"{out} already exists, not replaced")
    out.mkdir()
    subprocess.run(["cp", "-cp", *[str(files[i]) for i in idx], str(out)], check=True)
    tasks = []
    for i in idx:
        d = det[files[i].name]; w, h = d["size"]
        res = [dict(from_name="label", to_name="image", type="rectanglelabels", original_width=w, original_height=h, image_rotation=0, score=s,
                    value=dict(x=100*x1/w, y=100*y1/h, width=100*(x2-x1)/w, height=100*(y2-y1)/h, rotation=0, rectanglelabels=["ball"]))
               for x1, y1, x2, y2, s in d["boxes"]]
        tasks.append(dict(data=dict(image=f"/data/local-files/?d={(out / files[i].name).relative_to(ROOT)}"),
                          predictions=[dict(model_version="ball_v2", score=max([r["score"] for r in res], default=0.0), result=res)]))
    js = ROOT / "labels" / f"preannotations_{a.name}_{part}.json"; js.write_text(json.dumps(tasks, indent=1))
    n = [len(t["predictions"][0]["result"]) for t in tasks]
    print(f"{part}: {len(tasks)} photos from {len({moment[i] for i in idx})} moments, {sum(n)} boxes, {n.count(0)} without a box, "
          f"{sum(r['score'] < 0.6 for t in tasks for r in t['predictions'][0]['result'])} uncertain boxes -> {js.name}")
