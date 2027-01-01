#!/usr/bin/env python3
"""Lab PC: score converted models from one or more training rounds on ONE test set and show how sure the ranking is.

  python compare.py --data day2 --exports photos369 day2

The 95% range comes from resampling whole capture moments (pause > 4 s) of the test set, because photos of the same moment are alike.
If two ranges overlap a lot, or "chance to be best" is spread over several models, the test set cannot separate those models.
"""
import argparse, json, re
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from evaluate import ROOT, coco_map, run_onnx

IOUS, REC = np.arange(0.5, 0.96, 0.05), np.linspace(0, 1, 101)


def match(preds, gts):
    """One photo: scores and, per IoU limit, which boxes are correct."""
    preds = sorted(preds, key=lambda b: -b[4])[:100]; p = np.array(preds, float).reshape(-1, 5); g = np.array(gts, float).reshape(-1, 4)
    ok = np.zeros((len(IOUS), len(p)), bool)
    if len(p) and len(g):
        wh = np.clip(np.minimum(p[:, None, 2:4], g[None, :, 2:]) - np.maximum(p[:, None, :2], g[None, :, :2]), 0, None); i = wh.prod(2)
        iou = i / ((p[:, 2:4]-p[:, :2]).prod(1)[:, None] + (g[:, 2:]-g[:, :2]).prod(1)[None] - i)
        for t, lim in enumerate(IOUS):
            free = np.ones(len(g), bool)
            for k in range(len(p)):
                v = np.where(free, iou[k], -1); j = v.argmax()
                if v[j] >= lim: ok[t, k] = True; free[j] = False
    return p[:, 4], ok, len(g)


def ap(items):
    s = np.concatenate([i[0] for i in items]); ok = np.concatenate([i[1] for i in items], 1); n = sum(i[2] for i in items)
    ok = ok[:, np.argsort(-s, kind="stable")]; out = []
    for row in ok:
        tp = row.cumsum(); r = tp / n; pr = tp / np.arange(1, len(row)+1); pr = np.maximum.accumulate(pr[::-1])[::-1]
        k = np.searchsorted(r, REC, "left"); out.append(np.where(k < len(pr), pr[np.minimum(k, len(pr)-1)], 0).mean())
    return float(np.mean(out))


def job(a):
    return a[0], run_onnx(a[1], a[2], "test")


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data", required=True); a.add_argument("--exports", nargs="+", required=True)
    a.add_argument("--rounds", type=int, default=1000); a = a.parse_args()
    data = ROOT / "datasets" / a.data; gt = json.loads((data / "test.json").read_text())
    name = {i["id"]: i["file_name"] for i in gt["images"]}; boxes = {n: [] for n in name.values()}
    for x in gt["annotations"]: b = x["bbox"]; boxes[name[x["image_id"]]].append([b[0], b[1], b[0]+b[2], b[1]+b[3]])
    t = lambda n: datetime.strptime(re.search(r"\d{8}-\d{6}-\d{3}", n).group(0), "%Y%m%d-%H%M%S-%f")
    files, moments = sorted(boxes, key=t), []
    for f in files:
        if not moments or (t(f) - t(moments[-1][-1])).total_seconds() > 4: moments.append([])
        moments[-1].append(f)
    todo = [(f"{e}/{p.stem}", p, data) for e in a.exports for p in sorted((ROOT / "exports" / e).glob("*.onnx"))]
    with ProcessPoolExecutor(4) as ex: preds = dict(ex.map(job, todo))
    M = {k: {f: match(v[f], boxes[f]) for f in files} for k, v in preds.items()}
    rng = np.random.default_rng(0); draws = [rng.integers(len(moments), size=len(moments)) for _ in range(a.rounds)]
    boot = {k: np.array([ap([m[f] for d in dr for f in moments[d]]) for dr in draws]) for k, m in M.items()}
    print(f"Test set {a.data}: {len(files)} photos, {len(gt['annotations'])} balls, {len(moments)} moments")
    rows = []
    for k in preds:
        r = coco_map(data, "test", preds[k]); lo, hi = np.percentile(boot[k], [2.5, 97.5])
        rows.append(dict(model=k, **{x: round(r[x], 4) for x in r}, low=round(float(lo), 4), high=round(float(hi), 4), check=round(ap(list(M[k].values())), 4)))
    last = [k for k in preds if k.startswith(a.exports[-1] + "/")]; best = np.argmax([boot[k] for k in last], 0)
    for r in rows: r["best_chance"] = round(float((best == last.index(r["model"])).mean()), 2) if r["model"] in last else None
    for r in rows:
        print(f"{r['model']:32s} mAP50 {r['mAP50']:.3f}  mAP50-95 {r['mAP50-95']:.3f} (95% range {r['low']:.3f} to {r['high']:.3f}, check {r['check']:.3f})  "
              f"missed {r['missed']:3d}  false {r['false']:3d}  chance to be best {r['best_chance']}")
    out = ROOT / "results" / a.data; out.mkdir(parents=True, exist_ok=True); (out / "compare.json").write_text(json.dumps(rows, indent=1))
    (out / "compare_predictions.json").write_text(json.dumps(preds))


if __name__ == "__main__":
    main()
