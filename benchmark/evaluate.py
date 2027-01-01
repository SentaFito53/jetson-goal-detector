#!/usr/bin/env python3
"""Lab PC: accuracy of exported models on the test images, and the final table with the Jetson speed results.

  python evaluate.py            all models in exports/<dataset>, plus results/<dataset>/*.json from the Jetson
"""
import argparse, contextlib, csv, hashlib, io, json, sys
from pathlib import Path
import cv2
import numpy as np
from bench_core import SCORE_MIN, SCORE_USE, needs_nms, postprocess, preprocess

ROOT = Path(__file__).resolve().parent.parent


def images(data, split):
    return sorted((Path(data) / "images" / split).glob("*.jpg"))


def run_torch(model, data, split, size):
    import torch
    model.eval(); out = {}
    with torch.no_grad():
        for p in images(data, split):
            img = cv2.imread(str(p)); x, s = preprocess(img, *size)
            r = model([torch.from_numpy(x[0]).cuda()])[0]
            out[p.name] = [[*(float(v) / s for v in b), float(c)] for b, c in zip(r["boxes"], r["scores"])]
    return out


def run_onnx(path, data, split):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    h, w = s.get_inputs()[0].shape[2:]; out = {}
    for p in images(data, split):
        img = cv2.imread(str(p)); x, sc = preprocess(img, w, h)
        b, c = s.run(["boxes", "scores"], {"images": x})
        b, c = postprocess(b, c, sc, img.shape, needs_nms(Path(path).stem), SCORE_MIN)
        out[p.name] = [[*map(float, bb), float(cc)] for bb, cc in zip(b, c)]
    return out


def coco_map(data, split, preds):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(Path(data) / f"{split}.json"))
        ids = {i["file_name"]: i["id"] for i in gt.dataset["images"]}
        missing = set(ids) - set(preds)
        det = [dict(image_id=ids[f], category_id=1, bbox=[b[0], b[1], b[2]-b[0], b[3]-b[1]], score=b[4])
               for f, bs in preds.items() for b in bs]
        ap = [0.0, 0.0]
        if det:
            e = COCOeval(gt, gt.loadRes(det), "bbox"); e.evaluate(); e.accumulate(); e.summarize(); ap = e.stats[:2]
    if missing:
        raise SystemExit(f"{len(missing)} {split} images have no predictions; the image sets differ.")
    tp = fp = n = 0
    for f, i in ids.items():
        g = np.array([a["bbox"] for a in gt.imgToAnns.get(i, [])], float).reshape(-1, 4); g[:, 2:] += g[:, :2]
        n += len(g); used = set()
        for b in sorted((b for b in preds[f] if b[4] >= SCORE_USE), key=lambda b: -b[4]):
            v = np.zeros(0)
            if len(g):
                wh = np.clip(np.minimum(b[2:4], g[:, 2:]) - np.maximum(b[:2], g[:, :2]), 0, None); inter = wh.prod(1)
                v = inter / ((b[2]-b[0])*(b[3]-b[1]) + (g[:, 2:]-g[:, :2]).prod(1) - inter); v[list(used)] = 0
            if len(v) and v.max() >= 0.5:
                used.add(int(v.argmax())); tp += 1
            else:
                fp += 1
    return {"mAP50-95": float(ap[0]), "mAP50": float(ap[1]), "precision": tp/max(tp+fp, 1), "recall": tp/max(n, 1),
            "missed": n-tp, "false": fp}


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--split", default="test"); a = a.parse_args()
    name = a.data or (ROOT / "datasets/CURRENT").read_text().strip()
    data, rows = ROOT / "datasets" / name, []
    res = ROOT / "results" / name; res.mkdir(parents=True, exist_ok=True)
    for p in sorted((ROOT / "exports" / name).glob("*.onnx")):
        meta = json.loads(p.with_suffix(".json").read_text())
        rows.append(dict(model=p.stem, where="PC (ONNX)", input=meta["input"], params_M=meta["params_M"], GFLOPs=meta["GFLOPs"],
                         **coco_map(data, a.split, run_onnx(p, data, a.split))))
        for j in sorted(res.glob(f"{p.stem}.fp*.json")):
            r = json.loads(j.read_text())
            if r["split"] != a.split or r["onnx_md5"] != hashlib.md5(p.read_bytes()).hexdigest():
                print("skipped, made from another model or image set:", j.name); continue
            rows.append({**rows[-1], "where": f"Jetson {r['precision'].upper()}", **coco_map(data, a.split, r["predictions"]), **r["speed"]})
    if not rows:
        sys.exit("No exported models. Run export_all.py first.")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(res / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    show = [k for k in ("model", "where", "mAP50", "mAP50-95", "missed", "false", "total_ms", "infer_ms", "fps", "ram_MB") if k in keys]
    widths = [max(len(k), *(len(fmt(r.get(k, "-"))) for r in rows)) for k in show]
    for r in [dict(zip(show, show))] + rows:
        print("  ".join(fmt(r.get(k, "-")).ljust(w) for k, w in zip(show, widths)))
    print("\nSaved:", res / "summary.csv")


if __name__ == "__main__":
    main()
