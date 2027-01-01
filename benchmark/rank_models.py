#!/usr/bin/env python3
"""Mac: python3 rank_models.py transfer/day2 GROUND_TRUTH.json . Ranks the models: 50% accuracy, 25% live FPS, 25% delay."""
import csv, json, os, sys
import numpy as np
from pathlib import Path
here = Path(__file__).resolve().parent; D = Path(sys.argv[1]); g = json.load(open(sys.argv[2]))
src = (here / "compare.py").read_text(); exec(src[src.index("IOUS, REC"):src.index("def job")])
N = {i["id"]: i["file_name"] for i in g["images"]}; G = {n: [] for n in N.values()}
for a in g["annotations"]: x, y, w, h = a["bbox"]; G[N[a["image_id"]]].append([x, y, x+w, y+h])
S = {r["model"]: r for r in csv.DictReader(open(D / "summary.csv")) if r["where"].startswith("Jetson")}
L = {r["model"]: r for r in map(json.loads, open(D / "results/pipeline_yuyv.jsonl"))}; assert set(L) == set(S) and len(L) == 6
R = []
for m, l in L.items():
    M = [match(p, G[n]) for n, p in json.load(open(D / ("results/half_size_%s.json" % m)))["yuyv"].items()]; assert len(M) == len(G)
    ok = [(o[0][s >= .25], n) for s, o, n in M]; s = S[m]
    R.append(dict(model=m[:-3], acc=ap(M), missed=sum(n - int(o.sum()) for o, n in ok), false=sum(int((~o).sum()) for o, n in ok), full=float(s["mAP50-95"]), fps=min(l["fps"], 30.0), delay=l["delay_ms"],
                  p95=l["delay_p95_ms"], net=l["network_ms"], cpu=l["cpu_percent"], skipped=l["skipped"], only=s["fps"], ram=s["ram_MB"], par=s["params_M"], gf=s["GFLOPs"], balls=l["balls"]))
A, F, Q = max(r["acc"] for r in R), max(r["fps"] for r in R), min(r["delay"] for r in R)
sc = lambda r, w=.5, f=.25: 100 * (w*r["acc"]/A + f*r["fps"]/F + (1-w-f)*Q/r["delay"])
for w, f in ((.3, .35), (.5, .25), (.7, .15), (.9, .05), (.5, .5), (.5, 0)): print(w, f, [(r["model"], round(sc(r, w, f), 2)) for r in sorted(R, key=lambda r: -sc(r, w, f))])
R.sort(key=lambda r: -sc(r))
with open(D / "ranked_models.csv", "w", newline="") as o:
    c = csv.writer(o); c.writerow("rank,model,score,mAP50-95,missed_balls,false_boxes,live_fps,delay_ms,delay_p95_ms,network_ms,pictures_skipped,cpu_percent,fps_model_only,ram_MB,params_M,GFLOPs,camera,model_input,measured_on".split(","))
    for i, r in enumerate(R, 1): c.writerow([i, r["model"], "%.1f" % sc(r), "%.3f" % r["acc"], r["missed"], r["false"], r["fps"], r["delay"], r["p95"], r["net"], r["skipped"], r["cpu"], r["only"], r["ram"], r["par"], r["gf"], "YUYV 640x360 parallel", "512x288", "Jetson FP16"])
print([(r["model"], round(r["acc"], 4), r["full"], r["balls"]) for r in R])
