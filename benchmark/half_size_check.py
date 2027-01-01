#!/usr/bin/env python3
"""Jetson: python3 half_size_check.py [MODEL] . Do detections on the test photos change when pictures are read at 640x360? Saves predictions for scoring."""
import glob, json, os, sys
import cv2
import numpy as np
import bench_jetson as bj
from bench_core import SCORE_MIN, needs_nms, postprocess, preprocess
from live_fps import prepare
name = sys.argv[1] if len(sys.argv) > 1 else "yolov5n_s0"; m = bj.Model(bj.build(os.path.join(bj.HERE, "models", name + ".onnx"), "fp16")); buf = np.empty((1, 3, 288, 512), np.float32)


def yuyv(img):                                       # what an uncompressed 640x360 camera picture keeps: half the colour columns
    y = cv2.cvtColor(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2YUV)
    y[:, 1::2, 1:] = y[:, ::2, 1:]; return cv2.cvtColor(y, cv2.COLOR_YUV2BGR)


out = {k: {} for k in ("full", "full_fast_prepare", "half", "yuyv")}
for f in sorted(glob.glob(os.path.join(bj.HERE, "images", "*.jpg"))):
    img = cv2.imread(f)
    for k, p in (("full", img), ("full_fast_prepare", img), ("half", cv2.imread(f, cv2.IMREAD_REDUCED_COLOR_2)), ("yuyv", yuyv(img))):
        x, s = preprocess(p, 512, 288) if k == "full" else prepare(p, 512, 288, buf); b, c = m(x); b, c = postprocess(b, c, s, p.shape, needs_nms(name), SCORE_MIN)
        z = 1280. / p.shape[1]; out[k][os.path.basename(f)] = [[float(q) * z for q in bb] + [float(cc)] for bb, cc in zip(b, c)]
json.dump(out, open(os.path.join(bj.HERE, "results", "half_size_%s.json" % name), "w")); print("done", len(out["half"]))
