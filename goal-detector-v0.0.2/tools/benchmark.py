#!/usr/bin/env python3
"""Measure detector speed on this device.

    python3 tools/benchmark.py                 # uses config/config.json (TensorRT if the engine exists)
    python3 tools/benchmark.py --backend opencv --runs 50
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from goal_detector.backends import Detector  # noqa: E402
from goal_detector.config import ConfigStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None, choices=["auto", "tensorrt", "opencv", "mock"])
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()

    store = ConfigStore(os.path.join(ROOT, "config", "config.json"), ROOT)
    if args.backend:
        store.apply_runtime_overrides({"model": {"backend": args.backend}})
    det = Detector(store)
    info = det.info()
    print("backend:", info["backend"], "| model:", info["model_file"], "| input:", info["input_size"])
    for w in info["warnings"]:
        print("warning:", w)

    frame = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    for _ in range(10):
        det.detect(frame)
    times = []
    for _ in range(args.runs):
        t0 = time.time()
        det.detect(frame)
        times.append((time.time() - t0) * 1000)
    t = np.array(times)
    print("pre+infer+post: mean %.1f ms | p50 %.1f | p95 %.1f | => %.1f FPS"
          % (t.mean(), np.percentile(t, 50), np.percentile(t, 95), 1000.0 / t.mean()))
    det.close()


if __name__ == "__main__":
    main()
