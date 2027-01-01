#!/usr/bin/env python3
"""Jetson: speed and delay of complete live pipelines (camera to boxes) with one model.

  python3 live_fps.py --model yolov5n_s0 --seconds 10 --modes now rate30 parallel half yuyv

now       one step after the other, camera may lower its frame rate (as bench_jetson.py --live)
rate30    the same, but the camera must keep 30 pictures per second (exposure_auto_priority 0)
parallel  30 per second, a second thread decodes the 1280x720 JPEG, the model always gets the newest picture
half      like parallel, the JPEG is decoded directly at 640x360
yuyv      like parallel, the camera sends uncompressed 640x360 pictures, so there is no JPEG
Delay = from the start of the exposure (driver time stamp) until the boxes are ready. Camera settings are put back at the end.
"""
import argparse, json, os, resource, signal, subprocess, sys, threading, time
import cv2
import numpy as np
import bench_jetson as bj
import v4l2cam as v
from bench_core import SCORE_USE, needs_nms, postprocess, preprocess
now = time.monotonic


def decode(mode, d):
    if mode == "yuyv":
        return cv2.cvtColor(np.frombuffer(d, np.uint8).reshape(360, 640, 2), cv2.COLOR_YUV2BGR_YUYV)
    if mode == "half":                               # this OpenCV can only decode at half size from a file; /dev/shm is memory
        with open("/dev/shm/live_fps.jpg", "wb") as f: f.write(d)
        return cv2.imread("/dev/shm/live_fps.jpg", cv2.IMREAD_REDUCED_COLOR_2)
    return cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)


def prepare(img, w, h, out):
    """Same numbers as bench_core.preprocess for 16:9 pictures, but faster."""
    s = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    for k, ch in enumerate(cv2.split(s)[::-1]): cv2.multiply(ch, 1 / 255., out[0, k], dtype=cv2.CV_32F)
    return out, float(w) / img.shape[1]


class Reader(threading.Thread):
    """Keeps only the newest decoded picture."""
    def __init__(self, cam, mode):
        threading.Thread.__init__(self); self.daemon = True
        self.cam, self.mode, self.cv, self.item, self.stop, self.err = cam, mode, threading.Condition(), None, False, None; self.start()

    def run(self):
        try:
            while not self.stop:
                ts, n, d = self.cam.read(); t = now(); img = decode(self.mode, d); took = now() - t
                if img is None: continue
                with self.cv: self.item = (ts, n, img, took); self.cv.notify()
        except Exception as e:
            self.err = e

    def get(self):
        with self.cv:
            if not self.cv.wait_for(lambda: self.item is not None, 4): raise RuntimeError("no picture: %s" % self.err)
            i, self.item = self.item, None; return i


def run(mode, name, seconds):
    m = bj.Model(bj.build(os.path.join(bj.HERE, "models", name + ".onnx"), "fp16")); use = needs_nms(name)
    serial = mode in ("now", "rate30"); buf = np.empty((1, 3, m.h, m.w), np.float32)
    cam = v.Cam(); cam.set(v.EXPOSURE_AUTO, 3); cam.set(v.PRIORITY, 1 if mode == "now" else 0)
    got = cam.start(640, 360, "YUYV") if mode == "yuyv" else cam.start()
    rd = None if serial else Reader(cam, mode); T, nums, stamps, delay, boxes, n, warm = [], [], [], [], [], 0, 60
    while True:
        t0 = now()
        if serial: ts, num, d = cam.read(newest=False); t1 = now(); img = decode(mode, d); dec = now() - t1; t2 = now()
        else: ts, num, img, dec = rd.get(); t2 = t1 = now()
        x, s = preprocess(img, m.w, m.h) if serial else prepare(img, m.w, m.h, buf); t3 = now(); b, c = m(x); t4 = now()
        b, c = postprocess(b, c, s, img.shape, use, SCORE_USE); t5 = now(); n += 1
        if n == warm: begin, cpu = now(), resource.getrusage(resource.RUSAGE_SELF)
        if n > warm:
            T.append((t1-t0, dec, t3-t2, t4-t3, t5-t4)); nums.append(num); stamps.append(ts); delay.append(t5 - ts); boxes.append(len(c))
            if now() - begin > seconds: break
    took = now() - begin; u = resource.getrusage(resource.RUSAGE_SELF); T = np.array(T).mean(0) * 1000; D = np.array(delay) * 1000; gap = np.diff(stamps) * 1000
    if rd: rd.stop = True; rd.join(3)
    cam.close(); cv2.imwrite(os.path.join(bj.HERE, "results", "fps_%s.jpg" % mode), img)
    r = dict(mode=mode, format="%s %dx%d" % (got[2], got[0], got[1]), fps=len(delay) / took, camera_fps=(nums[-1]-nums[0]) / (stamps[-1]-stamps[0]), skipped=int(nums[-1]-nums[0]-len(gap)),
             wait_ms=T[0], decode_ms=T[1], prepare_ms=T[2], network_ms=T[3], boxes_ms=T[4], delay_ms=D.mean(), delay_p95_ms=np.percentile(D, 95), longest_gap_ms=gap.max(),
             cpu_percent=25 * (u.ru_utime - cpu.ru_utime + u.ru_stime - cpu.ru_stime) / took, balls="%d to %d" % (min(boxes), max(boxes)), frames=len(delay), gpu_temp_C=bj.temp(),
             last=[[round(float(q) * 1280 / img.shape[1]) for q in bb] + [round(float(cc), 2)] for bb, cc in zip(b, c)])
    return {k: round(float(q), 1) if isinstance(q, (float, np.floating)) else q for k, q in r.items()}


def main():
    a = argparse.ArgumentParser(); a.add_argument("--model", default="yolov5n_s0"); a.add_argument("--seconds", type=float, default=10)
    a.add_argument("--modes", nargs="+", default=["now", "rate30", "parallel", "half", "yuyv"]); a.add_argument("--one"); a = a.parse_args()
    if a.one: print(json.dumps(run(a.one, a.model, a.seconds)), flush=True); return
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, lambda *_: sys.exit("stopped"))
    c = v.Cam(); keep = {k: c.get(i) for k, i in v.CONTROLS.items()}; c.close()
    saved = os.path.join(bj.HERE, "clocks.saved"); bj.restore(saved)
    locked = subprocess.call(["sudo", "-n", "jetson_clocks", "--store", saved]) == 0 and subprocess.call(["sudo", "-n", "jetson_clocks"]) == 0
    print("clocks fixed at maximum" if locked else "WARNING: clocks not fixed", flush=True)
    try:
        for m in a.modes:                            # one process per mode, so nothing carries over
            subprocess.call([sys.executable, os.path.abspath(__file__), "--one", m, "--model", a.model, "--seconds", str(a.seconds)])
    finally:
        c = v.Cam(); c.set(v.EXPOSURE_AUTO, keep["exposure_auto"]); c.set(v.PRIORITY, keep["exposure_auto_priority"]); c.close()
        if locked: bj.restore(saved)


if __name__ == "__main__":
    main()
