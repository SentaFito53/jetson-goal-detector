#!/usr/bin/env python3
"""Jetson: camera rate for each pixel format and exposure setting, and the cost of each JPEG decoder. Settings are put back at the end."""
import os, time
import cv2
import numpy as np
from v4l2cam import *
now = time.monotonic


def rate(four, w, h, fps, prio, manual=None, sec=4):
    c = Cam(); c.set(EXPOSURE_AUTO, 1 if manual else 3)
    if manual: c.set(EXPOSURE, manual[0]); c.set(GAIN, manual[1])
    c.set(PRIORITY, prio); got = c.start(w, h, four, fps); t = now(); st = []; lag = []; d = None
    while now() - t < sec + 2.5:
        ts, n, d = c.read()
        if now() - t > 2.5: st.append((ts, n)); lag.append(now() - ts)
    fps_ = (st[-1][1] - st[0][1]) / (st[-1][0] - st[0][0]); e, g = c.get(EXPOSURE), c.get(GAIN); c.close()
    img = cv2.imdecode(np.frombuffer(d, np.uint8), 1) if four == "MJPG" else None
    print("%s %dx%d asked %d fps, auto_priority %d, %s: %.1f fps, age on arrival %.1f ms, exposure %d (x0.1 ms), gain %d, %d KB%s" %
          (got[2], got[0], got[1], fps, prio, "manual" if manual else "auto", fps_, 1000 * np.mean(lag), e, g, len(d) / 1024, "" if img is None else ", brightness %.0f" % img.mean()), flush=True)
    return d, img, e, g


c = Cam(); start = {k: c.get(v) for k, v in CONTROLS.items()}
print(c.name(), start, {k: c.limits(v) for k, v in CONTROLS.items()}); print([m for m in c.modes() if m[1] in (640, 800, 864, 1280, 1920)]); c.close()
try:
    d, img, e, g = rate("MJPG", 1280, 720, 30, start["exposure_auto_priority"]); cv2.imwrite("results/exposure_now.jpg", img)
    _, i2, e2, g2 = rate("MJPG", 1280, 720, 30, 0); cv2.imwrite("results/exposure_fixed_rate.jpg", i2)
    for m in ((150, 128), (50, 255)):
        i3 = rate("MJPG", 1280, 720, 30, 0, m)[1]; cv2.imwrite("results/exposure_manual_%d.jpg" % m[0], i3)
    rate("MJPG", 1280, 720, 60, 0)
    y = rate("YUYV", 1280, 720, 30, 0)[0]; y2 = rate("YUYV", 640, 360, 30, 0)[0]
finally:
    c = Cam()
    for k in ("exposure_auto", "exposure_auto_priority"): c.set(CONTROLS[k], start[k])
    if start["exposure_auto"] == 1: c.set(EXPOSURE, start["exposure_absolute"]); c.set(GAIN, start["gain"])
    print("settings now", {k: c.get(v) for k, v in CONTROLS.items()}); c.close()


def cost(label, f, n=60):
    f(); t = now()
    for _ in range(n): r = f()
    print("%-46s %.1f ms  %s" % (label, 1000 * (now() - t) / n, r.shape), flush=True); return r


a = np.frombuffer(d, np.uint8)
def reduced(flag):
    with open("/dev/shm/bench_frame.jpg", "wb") as f: f.write(d)
    return cv2.imread("/dev/shm/bench_frame.jpg", flag)
full = cost("JPEG 1280x720 full decode", lambda: cv2.imdecode(a, cv2.IMREAD_COLOR))
half = cost("JPEG decode at half size", lambda: reduced(cv2.IMREAD_REDUCED_COLOR_2)); os.remove("/dev/shm/bench_frame.jpg")
if len(y) == 1280 * 720 * 2: cost("YUYV 1280x720 to colour", lambda: cv2.cvtColor(np.frombuffer(y, np.uint8).reshape(720, 1280, 2), cv2.COLOR_YUV2BGR_YUYV))
cost("resize 1280x720 to 512x288", lambda: cv2.resize(full, (512, 288))); s = cost("resize 640x360 to 512x288", lambda: cv2.resize(half, (512, 288)))
def f0(): x = cv2.cvtColor(s, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32); x *= 1 / 255.; return np.ascontiguousarray(x[None])
lut = (np.arange(256) / 255.).astype(np.float32); out = np.empty((1, 3, 288, 512), np.float32)
def f1():
    for k, ch in enumerate(cv2.split(s)[::-1]): cv2.multiply(ch, 1 / 255., out[0, k], dtype=cv2.CV_32F)
    return out
x0 = cost("colour order and 0..1, as now", f0); x1 = cost("colour order and 0..1, with OpenCV", f1); print("largest difference", np.abs(x0 - x1).max())
