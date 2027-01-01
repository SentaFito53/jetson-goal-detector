#!/usr/bin/env python3
"""Make a synthetic test video (a white ball rolling into a goal, again and again).

Use it to try the whole system without a camera or model:
    python3 tools/make_demo_video.py                      # writes data/demo.avi
    ./run.sh --source data/demo.avi --backend mock
Calibrate the zone on the light-blue floor area behind the goal line.
"""
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "demo.avi")
os.makedirs(os.path.dirname(out), exist_ok=True)
W, H, FPS, SECONDS = 640, 480, 30, 24

vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
for i in range(FPS * SECONDS):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (55, 125, 45)
    for y in range(0, H, 80):
        img[y:y + 40] = (60, 135, 50)
    img[:110] = (40, 35, 30)
    # goal: posts at x=180/460 on the goal line y=330, back of goal at y=290
    cv2.line(img, (0, 330), (W, 330), (230, 230, 230), 3)
    cv2.fillPoly(img, [np.array([[180, 330], [460, 330], [435, 290], [205, 290]], np.int32)], (90, 140, 60))
    for x in range(205, 436, 23):
        cv2.line(img, (x, 170), (x, 290), (150, 150, 150), 1)
    cv2.line(img, (205, 290), (435, 290), (150, 150, 150), 1)
    cv2.line(img, (180, 332), (180, 150), (240, 240, 240), 7)
    cv2.line(img, (460, 332), (460, 150), (240, 240, 240), 7)
    cv2.line(img, (176, 152), (464, 152), (240, 240, 240), 7)

    # ball: wanders in front of the goal, then a shot every 6 s
    t = i % (FPS * 6)
    if t < FPS * 4:
        x = 320 + 150 * math.sin(i / 25.0)
        y = 410 + 10 * math.sin(i / 9.0)
    elif t < FPS * 5:
        k = (t - FPS * 4) / float(FPS)
        x0 = 320 + 150 * math.sin((i - (t - FPS * 4)) / 25.0)
        x = x0 + (310 - x0) * k
        y = 410 + (305 - 410) * k
    else:
        x, y = 310, 305
    cv2.circle(img, (int(x), int(y)), 13, (250, 250, 250), -1)
    cv2.circle(img, (int(x), int(y)), 4, (30, 30, 30), -1)
    noise = np.random.randint(0, 8, img.shape, dtype=np.uint8)
    vw.write(cv2.add(img, noise))
vw.release()
print("wrote", out)
