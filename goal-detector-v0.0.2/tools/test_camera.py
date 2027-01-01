#!/usr/bin/env python3
"""Check the USB camera: prints the real resolution/FPS and saves one snapshot.

    python3 tools/test_camera.py            # /dev/video0
    python3 tools/test_camera.py 1          # /dev/video1
"""
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from goal_detector.camera import open_index  # noqa: E402

src = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cap = open_index(src)
if not cap.isOpened():
    sys.exit("cannot open camera %s" % src)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

ok, frame = cap.read()
if not ok:
    sys.exit("camera opened but returned no frame")
n, t0 = 0, time.time()
while time.time() - t0 < 3.0:
    ok, frame = cap.read()
    n += ok
print("resolution: %dx%d   measured: %.1f fps" % (frame.shape[1], frame.shape[0], n / (time.time() - t0)))
cv2.imwrite("camera_test.jpg", frame)
print("saved camera_test.jpg")
cap.release()
