"""Threaded camera reader that always keeps only the newest frame."""

import logging
import os
import threading
import time

import cv2
import numpy as np

log = logging.getLogger("camera")


def open_index(idx):
    """Open /dev/video<idx> through V4L2.

    The index and the API are added together because the two-argument form of VideoCapture
    does not exist in OpenCV 3.2, the version in Ubuntu 18.04 / JetPack 4.6.
    """
    cap = cv2.VideoCapture(idx + cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    return cap


class V4L2Capture(object):
    """Reads a USB camera directly, with the few methods of cv2.VideoCapture that are used here.

    OpenCV 3.2 converts every picture through JPEG and lets the camera drop below 30 fps in dim light.
    """

    def __init__(self, idx, width, height, fps, fourcc, fixed_rate):
        from . import v4l2cam  # Linux only
        self.cam = v4l2cam.Cam("/dev/video%d" % idx)
        self.stamp = 0.0
        self.priority = None
        try:
            if fixed_rate:
                try:
                    self.priority = self.cam.get(v4l2cam.PRIORITY)
                    self.cam.set(v4l2cam.PRIORITY, 0)
                except OSError as e:
                    self.priority = None
                    log.warning("the camera has no fixed frame rate setting: %s", e)
            self.width, self.height, self.fourcc = self.cam.start(width, height, fourcc, fps)
            if self.fourcc not in ("YUYV", "MJPG"):
                raise IOError("camera format %s is not supported" % self.fourcc)
        except Exception:
            self.release()
            raise

    def read(self):
        try:
            stamp, _, data = self.cam.read()
        except (OSError, RuntimeError) as e:
            log.warning("camera: %s", e)
            return False, None
        # the driver uses the monotonic clock; the rest of the app uses time.time()
        self.stamp = time.time() - max(0.0, time.monotonic() - stamp)
        raw = np.frombuffer(data, np.uint8)
        if self.fourcc == "MJPG":
            frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        elif raw.size == self.width * self.height * 2:
            frame = cv2.cvtColor(raw.reshape(self.height, self.width, 2), cv2.COLOR_YUV2BGR_YUYV)
        else:
            frame = None  # incomplete picture
        return True, frame

    def release(self):
        if self.cam is None:
            return
        if self.priority is not None:
            from . import v4l2cam
            try:
                self.cam.set(v4l2cam.PRIORITY, self.priority)
            except OSError:
                pass
        self.cam.close()
        self.cam = None


class Camera(object):
    def __init__(self, cfg):
        c = cfg["camera"]
        self.source = c["source"]
        self.width = int(c["width"])
        self.height = int(c["height"])
        self.fps = int(c["fps"])
        self.fourcc = c.get("fourcc") or ""
        self.flip = bool(c.get("flip"))
        self.reader = c.get("reader", "v4l2")
        self.fixed_rate = bool(c.get("fixed_rate", True))
        self.is_file = isinstance(self.source, str) and os.path.isfile(self.source)

        self._cap = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame = None
        self._frame_id = 0
        self._stamp = 0.0
        self._stop = threading.Event()
        self._thread = None
        self.connected = False
        self.error = ""
        self.actual_size = (0, 0)
        self.measured_fps = 0.0

    # ---- lifecycle
    def start(self):
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._release()

    # ---- consumer API
    def read(self, last_id=0, timeout=1.0):
        """Return (frame, frame_id, timestamp) newer than last_id, or (None, last_id, 0) on timeout."""
        deadline = time.time() + timeout
        with self._cond:
            while self._frame_id == last_id and not self._stop.is_set():
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None, last_id, 0.0
                self._cond.wait(remaining)
            return self._frame, self._frame_id, self._stamp

    # ---- internals
    def _open(self):
        src = self.source
        if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
            if self.reader == "v4l2":
                try:
                    cap = V4L2Capture(int(src), self.width, self.height, self.fps, self.fourcc or "YUYV", self.fixed_rate)
                except OSError as e:
                    raise IOError("cannot open camera %s: %s (is another program using it?)" % (src, e))
                self.actual_size = (cap.width, cap.height)
                log.info("camera %r opened at %dx%d %s", src, cap.width, cap.height, cap.fourcc)
                return cap
            cap = open_index(int(src))
        else:
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise IOError("cannot open camera source %r" % (src,))
        if not self.is_file:
            if self.fourcc and len(self.fourcc) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_size = (w, h)
        log.info("camera %r opened at %dx%d", src, w, h)
        return cap

    def _release(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.connected = False

    def _run(self):
        file_delay = 0.0
        count, t0 = 0, time.time()
        while not self._stop.is_set():
            if self._cap is None:
                try:
                    self._cap = self._open()
                    self.connected = True
                    self.error = ""
                    if self.is_file:
                        fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
                        file_delay = 1.0 / max(1.0, min(fps, 60.0))
                except Exception as e:
                    self.error = str(e)
                    self.connected = False
                    log.warning("%s — retrying in 2 s", e)
                    self._stop.wait(2.0)
                    continue

            t_start = time.time()
            ok, frame = self._cap.read()
            if ok and frame is None:
                continue  # one broken picture
            if not ok:
                if self.is_file:  # loop test videos
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.error = "camera stopped delivering frames"
                log.warning("%s — reconnecting", self.error)
                self._release()
                self._stop.wait(1.0)
                continue

            if self.flip:
                frame = cv2.rotate(frame, cv2.ROTATE_180)

            with self._cond:
                self._frame = frame
                self._frame_id += 1
                self._stamp = getattr(self._cap, "stamp", None) or time.time()
                self._cond.notify_all()

            count += 1
            now = time.time()
            if now - t0 >= 1.0:
                self.measured_fps = count / (now - t0)
                count, t0 = 0, now
            if self.is_file:
                spare = file_delay - (time.time() - t_start)
                if spare > 0:
                    self._stop.wait(spare)
        self._release()
