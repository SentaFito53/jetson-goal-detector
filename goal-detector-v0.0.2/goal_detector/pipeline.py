"""Main processing loop: camera -> detector -> goal logic -> events / GameController / stream."""

import collections
import logging
import threading
import time

import cv2
import numpy as np

from . import __version__
from .backends import Detector
from .ball_look import look
from .camera import Camera
from .events import EventStore
from .gc_sender import check_connection, encode_frames, send_goal
from .goal_logic import GoalLogic
from .system_stats import SystemStats

log = logging.getLogger("pipeline")

BLUE = (235, 99, 37)      # #2563EB (BGR) — GameController blue-600
YELLOW = (21, 204, 250)   # #FACC15 — yellow-400
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
ORANGE = (22, 115, 249)   # #F97316 — things that are not the ball


class Pipeline(object):
    def __init__(self, store):
        self.store = store
        cfg = store.get()
        src = cfg["camera"]["source"]
        if isinstance(src, str) and not src.isdigit() and "://" not in src:
            cfg["camera"]["source"] = store.abspath(src)  # relative video path -> project folder
        self.camera = Camera(cfg)
        self.detector = None
        self.detector_error = ""
        self.logic = GoalLogic()
        self.events = EventStore(store.abspath(cfg["events"]["dir"]), cfg["events"]["keep"],
                                 device=cfg["device"]["name"])
        self.sys = SystemStats()
        self.ring = collections.deque(maxlen=max(1, min(10, int(cfg["gc"]["frames"]))))

        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

        # stream (only encoded while someone is watching -> saves power)
        self.stream_clients = 0
        self._jpeg = None
        self._jpeg_seq = 0
        self._jpeg_cond = threading.Condition()
        self._last_stream_t = 0.0

        # stats
        self.det_fps = 0.0
        self.last_ball = None
        self.others = 0           # boxes of the model that are not the ball
        self.last_delay = 0.0     # seconds from the picture to the decision
        self.frame_shape = (0, 0)
        self.goals = 0
        self.last_gc = None
        self.last_goal_text = ""
        self.started = time.time()

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self.camera.start()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()
        threading.Thread(target=self._answers, name="answers", daemon=True).start()

    def _answers(self):
        """Was the goal counted by the GameController?"""
        while not self._stop.wait(0.2):
            try:
                self.events.check_answers()
            except Exception:
                log.exception("reading the GameController's answer failed")

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.camera.stop()
        if self.detector:
            self.detector.close()

    def set_armed(self, on):
        if on and self.detector is None:
            raise ValueError("cannot start monitoring: " + (self.detector_error or "the model is still loading"))
        with self._lock:
            self.logic.arm(on)
        log.info("monitoring %s", "ON" if on else "OFF")

    # ------------------------------------------------------------------ main loop
    def _run(self):
        try:
            self.detector = Detector(self.store)
        except Exception as e:
            log.exception("detector init failed")
            self.detector_error = str(e)
        # keep running without a detector so the page still shows the camera, but never count goals
        if self.detector and not self.detector.is_mock and self.store.get()["goal"].get("auto_arm", True):
            self.set_armed(True)

        last_id, n, t0 = 0, 0, time.time()
        while not self._stop.is_set():
            frame, last_id, stamp = self.camera.read(last_id, timeout=1.0)
            if frame is None:
                continue
            cfg = self.store.get()
            try:
                dets = self.detector.detect(frame) if self.detector else []
                dets = [d + (look(frame, d),) for d in dets]
                if self.detector:
                    self.detector_error = ""
            except Exception as e:
                log.exception("detection failed")
                self.detector_error = str(e)
                self._stop.wait(1.0)
                continue
            points = self.store.calibration.get("points") or []

            with self._lock:
                scored = self.logic.update(dets, frame.shape, points, cfg["goal"], stamp)
                state, inside, ball = self.logic.state, self.logic.inside, self.logic.ball
            self.last_ball, self.others = ball, len(dets) - (1 if ball else 0)
            self.last_delay = time.time() - stamp
            self.frame_shape = frame.shape[:2]
            self.ring.append((frame, dets, inside, ball, stamp))

            if scored:
                self._on_goal(cfg, scored, points)

            n += 1
            now = time.time()
            if now - t0 >= 1.0:
                self.det_fps = n / (now - t0)
                n, t0 = 0, now

            if self.stream_clients > 0:
                interval = 1.0 / max(1.0, float(cfg["web"]["stream_fps"]))
                if now - self._last_stream_t >= interval:
                    self._last_stream_t = now
                    self._publish(frame, dets, inside, points, state, cfg, ball)

    # ------------------------------------------------------------------ goal handling
    def _on_goal(self, cfg, ball, points):
        self.goals += 1
        frames = list(self.ring)
        event_id = self.events.next_id()
        self.last_goal_text = time.strftime("%H:%M:%S")
        log.info("GOAL #%d detected (conf %.2f)", event_id, ball[4] if ball else 0)
        threading.Thread(target=self._finish_goal, args=(cfg, event_id, frames, points, ball),
                         name="goal-%d" % event_id, daemon=True).start()

    def _finish_goal(self, cfg, event_id, frames, points, ball):
        gc = cfg["gc"]
        photo, stamp = self.evidence(frames, points, event_id, cfg["device"]["name"])
        jpegs = encode_frames([photo], cfg["events"]["photo_quality"])
        meta = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp)),
            "confidence": round(ball[4], 3) if ball else None,
            "look": round(ball[5], 2) if ball else None,
            "method": cfg["goal"]["method"],
            "team_id": gc["team_id"],
            "gc": {"status": "sending" if gc["enabled"] else "disabled", "message": ""},
        }
        self.events.add(event_id, jpegs, meta)
        if gc["enabled"]:
            jpegs = encode_frames([self.annotate(f, b, ins, points, None, best) for f, b, ins, best, _ in frames],
                                  gc["jpeg_quality"])
            res = send_goal(gc["host"], gc["port"], gc["team_id"], event_id, jpegs, float(gc["timeout_s"]),
                            bind=gc.get("bind", ""))
            status = {"status": "sent" if res["ok"] else "failed", "message": res["message"], "ms": res["ms"]}
            self.events.update(event_id, gc=status)
            self.last_gc = dict(status, id=event_id, time=time.strftime("%H:%M:%S"))

    def check_gc(self):
        gc = self.store.get()["gc"]
        return check_connection(gc["host"], gc["port"], float(gc["timeout_s"]), bind=gc.get("bind", ""))

    # ------------------------------------------------------------------ drawing & stream
    def evidence(self, frames, points, event_id, device):
        """The picture that shows the goal best: the first one with the whole ball in view behind the line.

        A fast ball has already left the picture partly when the goal is decided.
        """
        def size(f):
            b = f[3]
            return (b[2] - b[0]) * (b[3] - b[1]) if b and f[2] else 0
        largest = max(size(f) for f in frames)
        frame, _, _, ball, stamp = next(f for f in frames if size(f) >= 0.9 * largest) if largest else frames[-1]
        img = frame.copy()
        h, w = img.shape[:2]
        # thin lines and no colouring, so that the edge of the ball and the goal line stay visible
        if points:
            cv2.polylines(img, [np.array([[int(p[0] * w), int(p[1] * h)] for p in points], np.int32)], True, YELLOW, 1)
        if ball:
            x1, y1, x2, y2 = [int(v) for v in ball[:4]]
            cv2.rectangle(img, (x1, y1), (x2, y2), YELLOW, 1)
        text = "%s.%03d" % (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp)), int(stamp % 1 * 1000))
        text += "   %s goal %d" % (device, event_id)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (0, 0), (tw + 12, th + 12), BLACK, -1)
        cv2.putText(img, text, (6, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return img, stamp

    def annotate(self, frame, balls, inside, points, state, best=None):
        img = frame.copy()
        h, w = img.shape[:2]
        if points and len(points) >= 3:
            poly = np.array([[int(p[0] * w), int(p[1] * h)] for p in points], np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [poly], YELLOW if inside else BLUE)
            img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
            cv2.polylines(img, [poly], True, YELLOW if inside else BLUE, 2, cv2.LINE_AA)
        for ball in balls:
            x1, y1, x2, y2 = [int(v) for v in ball[:4]]
            is_ball = ball is best
            color = ORANGE if not is_ball else YELLOW if inside else BLUE
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = "%s %.2f" % ("ball" if is_ball else "other", ball[4])
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty), color, -1)
            cv2.putText(img, label, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        WHITE if color == BLUE else BLACK, 1, cv2.LINE_AA)
        if state is not None:
            cv2.putText(img, time.strftime("%H:%M:%S"), (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        WHITE, 1, cv2.LINE_AA)
        return img

    def _publish(self, frame, balls, inside, points, state, cfg, best):
        img = self.annotate(frame, balls, inside, points, state, best)
        sw = int(cfg["web"]["stream_width"])
        if 0 < sw < img.shape[1]:
            img = cv2.resize(img, (sw, int(img.shape[0] * sw / float(img.shape[1]))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["web"]["stream_quality"])])
        if ok:
            with self._jpeg_cond:
                self._jpeg = buf.tobytes()
                self._jpeg_seq += 1
                self._jpeg_cond.notify_all()

    def wait_jpeg(self, last_seq, timeout=2.0):
        with self._jpeg_cond:
            if self._jpeg_seq == last_seq:
                self._jpeg_cond.wait(timeout)
            return self._jpeg, self._jpeg_seq

    # ------------------------------------------------------------------ status for the GUI
    def status(self):
        cfg = self.store.get()
        d = self.detector
        info = d.info() if d else {"backend": "none" if self.detector_error else "loading…", "model_file": "—", "input_size": 0,
                                   "output_format": "—", "warnings": []}
        warnings = list(info["warnings"])
        if self.detector_error:
            warnings.append("Detector error: " + self.detector_error)
        if not self.camera.connected:
            warnings.append("Camera not connected: " + (self.camera.error or "opening…"))
        if not (self.store.calibration.get("points")):
            warnings.append("Goal zone not calibrated yet — open the Calibrate tab.")
        if self.store.restart_pending:
            warnings.append("Some settings change only after a restart.")
        ball = self.last_ball
        h, w = self.frame_shape if self.frame_shape[0] else (1, 1)
        return {
            "version": __version__,
            "device_name": cfg["device"]["name"],
            "armed": self.logic.armed,
            "state": self.logic.state,
            "inside": self.logic.inside,
            "goals": self.goals,
            "recorded": self.events.recorded,       # counted by the GameController, since the start
            "unrecorded": self.events.unrecorded,
            "waiting": self.events.waiting(),       # no answer yet
            "last_result": self.events.last_result,
            "last_goal": self.last_goal_text,
            "others": self.others,
            "ball": None if ball is None else {
                "conf": round(ball[4], 3),
                "box": [round(ball[0] / w, 4), round(ball[1] / h, 4), round(ball[2] / w, 4), round(ball[3] / h, 4)],
            },
            "camera": {"connected": self.camera.connected, "fps": round(self.camera.measured_fps, 1),
                       "size": list(self.camera.actual_size), "source": str(cfg["camera"]["source"])},
            "detector": dict(info, fps=round(self.det_fps, 1),
                             infer_ms=round(d.avg_ms, 1) if d else 0,
                             delay_ms=round(self.last_delay * 1000)),
            "gc": {"enabled": cfg["gc"]["enabled"], "host": cfg["gc"]["host"], "port": cfg["gc"]["port"],
                   "team_id": cfg["gc"]["team_id"], "last": self.last_gc},
            "calibrated": bool(self.store.calibration.get("points")),
            "calibration": self.store.calibration,
            "system": self.sys.read(),
            "stream_clients": self.stream_clients,
            "warnings": warnings,
            "restart_pending": self.store.restart_pending,
        }
