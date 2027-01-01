#!/usr/bin/env python3
"""Checks that need no camera, model or network:  python3 tests/test_core.py"""
import os
import socket
import sys
import tempfile
import threading
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from goal_detector import gc_sender, yolo  # noqa: E402
from goal_detector import camera as camera_module  # noqa: E402
from goal_detector.backends import BackendError, Detector  # noqa: E402
from goal_detector.config import DEFAULTS, ConfigStore  # noqa: E402
from goal_detector.goal_logic import GoalLogic  # noqa: E402

ZONE = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
IN = (300, 200, 340, 240, 0.9)
IN2 = (400, 280, 440, 320, 0.9)
OUT = (20, 20, 60, 60, 0.9)
FPS = 12.0


def goals(*phases, fps=FPS):
    """phases: (seconds, ball, ...) with None for no ball. Returns the times at which goals were counted."""
    frames = []
    for phase in phases:
        frames += [[b for b in phase[1:] if b]] * int(round(phase[0] * fps))
    return play(frames, fps)


def play(frames, fps=30.0):
    """frames: a list of balls for each picture."""
    g, t, fired = GoalLogic(), 1000.0, []
    g.arm(True)
    cfg = dict(DEFAULTS["goal"], release_frames=int(round(fps)))
    for balls in frames:
        if g.update(balls, (480, 640), ZONE, cfg, t):
            fired.append(round(t - 1000.0, 1))
        t += 1 / fps
    return fired


def ball_at(x, y, conf=0.9, size=40):
    return (x - size / 2.0, y - size / 2.0, x + size / 2.0, y + size / 2.0, conf)


class GoalTests(unittest.TestCase):
    def test_one_goal(self):
        self.assertEqual(len(goals((2, OUT), (5, IN))), 1)

    def test_goal_without_seeing_it_outside(self):
        self.assertEqual(len(goals((2, None), (5, IN))), 1)

    def test_hidden_ball_not_counted_again(self):
        self.assertEqual(len(goals((2, OUT), (3, IN), (1.2, None), (5, IN), (6, None), (5, IN))), 1)

    def test_long_hidden_ball_at_same_spot(self):
        self.assertEqual(len(goals((2, OUT), (3, IN), (30, None), (5, IN), (30, None), (5, IN))), 1)

    def test_ball_in_zone_at_start(self):
        self.assertEqual(goals((1, IN), (1.5, None), (5, IN), (20, None), (5, IN)), [])

    def test_second_goal_after_ball_seen_outside(self):
        self.assertEqual(len(goals((2, OUT), (3, IN), (2, OUT), (3, IN))), 2)

    def test_second_goal_after_ball_carried_away(self):
        self.assertEqual(len(goals((2, OUT), (3, IN), (12, None), (3, IN2))), 2)
        self.assertEqual(len(goals((2, OUT), (3, IN), (12, None), (0.5, OUT), (3, IN))), 2)

    def test_single_false_frame(self):
        self.assertEqual(goals((2, OUT), (1 / FPS, IN), (2, OUT)), [])


    # ---- more than one ball
    def test_two_still_balls_never_count(self):
        rnd = np.random.RandomState(1)
        frames = []
        for _ in range(30 * 120):  # both are missed now and then, and the best one changes all the time
            a, b = IN[:4] + (rnd.uniform(.9, .95),), OUT[:4] + (rnd.uniform(.9, .95),)
            frames.append([x for x in (a, b) if rnd.rand() > .1])
        self.assertEqual(play(frames), [])

    def test_second_ball_appears_outside_and_hides_the_first(self):
        self.assertEqual(goals((3, IN), (2, IN, OUT), (3, OUT), (5, IN, OUT), (20, OUT), (3, IN, OUT), fps=30.), [])

    def test_shot_counts_next_to_a_still_ball_in_the_goal(self):
        still = ball_at(440, 330)
        shot = [[still, ball_at(320, 40 + 10 * i)] for i in range(20)]
        self.assertEqual(len(play([[still]] * 60 + [[still, ball_at(320, 40)]] * 30 + shot + [[still, ball_at(320, 230)]] * 90)), 1)

    def test_double_box_on_a_counted_ball(self):
        part = (305, 205, 335, 240, 0.5)
        self.assertEqual(len(goals((2, OUT), (3, IN), (3, IN, part), fps=30.)), 1)

    # ---- fast and slow shots
    def test_shots_of_many_speeds(self):
        for step in (2, 5, 10, 20, 40, 60, 80):  # pixels per picture, the ball is 40 px
            for start in range(0, step, max(1, step // 4)):
                frames = [[]] * 40 + [[ball_at(320, y)] for y in range(-20 + start, 500, step) if 0 <= y < 480]
                entered = [f for f in frames if f and 140 <= f[0][1] <= f[0][3] <= 360 and f[0][1] >= 120]
                if len([1 for f in frames if f and f[0][1] >= 120 and f[0][3] <= 360]) >= 3:
                    self.assertEqual(len(play(frames + [[]] * 5)), 1, "step %d start %d %d" % (step, start, len(entered)))

    def test_ball_that_stops_on_the_line(self):
        rnd = np.random.RandomState(2)  # its edge is still 3 px on the line, the box moves by 1 px
        roll = [[ball_at(320, y)] for y in range(20, 137, 4)]
        rest = [[ball_at(320 + rnd.uniform(-1, 1), 137 + rnd.uniform(-1, 1))] for _ in range(300)]
        self.assertEqual(play([[]] * 40 + roll + rest), [])

    def test_ball_rolls_in_and_out_twice(self):
        path = list(range(40, 240, 8)) + list(range(240, 40, -8))
        self.assertEqual(len(play(([[ball_at(320, y)] for y in path] + [[ball_at(320, 40)]] * 100) * 2)), 2)


class CameraTests(unittest.TestCase):
    def test_yuyv_picture(self):
        class FakeCam(object):
            def read(self):
                return 5.0, 1, bytes(bytearray([150, 128] * (640 * 360)))
        cap = camera_module.V4L2Capture.__new__(camera_module.V4L2Capture)
        cap.cam, cap.width, cap.height, cap.fourcc = FakeCam(), 640, 360, "YUYV"
        ok, frame = cap.read()
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (360, 640, 3))
        self.assertTrue(np.all(np.ptp(frame, axis=2) <= 1))  # gray


class YoloTests(unittest.TestCase):
    def test_nms(self):
        b = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], np.float32)
        self.assertEqual(yolo.nms(b, np.array([0.5, 0.9, 0.7]), 0.45), [1, 2])

    def test_boxes_output(self):
        out = np.empty((1, 3, 288, 512), np.float32)
        img = np.zeros((360, 640, 3), np.uint8)
        img[:, :, 2] = 255  # red
        r = yolo.resize_into(img, 512, 288, out)
        self.assertAlmostEqual(r, 0.8)
        self.assertAlmostEqual(float(out[0, 0].min()), 1.0, 5)
        self.assertEqual(float(out[0, 1:].max()), 0.0)
        boxes = np.zeros((1, 9072, 4), np.float32)
        scores = np.zeros((1, 9072), np.float32)
        boxes[0, 5], scores[0, 5] = [80, 80, 160, 160], 0.9
        boxes[0, 6], scores[0, 6] = [82, 80, 160, 160], 0.8
        dets = yolo.postprocess_boxes(boxes, scores, r, img.shape, 0.3, 0.45)
        self.assertEqual(len(dets), 1)
        np.testing.assert_allclose(dets[0], (100, 100, 200, 200, 0.9), rtol=1e-4)

    def test_v8_postprocess(self):
        raw = np.zeros((1, 15, 8400), np.float32)
        raw[0, :5, 7] = [320, 320, 40, 40, 0.8]
        raw[0, :5, 8] = [322, 320, 40, 40, 0.6]
        dets = yolo.postprocess(raw, yolo.detect_format(raw.shape), 1.0, (0, 80), (480, 640), 0, 0.3, 0.45)
        self.assertEqual(len(dets), 1)
        np.testing.assert_allclose(dets[0], (300, 220, 340, 260, 0.8), rtol=1e-4)


class SetupTests(unittest.TestCase):
    def store(self, **model):
        s = ConfigStore(os.path.join(tempfile.mkdtemp(), "config.json"), ROOT)
        s.apply_runtime_overrides({"model": dict({"engine": "none", "onnx": "none"}, **model)})
        return s

    def test_no_silent_mock(self):
        self.assertRaises(BackendError, Detector, self.store())
        self.assertTrue(Detector(self.store(backend="mock")).is_mock)

    def test_send_goal(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        got = []

        def serve():
            c, peer = srv.accept()
            data = b""
            while True:
                d = c.recv(4096)
                if not d:
                    break
                data += d
            got.append((peer[0], data))
            c.close()
        t = threading.Thread(target=serve)
        t.start()
        r = gc_sender.send_goal("127.0.0.1", srv.getsockname()[1], 2, 7, [b"abc"], bind="127.0.0.1")
        t.join(5)
        srv.close()
        self.assertTrue(r["ok"], r)
        self.assertEqual(got[0][0], "127.0.0.1")
        self.assertEqual(got[0][1][0], 2)
        self.assertEqual(got[0][1][-3:], b"abc")

    def test_missing_network_is_reported(self):
        r = gc_sender.check_connection("127.0.0.1", 9, bind="nosuch0")
        self.assertFalse(r["ok"])
        self.assertIn("nosuch0", r["message"])


if __name__ == "__main__":
    unittest.main()
