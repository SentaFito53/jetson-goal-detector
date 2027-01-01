#!/usr/bin/env python3
"""Checks that need no camera, model or network:  python3 tests/test_core.py"""
import csv
import json
import os
import socket
import sys
import tempfile
import threading
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from goal_detector import ball_look, events, gc_sender, yolo  # noqa: E402
from goal_detector import camera as camera_module  # noqa: E402
from goal_detector.backends import BackendError, Detector  # noqa: E402
from goal_detector.config import DEFAULTS, ConfigStore  # noqa: E402
from goal_detector.goal_logic import GoalLogic  # noqa: E402
from goal_detector.pipeline import Pipeline  # noqa: E402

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

    def test_only_the_best_ball_counts(self):
        # wanted by the user: one ball in the game, so a shot next to a ball that is seen better isn't counted
        self.assertEqual(self.shot_next_to_a_still_ball(0.95), 0)
        self.assertEqual(self.shot_next_to_a_still_ball(0.85), 1)

    def shot_next_to_a_still_ball(self, conf):
        still = ball_at(440, 330, conf)
        shot = [[still, ball_at(320, 40 + 10 * i)] for i in range(20)]
        return len(play([[still]] * 60 + [[still, ball_at(320, 40)]] * 30 + shot + [[still, ball_at(320, 230)]] * 90))

    def test_double_box_on_a_counted_ball(self):
        part = (305, 205, 335, 240, 0.5)
        self.assertEqual(len(goals((2, OUT), (3, IN), (3, IN, part), fps=30.)), 1)

    # ---- feet and hands (the last value is how much the box looks like a ball)
    def test_foot_never_counts(self):
        foot = [[ball_at(320, 40 + 10 * i, 0.94) + (0.03,)] for i in range(20)]
        rest = [[ball_at(320, 230, 0.94) + (0.05,)]] * 200
        self.assertEqual(play([[]] * 40 + foot + rest), [])
        self.assertEqual(play([[]] * 40 + rest), [])

    def test_foot_that_looks_like_a_ball_in_one_picture(self):
        foot = [[ball_at(320, 40 + 10 * i, 0.9) + (0.3 if i % 5 == 0 else 0.1,)] for i in range(20)]
        self.assertEqual(play([[]] * 40 + foot + foot[-1:] * 100), [])

    def test_weak_box_never_counts(self):
        self.assertEqual(play([[]] * 40 + [[ball_at(320, 230, 0.5) + (0.5,)]] * 200), [])

    def test_shot_next_to_a_foot(self):
        foot = ball_at(360, 60, 0.96) + (0.03,)
        ball = [[ball_at(320, y, c) + (l,), foot] for y, c, l in ((60, .9, .9), (110, .78, .5), (160, .9, .9), (210, .5, .04), (260, .4, .0))]
        self.assertEqual(len(play([[foot]] * 40 + ball + [[foot]] * 100)), 1)

    def test_foot_does_not_hide_the_next_goal(self):
        foot = [[ball_at(320, 230, 0.9) + (0.03,)]]
        self.assertEqual(len(play(foot * 60 + [[]] * 30 + [[ball_at(330, 230) + (0.5,)]] * 30)), 1)

    def test_ball_is_marked(self):
        g, cfg = GoalLogic(), DEFAULTS["goal"]
        foot, ball = ball_at(320, 230, 0.99) + (0.03,), ball_at(440, 330, 0.9) + (0.4,)
        for armed in (False, True):
            g.arm(armed)
            g.update([foot, ball], (480, 640), ZONE, cfg, 1.0)
            self.assertIs(g.ball, ball)
            g.update([foot], (480, 640), ZONE, cfg, 1.03)
            self.assertIsNone(g.ball)
            self.assertFalse(g.inside)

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


class EventTests(unittest.TestCase):
    def setUp(self):
        self.dir = os.path.join(tempfile.mkdtemp(), "events")

    def answer(self, name, recorded, text):
        with open(os.path.join(self.dir, ".goals", name, "gc.json"), "w") as f:
            json.dump({"recorded": recorded, "text": text}, f)

    def rows(self):
        with open(os.path.join(os.path.dirname(self.dir), "goals.csv"), newline="") as f:
            return [(r["goal"], r["recorded"], r["reason"]) for r in csv.DictReader(f)]

    def test_recorded_and_unrecorded(self):
        s = events.EventStore(self.dir)
        for _ in range(4):
            s.add(s.next_id(), [b"x"], {"confidence": 0.9})
        self.answer("0001", True, "goal counted")
        self.answer("0002", False, "goal ignored: the game is not in the Playing state")
        s.check_answers()
        self.assertEqual((s.recorded, s.unrecorded, s.waiting()), (1, 1, 2))
        s._waiting[3] -= 60                      # nobody answers
        s.check_answers()
        self.assertEqual((s.recorded, s.unrecorded, s.waiting()), (1, 2, 1))
        self.assertEqual([r[:2] for r in self.rows()], [("1", "yes"), ("2", "no"), ("3", "no")])
        s = events.EventStore(self.dir)          # the detector is started again while goal 4 waits
        self.assertEqual((s.recorded, s.unrecorded), (0, 0))
        self.assertEqual(len(self.rows()), 4)
        s.clear()
        self.assertEqual(events.EventStore(self.dir).next_id(), 5)

    def test_photo_names(self):
        s = events.EventStore(self.dir, keep=2)
        for when in ("22:17:31", "22:17:31", "22:18:02"):
            s.add(s.next_id(), [when.encode()], {"time": "2027-01-01 " + when})
        folder, = [n for n in os.listdir(self.dir) if n != ".goals"]
        self.assertRegex(folder, r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d$")
        self.assertEqual(sorted(os.listdir(os.path.join(self.dir, folder))), ["22-17-31_2.jpg", "22-18-02.jpg"])
        self.assertIsNone(s.frame_path(1, 1))
        self.assertTrue(s.frame_path(3, 1).endswith(folder + "/22-18-02.jpg"))
        s.clear()
        self.assertEqual(os.listdir(self.dir), [".goals"])

    def test_old_goals_are_moved(self):
        def old(n, when, shots, **more):
            os.makedirs(os.path.join(self.dir, n))
            for i in range(shots):
                with open(os.path.join(self.dir, n, "f%d.jpg" % (i + 1)), "w") as f:
                    f.write("%s %d" % (n, i + 1))
            with open(os.path.join(self.dir, n, "meta.json"), "w") as f:
                json.dump(dict(more, id=int(n), frames=shots, time="2027-01-01 " + when), f)
        done = {"recorded": True, "reason": "goal counted"}
        old("0001", "21:27:24", 3, result=done)
        old("0002", "21:30:00", 1, result=done)
        old("0003", "22:16:17", 1)
        with open(os.path.join(os.path.dirname(self.dir), "goals.csv"), "w") as f:
            f.write(",".join(events.COLUMNS) + "\n1,2027-01-01,21:27:24,yes,goal counted,0.9,events/0001/f3.jpg,A\n"
                    "2,2027-01-01,21:30:00,yes,goal counted,0.9,events/0002/f1.jpg,A\n")
        for _ in range(2):  # the second start changes nothing
            s = events.EventStore(self.dir)
            self.assertEqual(sorted(os.listdir(self.dir)), [".goals", "2027-01-01_21-27-24", "2027-01-01_22-16-17"])
            self.assertEqual(sorted(os.listdir(self.dir + "/2027-01-01_21-27-24")),
                             ["21-27-24.jpg", "21-30-00.jpg"])
            with open(s.frame_path(1, 1)) as f:
                self.assertEqual(f.read(), "0001 3")
            with open(s.csv_path, newline="") as f:
                photos = [r["photo"] for r in csv.DictReader(f)]
            self.assertEqual(photos, ["events/2027-01-01_21-27-24/21-27-24.jpg", "events/2027-01-01_21-27-24/21-30-00.jpg",
                                      "events/2027-01-01_22-16-17/22-16-17.jpg"])
        self.assertEqual(s.next_id(), 4)

    def test_photo_shows_the_whole_ball(self):
        p = Pipeline.__new__(Pipeline)
        def f(ball, inside, n):
            return np.full((360, 640, 3), 50 + n, np.uint8), [], inside, ball, 1000.0 + n
        fast = [f(ball_at(300, 90, size=100), False, 0), f(ball_at(300, 250, size=100), True, 1),
                f((250, 300, 350, 359, .9), True, 2), f(None, False, 3)]
        img, stamp = p.evidence(fast, [[0, .5], [1, .5], [1, 1], [0, 1]], 7, "GD-01")
        self.assertEqual(stamp, 1001.0)
        self.assertEqual(tuple(img[100, 600]), (51, 51, 51))
        self.assertGreater(int(img[:20, :200].max()), 200)  # the date, top left
        self.assertEqual(p.evidence([f(None, False, 0)], [], 1, "")[1], 1000.0)


class LookTests(unittest.TestCase):
    def test_ball_and_foot(self):
        img = np.zeros((360, 640, 3), np.uint8)
        img[:] = (70, 130, 90)
        img[100:200, 100:200] = (40, 30, 190)     # red part of the ball
        img[100:150, 100:200] = (230, 225, 235)   # white part
        img[100:200, 300:400] = (125, 140, 215)   # skin
        img[100:200, 500:600] = (130, 105, 110)   # dark clothes
        boxes = [(x, 100, x + 100, 200, .9) for x in (100, 300, 500)]
        for light in (1.0, 0.5):
            a, b, c = [ball_look.look((img * light).astype(np.uint8), box) for box in boxes]
            self.assertGreater(a, 0.4)
            self.assertLess(max(b, c), 0.01)
        self.assertEqual(ball_look.look(img, (639, 359, 639, 359, .9)), 0.0)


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
