#!/usr/bin/env python3
"""Tests goal_link.py against a small stand-in for the GameController: python3 test_goal_link.py"""

import hashlib
import hmac
import json
import os
import socket
import struct
import tempfile
import threading
import time
import unittest

import goal_link

KEY = bytes(range(32))
DEVICE = goal_link.Device("GD-01", KEY)


class StandIn(object):
    """Answers each connection with the next step: an outcome code, "drop" or "forge"."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.messages = []
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(5)
        self.address = self.server.getsockname()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        for step in self.steps:
            sock, _ = self.server.accept()
            with sock:
                if step == "drop":
                    continue
                nonce = os.urandom(16)
                sock.sendall(b"RGGH\x02\0\0\0" + nonce)
                data = goal_link.read_exact(sock, 68)
                message, mac = data[:36], data[36:]
                if hmac.new(KEY, b"RGG detector v2" + nonce + message, hashlib.sha256).digest() != mac:
                    continue
                self.messages.append(message)
                reply = b"RGGR" + struct.pack("<BBH", 2, 1 if step == "forge" else step, 0)
                key = b"x" * 32 if step == "forge" else KEY
                sock.sendall(reply + hmac.new(key, b"RGG controller v2" + nonce + message + reply,
                                              hashlib.sha256).digest())


class GoalLinkTest(unittest.TestCase):
    def test_goal(self):
        gc = StandIn([2])
        ok, text = goal_link.send(gc.address, DEVICE)
        self.assertTrue(ok, text)
        self.assertEqual(gc.messages[0][:8], b"RGGE\x02\x01\x00\x00")
        self.assertEqual(gc.messages[0][28:], b"GD-01\0\0\0")

    def test_retry_keeps_event_id_and_ages(self):
        gc = StandIn(["drop", 1])
        self.assertTrue(goal_link.send(gc.address, DEVICE)[0])
        self.assertGreaterEqual(struct.unpack("<I", gc.messages[0][8:12])[0], 500)

    def test_wrong_key(self):
        gc = StandIn([1])
        ok, text = goal_link.send(gc.address, goal_link.Device("GD-01", b"y" * 32))
        self.assertFalse(ok)
        self.assertIn("same key", text)

    def test_forged_reply(self):
        self.assertFalse(goal_link.send(StandIn(["forge"]).address, DEVICE)[0])

    def test_key_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertRaises(ValueError, goal_link.find_key_file, folder)
            path = goal_link.make_key(folder, "GD-02")
            self.assertEqual(goal_link.find_key_file(folder), path)
            device = goal_link.load_device(path)
            self.assertEqual((device.name, len(device.key)), ("GD-02", 32))
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            self.assertRaises(FileExistsError, goal_link.make_key, folder, "GD-02")
            for name in ("", "GOAL-LEFT", "GD 1", "../x"):
                self.assertRaises(ValueError, goal_link.make_key, folder, name)

    def test_signature_matches_the_gamecontroller(self):
        nonce, message = bytes(range(16)), b"RGGE" + struct.pack("<BBBBI", 2, 1, 0, 0, 250) + b"\7" * 16 + b"GD-01\0\0\0"
        self.assertEqual(hmac.new(KEY, b"RGG detector v2" + nonce + message, hashlib.sha256).hexdigest(), "cf4152983728d81826073e4e2e9fe2f427ea21df156759c4010f0586dca3d936")

    def test_stay_connected(self):
        gc, stop = StandIn([0, 0, 0]), threading.Event()
        thread = threading.Thread(target=goal_link.stay_connected, args=(gc.address, DEVICE, 1, "", stop, 0.05))
        thread.start()
        time.sleep(0.5)
        stop.set()
        thread.join()
        self.assertEqual([m[5] for m in gc.messages], [2, 2, 2])

    def test_watch_reports_only_new_goals_once(self):
        def store(name, **extra):
            os.makedirs(os.path.join(folder, name), exist_ok=True)
            with open(os.path.join(folder, name, "meta.json"), "w") as f:
                json.dump(dict(extra, time="2026-01-01 00:00:00"), f)

        with tempfile.TemporaryDirectory() as folder:
            seen, stop = [], threading.Event()
            store("0001")
            thread = threading.Thread(target=goal_link.watch,
                                      args=(folder, lambda name, _: seen.append(name), stop, 0.01))
            thread.start()
            time.sleep(0.1)
            store("0002")
            time.sleep(0.1)
            store("0002", gc="sent")
            store("0003", result={"recorded": False})  # an old goal that was moved here
            time.sleep(0.1)
            stop.set()
            thread.join()
            self.assertEqual(seen, ["0002"])

    def test_answer_for_the_detector(self):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(folder + "/0001")
            for step, recorded in ((1, True), (3, True), (4, False), (2, False)):
                code, text = goal_link.deliver(StandIn([step]).address, DEVICE)
                goal_link.write_answer(folder, "0001", code, text)
                with open(folder + "/0001/gc.json") as f:
                    answer = json.load(f)
                self.assertEqual((answer["recorded"], answer["text"]), (recorded, goal_link.OUTCOMES[step][1]))
            goal_link.write_answer(folder, "0009", 1, "deleted meanwhile")


if __name__ == "__main__":
    unittest.main()
