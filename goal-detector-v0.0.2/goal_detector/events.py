"""Stores every detected goal under data/events/NNNN/ (small photo f1.jpg and meta.json) and writes one
line per goal to data/goals.csv.

"Recorded" means: the GameController counted the goal. The program that sends the goals (goal_link.py)
puts the GameController's answer into the goal's folder as gc.json. A goal without an answer is unrecorded.
"""

import csv
import json
import logging
import os
import shutil
import threading
import time

log = logging.getLogger("events")

ANSWER_S = 15.0  # the sender tries for 10 s
COLUMNS = ["goal", "date", "time", "recorded", "reason", "confidence", "photo", "device"]


class EventStore(object):
    def __init__(self, directory, keep=200, csv_path=None, device=""):
        self.dir = directory
        self.keep = int(keep)
        self.csv_path = csv_path or os.path.join(os.path.dirname(os.path.abspath(directory)), "goals.csv")
        self.device = device
        self.recorded = self.unrecorded = 0    # since the start
        self.last_result = None
        self._lock = threading.RLock()
        self._waiting = {}                     # goal number -> time.monotonic() when it was stored
        os.makedirs(self.dir, exist_ok=True)
        self._events = self._load()
        self._last_id = max([e["id"] for e in self._events] + [self._last_csv_id()])
        for e in self._events:                 # the program was stopped before the answer came
            if "result" not in e:
                self._settle(e, self._answer(e["id"]) or (False, "no answer before the detector was stopped"))

    def _load(self):
        out = []
        for name in sorted(os.listdir(self.dir)):
            meta = os.path.join(self.dir, name, "meta.json")
            if name.isdigit() and os.path.exists(meta):
                try:
                    with open(meta) as f:
                        out.append(json.load(f))
                except Exception:
                    log.warning("skipping broken event %s", name)
        return out

    def _last_csv_id(self):
        """Goal numbers go on after the pictures were deleted, so that every line has its own number."""
        try:
            with open(self.csv_path, newline="") as f:
                return max([int(r["goal"]) for r in csv.DictReader(f) if (r.get("goal") or "").isdigit()] or [0])
        except OSError:
            return 0

    def next_id(self):
        with self._lock:
            self._last_id += 1
            return self._last_id

    def add(self, event_id, jpegs, meta):
        folder = self._folder(event_id)
        os.makedirs(folder, exist_ok=True)
        for i, data in enumerate(jpegs):
            with open(os.path.join(folder, "f%d.jpg" % (i + 1)), "wb") as f:
                f.write(data)
        meta = dict({"time": time.strftime("%Y-%m-%d %H:%M:%S")}, **dict(meta, id=event_id, frames=len(jpegs)))
        with self._lock:
            self._write(folder, meta)
            self._events.append(meta)
            self._waiting[event_id] = time.monotonic()
            while len(self._events) > self.keep:
                old = self._events.pop(0)
                shutil.rmtree(self._folder(old["id"]), ignore_errors=True)
        return meta

    def update(self, event_id, **fields):
        with self._lock:
            for e in self._events:
                if e["id"] == event_id:
                    e.update(fields)
                    self._write(self._folder(event_id), e)
                    return e
        return None

    # ---- was the goal recorded by the GameController?
    def waiting(self):
        return len(self._waiting)

    def check_answers(self):
        """Called a few times per second."""
        for event_id, since in list(self._waiting.items()):
            answer = self._answer(event_id)
            if answer is None and time.monotonic() - since > ANSWER_S:
                answer = False, "no answer from the GameController"
            if answer is None:
                continue
            with self._lock:
                self._waiting.pop(event_id, None)
                for e in self._events:
                    if e["id"] == event_id:
                        self._settle(e, answer)
                        if answer[0]:
                            self.recorded += 1
                        else:
                            self.unrecorded += 1
                        self.last_result = dict(e["result"], id=event_id, time=e["time"])

    def _answer(self, event_id):
        """(recorded, text) as written by the sender, or None."""
        try:
            with open(os.path.join(self._folder(event_id), "gc.json")) as f:
                a = json.load(f)
            return bool(a["recorded"]), str(a["text"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _settle(self, e, answer):
        e["result"] = {"recorded": answer[0], "reason": answer[1]}
        try:
            self._write(self._folder(e["id"]), e)
            self._append_csv(e)
        except OSError as err:  # a full disk must not stop the detector
            log.error("could not write the goal list: %s", err)

    def _append_csv(self, e):
        new = not os.path.exists(self.csv_path)
        date, _, clock = e["time"].partition(" ")
        photo = os.path.join(os.path.basename(self.dir), "%04d" % e["id"], "f%d.jpg" % max(1, e.get("frames") or 1))
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLUMNS)
            w.writerow([e["id"], date, clock, "yes" if e["result"]["recorded"] else "no", e["result"]["reason"],
                        e.get("confidence"), photo, self.device])

    # ---- files
    def _folder(self, event_id):
        return os.path.join(self.dir, "%04d" % int(event_id))

    def _write(self, folder, meta):
        tmp = os.path.join(folder, "meta.json.tmp")
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, os.path.join(folder, "meta.json"))

    def list(self):
        with self._lock:
            return list(reversed(self._events))

    def frame_path(self, event_id, n):
        p = os.path.join(self._folder(event_id), "f%d.jpg" % int(n))
        return p if os.path.exists(p) else None

    def clear(self):
        """Deletes the pictures. The list in goals.csv stays."""
        with self._lock:
            for e in self._events:
                shutil.rmtree(self._folder(e["id"]), ignore_errors=True)
            self._events = []
            self._waiting = {}
