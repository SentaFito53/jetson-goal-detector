"""Stores every detected goal:

  data/events/2027-01-01_22-16-05/22-17-31.jpg   the photo: a folder for each start of the detector, named
                                                 with its date and time, and the time of the goal as name
  data/events/.goals/NNNN/meta.json              the data of goal NNNN (hidden, for the programs)
  data/goals.csv                                 the list of all goals, one line per goal

"Recorded" means: the GameController counted the goal. The program that sends the goals (goal_link.py)
puts the GameController's answer next to meta.json as gc.json. A goal without an answer is unrecorded.
"""

import csv
import json
import logging
import os
import re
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
        self._started = time.monotonic()
        self._session = None                   # folder of the photos since the start, made with the first goal
        self.data = os.path.join(self.dir, ".goals")
        os.makedirs(self.data, exist_ok=True)
        try:
            self._move_old_goals()
        except Exception:                      # never a reason not to start
            log.exception("moving the goals of the older version failed")
        self._events = self._load()
        self._last_id = max([e["id"] for e in self._events] + [self._last_csv_id()])
        for e in self._events:                 # the program was stopped before the answer came
            if "result" not in e:
                self._settle(e, self._answer(e["id"]) or (False, "no answer before the detector was stopped"))

    def _load(self):
        out = []
        for name in sorted((n for n in os.listdir(self.data) if n.isdigit()), key=int):
            meta = os.path.join(self.data, name, "meta.json")
            if os.path.exists(meta):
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
        meta = dict({"time": time.strftime("%Y-%m-%d %H:%M:%S")}, **dict(meta, id=event_id, frames=len(jpegs)))
        if self._session is None:  # not earlier: the Jetson's clock may be wrong until it has internet
            self._session = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(time.time() - (time.monotonic() - self._started)))
        meta["photos"] = []
        for data in jpegs:
            photo = self._new_photo(self._session, meta["time"])
            with open(os.path.join(self.dir, photo), "wb") as f:
                f.write(data)
            meta["photos"].append(photo)
        with self._lock:
            self._write(folder, meta)
            self._events.append(meta)
            self._waiting[event_id] = time.monotonic()
            while len(self._events) > self.keep:
                self._delete(self._events.pop(0))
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
        return self._read_answer(self._folder(event_id))

    @staticmethod
    def _read_answer(folder):
        try:
            with open(os.path.join(folder, "gc.json")) as f:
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
        photo = os.path.join(os.path.basename(self.dir), e["photos"][0]) if e.get("photos") else ""
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLUMNS)
            w.writerow([e["id"], date, clock, "yes" if e["result"]["recorded"] else "no", e["result"]["reason"],
                        e.get("confidence"), photo, self.device])

    # ---- files
    def _folder(self, event_id):
        return os.path.join(self.data, "%04d" % int(event_id))

    def _new_photo(self, session, when):
        """Name of a new photo (folder/time.jpg). A second goal in the same second gets _2."""
        os.makedirs(os.path.join(self.dir, session), exist_ok=True)
        name, n = when[11:].replace(":", "-"), 1
        while True:
            photo = os.path.join(session, name + ("_%d" % n if n > 1 else "") + ".jpg")
            if not os.path.exists(os.path.join(self.dir, photo)):
                return photo
            n += 1

    def _delete(self, e):
        for photo in e.get("photos", []):
            try:
                os.remove(os.path.join(self.dir, photo))
                os.rmdir(os.path.dirname(os.path.join(self.dir, photo)))  # only works when it is empty
            except OSError:
                pass
        shutil.rmtree(self._folder(e["id"]), ignore_errors=True)

    def _write(self, folder, meta):
        tmp = os.path.join(folder, "meta.json.tmp")
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, os.path.join(folder, "meta.json"))

    def list(self):
        with self._lock:
            return list(reversed(self._events))

    def frame_path(self, event_id, n):
        with self._lock:
            photos = next((e.get("photos", []) for e in self._events if e["id"] == int(event_id)), [])
        p = os.path.join(self.dir, photos[int(n) - 1]) if 1 <= int(n) <= len(photos) else None
        return p if p and os.path.exists(p) else None

    def clear(self):
        """Deletes the pictures. The list in goals.csv stays."""
        with self._lock:
            for e in self._events:
                self._delete(e)
            self._events = []
            self._waiting = {}

    # ---- goals of the older version: events/NNNN/ with meta.json, gc.json and f1.jpg (or f1 to f5.jpg)
    def _move_old_goals(self):
        """Moves them to the new places. Goals less than 10 minutes apart go into one folder, named by the first."""
        names = sorted((n for n in os.listdir(self.dir) if re.match(r"\d+$", n)), key=int)
        moved, session, last = {}, None, None
        for name in names:
            old, new = os.path.join(self.dir, name), self._folder(name)
            try:
                with open(os.path.join(old, "meta.json")) as f:
                    meta = json.load(f)
                when = time.mktime(time.strptime(meta["time"], "%Y-%m-%d %H:%M:%S"))
            except (OSError, ValueError, KeyError):
                continue
            if os.path.exists(new):
                continue
            if last is None or not 0 <= when - last < 600:
                session = meta["time"].replace(" ", "_").replace(":", "-")
            last, meta["photos"] = when, []
            shots = sorted((n for n in os.listdir(old) if re.match(r"f\d+\.jpg$", n)), key=lambda n: int(n[1:-4]))
            if shots:  # the last one is the moment of the goal; the others stay with the data
                meta["photos"] = [self._new_photo(session, meta["time"])]
                os.rename(os.path.join(old, shots[-1]), os.path.join(self.dir, meta["photos"][0]))
            meta["frames"] = len(meta["photos"])
            # not waiting any more, so that the sender never sends an old goal
            known = "result" in meta
            if not known:
                answer = self._read_answer(old) or (False, "no answer before the detector was stopped")
                meta["result"] = {"recorded": answer[0], "reason": answer[1]}
            self._write(old, meta)
            os.rename(old, new)
            if not known:
                self._append_csv(meta)
            elif meta["photos"]:
                moved[str(meta["id"])] = os.path.join(os.path.basename(self.dir), meta["photos"][0])
        if moved:
            self._correct_csv(moved)
            log.info("moved the photos of %d goals into folders with date and time", len(moved))

    def _correct_csv(self, photos):
        with open(self.csv_path, newline="") as f:
            rows = list(csv.reader(f))
        for r in rows[1:]:
            if len(r) > 6 and r[0] in photos and re.match(r"[^/]+/\d+/f\d+\.jpg$", r[6]):
                r[6] = photos[r[0]]
        with open(self.csv_path + ".tmp", "w", newline="") as f:
            csv.writer(f).writerows(rows)
        os.replace(self.csv_path + ".tmp", self.csv_path)
