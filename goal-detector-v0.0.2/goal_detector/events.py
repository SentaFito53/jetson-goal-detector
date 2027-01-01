"""Stores every detected goal (frames + metadata) under data/events/NNNN/."""

import json
import logging
import os
import shutil
import threading
import time

log = logging.getLogger("events")


class EventStore(object):
    def __init__(self, directory, keep=200):
        self.dir = directory
        self.keep = int(keep)
        self._lock = threading.Lock()
        os.makedirs(self.dir, exist_ok=True)
        self._events = self._load()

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

    def next_id(self):
        with self._lock:
            return (max([e["id"] for e in self._events]) + 1) if self._events else 1

    def add(self, event_id, jpegs, meta):
        folder = os.path.join(self.dir, "%04d" % event_id)
        os.makedirs(folder, exist_ok=True)
        for i, data in enumerate(jpegs):
            with open(os.path.join(folder, "f%d.jpg" % (i + 1)), "wb") as f:
                f.write(data)
        meta = dict(meta, id=event_id, frames=len(jpegs), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        self._write(folder, meta)
        with self._lock:
            self._events.append(meta)
            while len(self._events) > self.keep:
                old = self._events.pop(0)
                shutil.rmtree(os.path.join(self.dir, "%04d" % old["id"]), ignore_errors=True)
        return meta

    def update(self, event_id, **fields):
        with self._lock:
            for e in self._events:
                if e["id"] == event_id:
                    e.update(fields)
                    self._write(os.path.join(self.dir, "%04d" % event_id), e)
                    return e
        return None

    def _write(self, folder, meta):
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def list(self):
        with self._lock:
            return list(reversed(self._events))

    def frame_path(self, event_id, n):
        p = os.path.join(self.dir, "%04d" % int(event_id), "f%d.jpg" % int(n))
        return p if os.path.exists(p) else None

    def clear(self):
        with self._lock:
            for e in self._events:
                shutil.rmtree(os.path.join(self.dir, "%04d" % e["id"]), ignore_errors=True)
            self._events = []
