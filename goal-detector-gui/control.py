"""Starts, stops and asks the goal detector and the program that sends goals to the GameController.

Both run as separate programs, so closing the window (or a crash of it) doesn't stop goal detection.
"""

import csv
import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request


def load(path):
    with open(path) as f:
        cfg = json.load(f)
    for key in ("detector_dir", "link_dir"):
        cfg[key] = os.path.realpath(os.path.expanduser(cfg[key]))
    return cfg


def processes():
    """(pid, command line as a list, working folder) of this user's programs."""
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open("/proc/%s/cmdline" % name, "rb") as f:
                    args = f.read().decode("utf-8", "replace").split("\0")[:-1]
                yield int(name), args, os.readlink("/proc/%s/cwd" % name)
            except OSError:
                pass  # ended meanwhile, or of another user


class Control(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.url = "http://127.0.0.1:%d" % cfg["port"]
        self.events = os.path.join(cfg["detector_dir"], "data", "events")
        self.goals_csv = os.path.join(cfg["detector_dir"], "data", "goals.csv")
        self.zone_file = os.path.join(cfg["detector_dir"], "config", "calibration.json")

    # ---- the two programs
    def detector_pids(self):
        return [pid for pid, args, cwd in processes()
                if cwd == self.cfg["detector_dir"] and "python" in os.path.basename((args or [""])[0])
                and args[1:3] == ["-m", "goal_detector"]]

    def link_pids(self):
        return [pid for pid, args, _ in processes()
                if "python" in os.path.basename((args or [""])[0]) and "watch" in args
                and any(os.path.basename(a) == "goal_link.py" for a in args)
                and os.path.realpath(args[-1]) == os.path.realpath(self.events)]

    def camera_user(self):
        """Another goal detector that is running, because only one program can use the camera."""
        for _, args, cwd in processes():
            if args[1:3] == ["-m", "goal_detector"] and cwd != self.cfg["detector_dir"]:
                return cwd
        return None

    def _run(self, args, cwd, log):
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "ab") as out:
            subprocess.Popen(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)

    def start(self):
        if not self.detector_pids():
            other = None if "--source" in self.cfg["detector_args"] else self.camera_user()
            if other:
                raise RuntimeError("Another goal detector is running in %s. Stop it first." % other)
            self._run(["./run.sh", "--port", str(self.cfg["port"])] + self.cfg["detector_args"],
                      self.cfg["detector_dir"], os.path.join(self.cfg["detector_dir"], "logs", "detector.log"))
        if self.cfg["send_goals"] and not self.link_pids():
            os.makedirs(self.events, exist_ok=True)
            self._run(["python3", "goal_link.py", "--host", self.cfg["gamecontroller_host"], "watch", self.events],
                      self.cfg["link_dir"], os.path.join(self.cfg["link_dir"], "logs", "link.log"))

    def stop(self):
        pids = self.detector_pids() + self.link_pids()
        for pid in pids:
            _signal(pid, signal.SIGTERM)
        end = time.time() + 10
        while time.time() < end and any(os.path.exists("/proc/%d" % p) for p in pids):
            time.sleep(0.2)
        left = set(pids) & set(self.detector_pids() + self.link_pids())
        for pid in left:
            _signal(pid, signal.SIGKILL)

    # ---- what they are doing
    def link_state(self):
        """'off', 'connected' or the reason why there is no connection."""
        pids = self.link_pids()
        if not pids:
            return "off"
        try:
            with open(os.readlink("/proc/%d/fd/1" % pids[0]), "rb") as f:
                f.seek(max(0, os.path.getsize(f.name) - 4000))
                lines = f.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return "unknown"
        for line in reversed(lines):
            if "no connection to the GameController" in line:
                return "no connection"
            if "connected to the GameController" in line:
                return "connected"
            if "GameController" in line and "waiting for goals" not in line:
                return re.sub(r"^[\d:]+ ", "", line)
        return "connecting"

    def _request(self, path, data=None, timeout=3):
        body = None if data is None else json.dumps(data).encode("utf-8")
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + path, body), timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(json.loads(e.read().decode("utf-8")).get("error", str(e)))

    def status(self):
        """The detector's status, or None while it isn't answering."""
        try:
            return self._request("/api/status")
        except (OSError, ValueError, RuntimeError, socket.timeout):
            return None

    def picture(self):
        """The newest camera picture as JPEG, without any drawing."""
        try:
            with urllib.request.urlopen(self.url + "/frame.jpg", timeout=5) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError("Press Stop and then Start once to see the camera picture here." if e.code == 404
                               else "No camera picture yet.")

    def monitor(self):
        self._request("/api/monitor", {"on": True})

    def stream(self):
        """Yields the JPEG pictures of the live view. The detector only makes them while someone looks."""
        with urllib.request.urlopen(self.url + "/stream.mjpg", timeout=5) as r:
            while True:
                size = 0
                while True:
                    line = r.readline()
                    if not line:
                        return
                    if line.lower().startswith(b"content-length:"):
                        size = int(line.split(b":")[1])
                    elif not line.strip() and size:
                        break
                data = r.read(size)
                if len(data) < size:
                    return
                yield data

    # ---- history
    def history(self):
        """All goals as dicts (the columns of goals.csv), newest first."""
        try:
            with open(self.goals_csv, newline="") as f:
                return [r for r in csv.DictReader(f) if r.get("goal")][::-1]
        except OSError:
            return []

    def photo_file(self, row):
        """The picture of a goal, or None when it was deleted."""
        path = os.path.join(os.path.dirname(self.goals_csv), row.get("photo") or "-")
        return path if os.path.isfile(path) else None

    # ---- goal area
    def zone(self):
        try:
            with open(self.zone_file) as f:
                return [tuple(p) for p in json.load(f).get("points") or []]
        except (OSError, ValueError):
            return []

    def backup_file(self):
        """The newest saved copy of an earlier goal area, or None."""
        folder = os.path.dirname(self.zone_file)
        names = sorted(n for n in os.listdir(folder) if re.match(r"calibration-\d{8}-\d{6}\.json$", n))
        return os.path.join(folder, names[-1]) if names else None

    def save_zone(self, points):
        """The detector uses the new area at once. The old one is kept in config/calibration-DATE.json."""
        if self.zone():
            with open(self.zone_file, "rb") as f:
                old = f.read()
            with open(self.zone_file[:-5] + time.strftime("-%Y%m%d-%H%M%S.json"), "wb") as f:
                f.write(old)
        self._request("/api/calibration", {"points": [list(p) for p in points]})


def _signal(pid, sig):
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass
