"""Config handling: defaults, load/save config.json and calibration.json."""

import copy
import json
import logging
import os
import threading
import time

log = logging.getLogger("config")

DEFAULTS = {
    "device": {"name": "GD-01"},
    "camera": {
        "source": 0,            # 0 = /dev/video0, or a video file path / RTSP URL for testing
        "reader": "v4l2",       # v4l2 = direct and fast (USB camera on the Jetson) | opencv
        "width": 640,
        "height": 360,
        "fps": 30,
        "fourcc": "YUYV",       # uncompressed; the Logitech camera gives 30 fps up to 640x360 with it
        "fixed_rate": True,     # v4l2 only: don't let the camera lower its frame rate in dim light
        "flip": False,          # rotate 180 degrees if the camera is mounted upside down
    },
    "model": {
        "backend": "auto",      # auto | tensorrt | opencv | mock
        "engine": "models/yolov5n_s0.fp16.engine",
        "onnx": "models/yolov5n_s0.onnx",
        "input_size": 640,
        "output_format": "auto",  # auto | v5 | v8 | nms | boxes
        "ball_class_id": 0,     # 0 in the RoboCup model; 32 = "sports ball" in COCO models
        "conf_threshold": 0.30,
        "nms_threshold": 0.45,
    },
    "goal": {
        "method": "full",       # center | full | overlap
        "overlap_pct": 0.6,
        "confirm_frames": 3,    # frames in a row in the zone, for a ball that was first seen there
        "confirm_tracked": 2,   # the same for a ball that was followed from outside into the zone
        "release_frames": 30,   # frames a counted ball must be SEEN outside the zone before it can count again
        "absent_release_s": 10.0,  # ...or seconds without seeing it in the zone (it was carried away)
        "max_miss_frames": 1,   # frames the ball may be undetected without breaking confirmation
        "cooldown_s": 3.0,
        "ball_conf": 0.6,       # only the best box counts as the ball, and only from this confidence
        "ball_look": 0.10,      # ...and if this share of it is white or orange (feet and hands: below 0.06); 0 = off
        "auto_arm": True,       # start monitoring automatically on boot
    },
    "gc": {
        "enabled": False,       # send goals to the GameController (TCP, port 3737)
        "host": "192.168.123.58",
        "port": 3737,
        "bind": "",             # network to send from: "" = automatic, or eth0 / wlan0 / an own IP address
        "team_id": 1,           # 1 = home, 2 = away (team that scores in this goal)
        "timeout_s": 2.0,
        "frames": 5,
        "jpeg_quality": 70,
    },
    "web": {
        "host": "0.0.0.0",
        "port": 8080,
        "stream_fps": 10,
        "stream_width": 640,
        "stream_quality": 70,
    },
    "events": {"dir": "data/events", "keep": 1000, "photo_quality": 50},  # about 40 KB per goal
}

# keys that only take effect after a restart
RESTART_KEYS = {
    ("camera", "source"), ("camera", "width"), ("camera", "height"), ("camera", "fps"),
    ("camera", "fourcc"), ("camera", "reader"), ("camera", "fixed_rate"), ("model", "backend"), ("model", "engine"), ("model", "onnx"),
    ("model", "input_size"), ("web", "host"), ("web", "port"), ("events", "dir"),
}


def _merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(default, value):
    """Cast an incoming value to the type of the default (for settings from the web UI)."""
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(default, int) and not isinstance(default, bool):
        if isinstance(value, str) and not value.strip().lstrip("-").isdigit() and default == 0:
            return value  # camera source may be a path
        return int(float(value))
    if isinstance(default, float):
        return float(value)
    if isinstance(default, str):
        return str(value).strip()
    return value


class ConfigStore(object):
    def __init__(self, path, root):
        self.path = path
        self.root = root
        self.calib_path = os.path.join(os.path.dirname(path), "calibration.json")
        self._lock = threading.Lock()
        self._listeners = []
        self._runtime = {}
        self.restart_pending = False
        file_cfg = {}
        if os.path.exists(path):
            try:
                with open(path) as f:
                    file_cfg = json.load(f)
            except Exception as e:  # keep running with defaults rather than dying
                log.error("could not read %s (%s), using defaults", path, e)
        else:
            log.warning("%s not found, writing defaults", path)
        self._file = _merge(DEFAULTS, file_cfg)
        self.calibration = self._load_calibration()
        if not os.path.exists(path):
            self._save()

    # ---- access
    def get(self):
        with self._lock:
            return _merge(self._file, self._runtime)

    def file_config(self):
        with self._lock:
            return copy.deepcopy(self._file)

    def abspath(self, p):
        return p if os.path.isabs(p) else os.path.join(self.root, p)

    def on_change(self, fn):
        self._listeners.append(fn)

    def apply_runtime_overrides(self, overrides):
        with self._lock:
            self._runtime = _merge(self._runtime, overrides)

    # ---- update from web
    def update(self, patch):
        """Merge a partial config. Unknown keys are ignored. Returns (changed, restart_required)."""
        changed = []
        with self._lock:
            for section, values in (patch or {}).items():
                if section not in DEFAULTS or not isinstance(values, dict):
                    continue
                for key, value in values.items():
                    if key not in DEFAULTS[section]:
                        continue
                    try:
                        value = _coerce(DEFAULTS[section][key], value)
                    except (TypeError, ValueError):
                        raise ValueError("invalid value for %s.%s" % (section, key))
                    if self._file[section].get(key) != value:
                        self._file[section][key] = value
                        changed.append((section, key))
            if changed:
                self._save()
        restart = any(c in RESTART_KEYS for c in changed)
        if restart:
            self.restart_pending = True
        for fn in self._listeners:
            try:
                fn(changed)
            except Exception:
                log.exception("config listener failed")
        return changed, restart

    def _save(self):
        tmp = self.path + ".tmp"
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(self._file, f, indent=2)
        os.replace(tmp, self.path)

    # ---- calibration (goal zone polygon, normalised 0..1 image coordinates)
    def _load_calibration(self):
        if os.path.exists(self.calib_path):
            try:
                with open(self.calib_path) as f:
                    data = json.load(f)
                pts = data.get("points") or []
                if len(pts) >= 3:
                    return data
            except Exception as e:
                log.error("could not read calibration: %s", e)
        return {"points": [], "updated": None}

    def set_calibration(self, points):
        pts = []
        for p in points or []:
            x, y = float(p[0]), float(p[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("points must be normalised to 0..1")
            pts.append([round(x, 5), round(y, 5)])
        if pts and len(pts) < 3:
            raise ValueError("need at least 3 points")
        data = {"points": pts, "updated": time.strftime("%Y-%m-%d %H:%M:%S") if pts else None}
        with self._lock:
            self.calibration = data
            tmp = self.calib_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self.calib_path)
        return data
