"""Lightweight Jetson/Linux health readings (no extra packages, no sudo)."""

import glob
import os
import time


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:
        return None


class SystemStats(object):
    def __init__(self):
        self._cpu_prev = None
        self._cache = {}
        self._cache_t = 0.0
        self.model = (_read("/proc/device-tree/model") or "").replace("\x00", "") or "unknown device"
        rel = _read("/etc/nv_tegra_release") or ""
        self.l4t = rel.split(",")[0].replace("# ", "") if rel else ""
        self.start = time.time()

    def _cpu_pct(self):
        line = (_read("/proc/stat") or "").splitlines()
        if not line:
            return None
        vals = [int(v) for v in line[0].split()[1:]]
        idle, total = vals[3] + (vals[4] if len(vals) > 4 else 0), sum(vals)
        prev, self._cpu_prev = self._cpu_prev, (idle, total)
        if not prev or total == prev[1]:
            return None
        return round(100.0 * (1 - (idle - prev[0]) / float(total - prev[1])), 1)

    def _temps(self):
        out = {}
        for zone in glob.glob("/sys/devices/virtual/thermal/thermal_zone*"):
            name = (_read(os.path.join(zone, "type")) or "").lower()
            t = _read(os.path.join(zone, "temp"))
            if t and t.lstrip("-").isdigit():
                v = int(t) / 1000.0
                if "cpu" in name:
                    out["cpu"] = round(v, 1)
                elif "gpu" in name:
                    out["gpu"] = round(v, 1)
                elif "thermal" in name or "soc" in name:
                    out.setdefault("board", round(v, 1))
        return out

    def _mem(self):
        info = {}
        for line in (_read("/proc/meminfo") or "").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
        total, avail = info.get("MemTotal"), info.get("MemAvailable")
        if not total or avail is None:
            return None
        return {"used_mb": (total - avail) // 1024, "total_mb": total // 1024,
                "swap_used_mb": (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) // 1024}

    def read(self):
        now = time.time()
        if now - self._cache_t < 1.0:
            return self._cache
        gpu = _read("/sys/devices/gpu.0/load") or _read("/sys/devices/platform/gpu.0/load")
        self._cache = {
            "device": self.model,
            "l4t": self.l4t,
            "cpu_pct": self._cpu_pct(),
            "gpu_pct": round(int(gpu) / 10.0, 1) if gpu and gpu.isdigit() else None,
            "temps": self._temps(),
            "mem": self._mem(),
            "uptime_s": int(now - self.start),
        }
        self._cache_t = now
        return self._cache
