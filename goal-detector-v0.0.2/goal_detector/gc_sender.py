"""Send goal events to the (modified) RoboCup GameController.

Protocol (TCP, port 3737, little-endian) — same as the GoalFootageReceiver in the repo's GameController:
    [team_id:u8][seq:u16][timestamp:u32][num_frames:u8]
    then per frame: [jpeg_size:u32][jpeg bytes]   (max 100 KB per frame, max 10 frames)
"""

import logging
import re
import socket
import struct
import time

import cv2

log = logging.getLogger("gc")

MAX_FRAME = 102400


def encode_frames(frames, quality):
    out = []
    for f in frames:
        q = int(quality)
        data = b""
        while q >= 20:
            ok, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            data = buf.tobytes() if ok else b""
            if data and len(data) <= MAX_FRAME:
                break
            q -= 10
        if data and len(data) <= MAX_FRAME:
            out.append(data)
    return out


def build_packet(team_id, seq, jpegs, timestamp=None):
    ts = int(time.time() if timestamp is None else timestamp) & 0xFFFFFFFF
    jpegs = jpegs[:10]
    parts = [struct.pack("<BHIB", int(team_id) & 0xFF, int(seq) & 0xFFFF, ts, len(jpegs))]
    for j in jpegs:
        parts.append(struct.pack("<I", len(j)))
        parts.append(j)
    return b"".join(parts)


def source_address(bind):
    """Turn the gc.bind setting (interface name, own IP address or blank) into a source address."""
    bind = (bind or "").strip()
    if not bind:
        return None
    if re.match(r"^\d+\.\d+\.\d+\.\d+$", bind):
        return (bind, 0)
    try:
        import fcntl
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            res = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", bind.encode()[:15]))  # SIOCGIFADDR
        finally:
            s.close()
        return (socket.inet_ntoa(res[20:24]), 0)
    except (OSError, ImportError):
        raise OSError("network '%s' has no IP address (cable out or Wi-Fi off?)" % bind)


def send_goal(host, port, team_id, seq, jpegs, timeout=2.0, retries=2, bind=""):
    """Returns dict(ok, message, ms)."""
    if not jpegs:
        return {"ok": False, "message": "no frames to send", "ms": 0}
    packet = build_packet(team_id, seq, jpegs)
    last = ""
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            s = socket.create_connection((host, int(port)), timeout=timeout, source_address=source_address(bind))
            try:
                s.sendall(packet)
                s.shutdown(socket.SHUT_WR)
            finally:
                s.close()
            ms = int((time.time() - t0) * 1000)
            log.info("goal #%d sent to GC %s:%s (%d bytes, %d ms)", seq, host, port, len(packet), ms)
            return {"ok": True, "message": "sent (%d KB)" % (len(packet) // 1024), "ms": ms}
        except (socket.error, OSError) as e:
            last = str(e) or e.__class__.__name__
            log.warning("send to GC failed (attempt %d): %s", attempt + 1, last)
            time.sleep(0.3)
    return {"ok": False, "message": last, "ms": 0}


def check_connection(host, port, timeout=2.0, bind=""):
    """Open and close a TCP connection without sending a goal (the GC ignores empty connections)."""
    t0 = time.time()
    try:
        s = socket.create_connection((host, int(port)), timeout=timeout, source_address=source_address(bind))
        s.close()
        return {"ok": True, "message": "GameController reachable", "ms": int((time.time() - t0) * 1000)}
    except (socket.error, OSError) as e:
        return {"ok": False, "message": str(e) or e.__class__.__name__, "ms": 0}
