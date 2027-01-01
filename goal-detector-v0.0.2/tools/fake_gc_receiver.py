#!/usr/bin/env python3
"""Stand-in for the GameController's goal receiver (TCP 3737) — test goal sending without the real GC.

Run on any PC in the same network (or on the Jetson itself with gc.host = 127.0.0.1):
    python3 tools/fake_gc_receiver.py [--port 3737] [--save received]
"""
import argparse
import os
import socket
import struct
import time


def read_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=3737)
    ap.add_argument("--save", default="received_goals")
    args = ap.parse_args()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(5)
    print("fake GameController listening on TCP %d ..." % args.port)
    while True:
        conn, peer = srv.accept()
        try:
            team, seq, ts, n = struct.unpack("<BHIB", read_exact(conn, 8))
            frames = []
            for _ in range(n):
                size = struct.unpack("<I", read_exact(conn, 4))[0]
                frames.append(read_exact(conn, size))
            side = "HOME" if team == 1 else "AWAY"
            print("%s  GOAL from %s  team=%d (%s) seq=%d frames=%d sizes=%s"
                  % (time.strftime("%H:%M:%S"), peer[0], team, side, seq, n, [len(f) for f in frames]))
            folder = os.path.join(args.save, "%04d" % seq)
            os.makedirs(folder, exist_ok=True)
            for i, f in enumerate(frames):
                with open(os.path.join(folder, "f%d.jpg" % (i + 1)), "wb") as fh:
                    fh.write(f)
        except EOFError:
            print("%s  connection from %s closed without a goal (connection test)" % (time.strftime("%H:%M:%S"), peer[0]))
        finally:
            conn.close()


if __name__ == "__main__":
    main()
