#!/usr/bin/env python3
"""Reports goals from the Jetson to the modified HSL GameController.

    python3 goal_link.py keygen GD-01             make the key file GD-01.key of a new device (once)
    python3 goal_link.py --host IP test           check the connection, no goal
    python3 goal_link.py --host IP goal           send one goal by hand
    python3 goal_link.py --host IP watch DIR      send every new goal of the goal detector app
                                                  (DIR = its data/events)

Every device has its own name and key. The GameController needs the lines of all key files in its
goal-detectors.keys. The device does not know at which goal it is mounted: the operator chooses left
or right for its name in the GameController.

Needs only Python 3.6 or newer. The message format is described in the GameController's
game_controller_net/src/goal_detector_receiver.rs.
"""

import argparse
import glob
import hashlib
import hmac
import json
import os
import re
import socket
import struct
import sys
import threading
import time

PORT = 3750
VERSION = 2
MAX_AGE_S = 10.0  # the GameController refuses goals that are older
RETRY_S = 0.5
STILL_CONNECTED_S = 4.0  # the GameController shows the device as offline after 10 s
TEST, GOAL, STILL_CONNECTED = 0, 1, 2
OUTCOMES = {
    0: (True, "connection test OK"),
    1: (True, "goal counted"),
    2: (True, "goal received, waiting for the operator"),
    3: (True, "goal had already been received"),
    4: (False, "goal ignored: the game is not in the Playing state"),
    5: (False, "goal ignored: it was detected too long ago"),
    6: (False, "goal ignored: another goal is waiting for the operator"),
    7: (False, "goal ignored: choose left or right for this device in the GameController"),
}
RECORDED = (1, 3)  # 3: counted, but the first answer got lost


class Refused(Exception):
    """The GameController answered in a way that trying again can't fix."""


def log(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


class Device(object):
    """The name and the key of this device."""

    def __init__(self, name, key):
        if not re.match(r"[A-Za-z0-9_-]{1,8}$", name):
            raise ValueError("a name must consist of 1 to 8 letters, digits, - or _")
        self.name, self.key = name, key


def load_device(path):
    with open(path) as f:
        words = f.read().split()
    try:
        key = bytes.fromhex(words[1]) if len(words) == 2 else b""
    except ValueError:
        key = b""
    if len(key) != 32:
        raise ValueError("%s must contain a name and a key of 64 hexadecimal digits" % path)
    return Device(words[0], key)


def find_key_file(folder):
    paths = glob.glob(os.path.join(folder, "*.key"))
    if len(paths) != 1:
        raise ValueError("%s must contain exactly one .key file (or use --key)" % folder)
    return paths[0]


def make_key(folder, name):
    device = Device(name, os.urandom(32))
    path = os.path.join(folder, name + ".key")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("%s %s\n" % (name, device.key.hex()))
    return path


def read_exact(sock, size):
    data = b""
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError
        data += chunk
    return data


def exchange(address, device, kind, event_id, age_s, timeout, bind):
    """Send one message over one connection. Returns the outcome code."""
    source = (bind, 0) if bind else None
    with socket.create_connection(address, timeout=timeout, source_address=source) as sock:
        challenge = read_exact(sock, 24)
        if challenge[:5] != b"RGGH" + bytes([VERSION]):
            raise Refused("this is not a GameController with the same goal detector version")
        nonce = challenge[8:]
        message = b"RGGE" + struct.pack("<BBBBI", VERSION, kind, 0, 0, int(age_s * 1000)) + event_id
        message += device.name.encode().ljust(8, b"\0")
        mac = hmac.new(device.key, b"RGG detector v2" + nonce + message, hashlib.sha256).digest()
        sock.sendall(message + mac)
        try:
            reply = read_exact(sock, 40)
        except EOFError:
            raise Refused("the GameController refused the message (does it have the same key for %s?)" % device.name)
        expected = hmac.new(device.key, b"RGG controller v2" + nonce + message + reply[:8], hashlib.sha256).digest()
        if not hmac.compare_digest(expected, reply[8:]) or reply[:5] != b"RGGR" + bytes([VERSION]):
            raise Refused("the reply is not from a GameController with the same key")
        return reply[5]


def send(address, device, test=False, timeout=2.0, bind="", detected=None):
    """Send a goal (or a test) and try again until it is too old. Returns (ok, text)."""
    code, text = deliver(address, device, test, timeout, bind, detected)
    return OUTCOMES.get(code, (False, ""))[0], text


def deliver(address, device, test=False, timeout=2.0, bind="", detected=None):
    """Like send, but returns (outcome code or None, text).

    The event ID stays the same for all tries, so that the goal can't count twice.
    detected is the time.monotonic() at which the goal was detected.
    """
    event_id = os.urandom(16)
    detected = time.monotonic() if detected is None else detected
    while True:
        started = time.monotonic()
        try:
            code = exchange(address, device, TEST if test else GOAL, event_id, started - detected, timeout, bind)
            text = OUTCOMES.get(code, (False, "unknown outcome %d" % code))[1]
            return code, "%s (%d ms)" % (text, (time.monotonic() - started) * 1000)
        except Refused as e:
            return None, str(e)
        except (OSError, EOFError) as e:
            error = str(e) or "connection closed"
        if test or time.monotonic() + RETRY_S - detected > MAX_AGE_S:
            return None, "no connection to %s:%d: %s" % (address[0], address[1], error)
        time.sleep(RETRY_S)


def stay_connected(address, device, timeout=2.0, bind="", stop=None, interval=STILL_CONNECTED_S):
    """Tell the GameController every few seconds that this device is connected. Logs only changes."""
    stop = stop or threading.Event()
    last = None
    while not stop.is_set():
        try:
            exchange(address, device, STILL_CONNECTED, bytes(16), 0, timeout, bind)
            state = "connected to the GameController"
        except Refused as e:
            state = str(e)
        except (OSError, EOFError):
            state = "no connection to the GameController (is the game started?)"
        if state != last:
            log(state)
            last = state
        stop.wait(interval)


def read_events(directory, known):
    """Returns the names of the goals that the goal detector app has stored.

    Goals in known are not read again, so that many stored goals don't cost time. Goals that already have
    a result are added to known.
    """
    found = set()
    try:
        names = os.listdir(directory)
    except OSError:
        return found
    for name in names:
        if name in known:
            found.add(name)
        elif name.isdigit():
            try:
                with open(os.path.join(directory, name, "meta.json")) as f:
                    goal = json.load(f)
                if "result" in goal:  # an old goal that was moved here: never send it
                    known.add(name)
                if "time" in goal:
                    found.add(name)
            except (OSError, ValueError, KeyError):
                pass  # not completely written yet
    return found


def watch(directory, on_goal, stop=None, interval=0.05):
    """Call on_goal(name, detected) for every goal that is stored from now on."""
    known = read_events(directory, set())
    while stop is None or not stop.is_set():
        events = read_events(directory, known)
        for event in sorted(events - known):
            on_goal(event, time.monotonic())
        known = events  # a deleted goal is forgotten: its number may be used again
        time.sleep(interval)


def write_answer(directory, name, code, text):
    """Tell the goal detector app what the GameController answered: gc.json in the folder of the goal."""
    path = os.path.join(directory, name, "gc.json")
    try:
        with open(path + ".tmp", "w") as f:
            json.dump({"recorded": code in RECORDED, "code": code, "text": re.sub(r" \(\d+ ms\)$", "", text)}, f)
        os.replace(path + ".tmp", path)
    except OSError as e:
        log("could not write %s: %s" % (path, e))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", help="IP address of the computer that runs the GameController")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--key", help="key file of this device (default: the .key file next to this script)")
    ap.add_argument("--bind", default="", help="own IP address to send from (default: automatic)")
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("command", choices=["keygen", "test", "goal", "watch"])
    ap.add_argument("path", nargs="?", help="name of the new device for keygen, events folder for watch")
    args = ap.parse_args()

    if args.command == "keygen":
        try:
            path = make_key(here, args.path or "")
        except FileExistsError as e:
            sys.exit("%s already exists. Delete it first if you want a new key." % e.filename)
        except ValueError as e:
            sys.exit(str(e))
        print("Key written to %s. Add its line to goal-detectors.keys of the GameController, and don't publish it." % path)
        return

    if not args.host:
        ap.error("--host is needed")
    try:
        device = load_device(args.key or find_key_file(here))
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    address = (args.host, args.port)

    def report(name, test):
        ok, text = send(address, device, test, args.timeout, args.bind)
        log("%s: %s: %s" % (device.name, name, text))
        return ok

    if args.command == "watch":
        if not args.path or not os.path.isdir(args.path):
            sys.exit("The events folder %s does not exist." % args.path)
        log("%s is waiting for goals in %s" % (device.name, args.path))
        goals = os.path.join(args.path, ".goals")  # the photos are in the folder itself
        os.makedirs(goals, exist_ok=True)
        threading.Thread(target=stay_connected, args=(address, device, args.timeout, args.bind), daemon=True).start()

        def goal(name, detected):
            code, text = deliver(address, device, False, args.timeout, args.bind, detected)
            log("%s: goal %s: %s" % (device.name, name, text))
            write_answer(goals, name, code, text)
        try:
            watch(goals, lambda name, detected: threading.Thread(target=goal, args=(name, detected)).start())
        except KeyboardInterrupt:
            pass
    else:
        sys.exit(0 if report(args.command, args.command == "test") else 1)


if __name__ == "__main__":
    main()
