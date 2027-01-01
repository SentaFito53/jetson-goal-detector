"""Goal decision logic for any number of balls in view.

The goal zone is a polygon on the image (set in the web GUI): the area on the ground BEHIND the
goal line, between the posts. Every ball is followed separately, so a ball that lies still in or
next to the goal can't be mixed up with another one.

Only one of them is "the ball": the one with the highest confidence that also looks like a ball (see
ball_look.py). Only the ball can score; everything else (a foot, a hand) is shown as "other".

A goal is counted when a ball is completely in the zone for
  - `confirm_tracked` frames in a row, if it was followed from outside into the zone, or
  - `confirm_frames` frames in a row, if it was seen in the zone first (a very fast shot).

After its goal a ball is "held": it can't count again until it was SEEN outside the zone for
`release_frames` frames. The same holds for a ball that is in the zone when monitoring starts. A held
ball that disappears is remembered: a ball that shows up in the zone within `absent_release_s`
seconds, or later at the same spot, is taken for the same ball.

States: IDLE (not armed), NO_ZONE, LOCKED (starting, or a held ball is in view), CONFIRMING, READY.
"""

import time

import cv2
import numpy as np

IDLE, LOCKED, READY, CONFIRMING, NO_ZONE = "IDLE", "LOCKED", "READY", "CONFIRMING", "NO_ZONE"

LOST_AFTER_S = 0.4   # a ball that is not seen for this long is no longer followed
GATE = 0.8           # a ball may be this many ball sizes away from where it was expected
FAR_GATE = 3.0       # the same for a ball that was not found near: it may have been shot
RESTING = 3.0        # a ball that is slower than this many ball sizes per second did not jump far
SAME_SPOT = 0.5      # in ball sizes
LOOKS = 5            # a ball must look like one on average over this many pictures (a foot does now and then)
BEST_S = 0.1         # a ball may lose the first place for this long
FADE = 0.4           # a track keeps its best confidence, which fades to this share within a second


def in_zone(poly, box, method, overlap_pct):
    x1, y1, x2, y2 = box[:4]
    if method == "center":
        pt = (float((x1 + x2) / 2.0), float(y2))  # bottom-centre = where the ball touches the ground
        return cv2.pointPolygonTest(poly, pt, False) >= 0
    if method == "overlap":
        bx1, by1 = int(np.floor(x1)), int(np.floor(y1))
        bw, bh = max(1, int(np.ceil(x2)) - bx1), max(1, int(np.ceil(y2)) - by1)
        mask = np.zeros((bh, bw), np.uint8)
        shifted = (poly - np.array([bx1, by1], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [shifted], 1)
        return mask.mean() >= overlap_pct
    # "full": all four corners of the box inside the zone
    for pt in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        if cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) < 0:
            return False
    return True


def _spot(box):
    x1, y1, x2, y2 = box[:4]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(x2 - x1, y2 - y1, 1.0)


def _dist(ax, ay, bx, by):
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


class Track(object):
    """One ball that is being followed."""

    def __init__(self, box, now):
        self.box, self.born, self.seen = box, now, now
        self.x, self.y, self.size = _spot(box)
        self.vx = self.vy = 0.0
        self.inside = False
        self.was_outside = False  # seen outside the zone since it was found or released
        self.held = False         # already counted, or it was in the zone from the start
        self.in_count = self.out_count = self.miss = 0
        self.score = 0.0          # best confidence, fading
        self.scored_at = now
        self.looks = []           # how much it looked like a ball in the last pictures
        self.looked = False       # did it ever look like a ball?
        self.best = None          # when it was the best one

    def rate(self, box, now, min_look):
        """box may have a 6th value: how much it looks like a ball."""
        self.score = max(box[4], self.score * FADE ** max(0.0, now - self.scored_at))
        self.scored_at = now
        self.looks = (self.looks + [box[5] if len(box) > 5 else 1.0])[-LOOKS:]
        self.looks_now = sum(self.looks) / len(self.looks) >= min_look
        self.looked = self.looked or self.looks_now

    def is_candidate(self, min_conf):
        return self.looks_now and self.score >= min_conf

    def expected(self, now):
        dt = min(now - self.seen, LOST_AFTER_S)
        return self.x + self.vx * dt, self.y + self.vy * dt

    def speed(self):
        """Ball sizes per second."""
        return (self.vx ** 2 + self.vy ** 2) ** 0.5 / self.size

    def move(self, box, now):
        x, y, size = _spot(box)
        dt = max(now - self.seen, 1e-3)
        self.vx, self.vy = (x - self.x) / dt, (y - self.y) / dt
        self.x, self.y, self.size, self.box, self.seen = x, y, size, box, now


class GoalLogic(object):
    def __init__(self):
        self.armed = False
        self.state = IDLE
        self.inside = False       # is the ball in the zone in the newest frame?
        self.ball = None          # the ball in the newest frame (one of the given boxes)
        self.tracks = []
        self.lost = []            # held balls that disappeared
        self.start_count = 0      # frames since the start; balls already in the zone are held
        self.last_goal_time = 0.0

    def arm(self, on):
        self.armed = bool(on)
        self.state = LOCKED if on else IDLE
        self.tracks, self.lost, self.start_count = [], [], 0

    def update(self, balls, frame_shape, points, gcfg, now=None):
        """balls: list of (x1,y1,x2,y2,conf[,look]). points: normalised polygon. Returns the ball that scored, or None."""
        now = time.time() if now is None else now
        balls = _without_doubles(balls or [])
        min_conf, min_look = float(gcfg.get("ball_conf", 0.0)), float(gcfg.get("ball_look", 0.0))
        # without tracks (not armed or no zone) only the newest picture decides
        good = [b for b in balls if b[4] >= min_conf and (len(b) < 6 or b[5] >= min_look)]
        self.ball = good[0] if good else None
        if not points or len(points) < 3:
            self.inside = False
            self.tracks, self.lost, self.start_count = [], [], 0
            self.state = NO_ZONE if self.armed else IDLE
            return None
        h, w = frame_shape[:2]
        poly = np.array([[p[0] * w, p[1] * h] for p in points], dtype=np.float32)
        inside = [in_zone(poly, b, gcfg["method"], float(gcfg["overlap_pct"])) for b in balls]
        self.inside = any(i for b, i in zip(balls, inside) if b is self.ball)
        if not self.armed:
            self.state = IDLE
            return None

        confirm = max(1, int(gcfg["confirm_frames"]))
        confirm_tracked = max(1, int(gcfg.get("confirm_tracked", 2)))
        release = max(1, int(gcfg["release_frames"]))
        max_miss = max(0, int(gcfg.get("max_miss_frames", 1)))
        absent = float(gcfg.get("absent_release_s", 10.0))
        starting = self.start_count < release
        self.start_count += 1

        self._forget(now)
        seen = self._follow(balls, inside, now, absent)
        for t in seen:
            t.rate(t.box, now, min_look)
        best = [t for t in seen if t.is_candidate(min_conf)]
        best = max(best, key=lambda t: t.score) if best else None
        if best:
            best.best = now
        self.ball, self.inside = (best.box, best.inside) if best else (None, False)
        goal = None
        for t in self.tracks:
            if t not in seen:
                t.miss += 1
                if t.miss > max_miss:
                    t.in_count = 0
                continue
            t.miss = 0
            if t.inside:
                t.out_count = 0
                t.in_count += 1
                if starting and not t.was_outside:
                    t.held = True
                is_ball = t.best is not None and now - t.best <= BEST_S
                if is_ball and not t.held and t.in_count >= (confirm_tracked if t.was_outside else confirm):
                    t.held, t.was_outside = True, False
                    if now - self.last_goal_time >= float(gcfg["cooldown_s"]):
                        self.last_goal_time, goal = now, t.box
            else:
                t.in_count = 0
                t.out_count += 1
                if t.held and t.out_count >= release:
                    t.held = False
                # is it the held ball that disappeared and is now back in play?
                if not t.held and self.lost and t.born >= self.lost[-1].seen:
                    if t.out_count >= (confirm if now - self.lost[-1].seen >= absent else release):
                        self.lost.pop()
                if not t.held:
                    t.was_outside = True

        if best and best.in_count and not best.held:
            self.state = CONFIRMING
        elif starting or any(t.held and t.looked for t in self.tracks):
            self.state = LOCKED
        else:
            self.state = READY
        return goal

    def _forget(self, now):
        """Stop following balls that were not seen for a while, but remember held ones."""
        for t in self.tracks:
            if now - t.seen > LOST_AFTER_S and t.held and t.best is not None:
                self.lost.append(t)
        self.lost = self.lost[-5:]
        self.tracks = [t for t in self.tracks if now - t.seen <= LOST_AFTER_S]

    def _follow(self, balls, inside, now, absent):
        """Match the balls of this frame to the followed ones, nearest first. Returns the tracks seen now."""
        used, seen = set(), []
        for gate in (GATE, FAR_GATE):
            pairs = []
            for i, b in enumerate(balls):
                x, y, size = _spot(b)
                for t in self.tracks:
                    if i in used or t in seen or (gate == FAR_GATE and t.held and t.speed() < RESTING):
                        continue
                    ex, ey = t.expected(now)
                    d = min(_dist(x, y, ex, ey), _dist(x, y, t.x, t.y)) / max(size, t.size)
                    if d <= gate:
                        pairs.append((d, i, t))
            for _, i, t in sorted(pairs, key=lambda p: p[0]):
                if i not in used and t not in seen:
                    used.add(i)
                    seen.append(t)
                    t.move(balls[i], now)
                    t.inside = inside[i]
        for i, b in enumerate(balls):
            if i in used:
                continue
            t = Track(b, now)
            t.inside = inside[i]
            if t.inside:
                old = self._remembered(t, now, absent)
                if old is not None:
                    self.lost.remove(old)
                    t.held = True
            self.tracks.append(t)
            seen.append(t)
        return seen

    def _remembered(self, t, now, absent):
        """The held ball that this new ball in the zone must be, or None."""
        near = [o for o in self.lost if _dist(t.x, t.y, o.x, o.y) < SAME_SPOT * o.size]
        recent = [o for o in self.lost if now - o.seen < absent]
        return (near or recent or [None])[-1]


def _without_doubles(balls):
    """Drop a second box on the same ball (the best box comes first)."""
    keep = []
    for b in sorted(balls, key=lambda b: -b[4]):
        x, y, size = _spot(b)
        if all(_dist(x, y, *_spot(k)[:2]) > SAME_SPOT * min(size, _spot(k)[2]) for k in keep):
            keep.append(b)
    return keep
