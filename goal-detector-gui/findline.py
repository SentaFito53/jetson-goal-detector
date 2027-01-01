"""Finds the white goal line in a camera picture and suggests the goal area behind it.

The line may lie at any angle. The edge that counts is the one inside the goal, because the whole
ball must be over the whole line. The suggestion is only a start: a person checks it before saving.
"""

import cv2
import numpy as np

import zone


class NotFound(Exception):
    pass


def _fit(x, y):
    """Straight line y = a*x + b that ignores outliers (grass blades, a ball on the line)."""
    for tolerance in (2.0, 5.0):       # a board has a sharp edge, a line painted on grass a rough one
        found = _fit_within(x, y, tolerance)
        if found:
            return found
    raise NotFound("The edge of the line is not clear enough. Click the points by hand.")


def _fit_within(x, y, tolerance):
    rng, best, keep = np.random.RandomState(0), -1, None
    for _ in range(200):
        i, j = rng.randint(0, len(x), 2)
        if abs(x[i] - x[j]) < 20:
            continue
        a = (y[j] - y[i]) / float(x[j] - x[i])
        ok = np.abs(y - (a * (x - x[i]) + y[i])) < tolerance
        if ok.sum() > best:
            best, keep = ok.sum(), ok
    if keep is None or best < 0.5 * len(x):
        return None
    a, b = np.polyfit(x[keep], y[keep], 1)
    return a, b


def _half(a, b, inside_is_more, w, h):
    """The part of the picture on one side of y = a*x + b, as a polygon that starts with the line."""
    sign = 1 if inside_is_more else -1
    corners = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    side = [sign * (y - (a * x + b)) for x, y in corners]
    out = []
    for i in range(4):
        j = (i + 1) % 4
        p, q, s, t = corners[i], corners[j], side[i], side[j]
        if s >= 0:
            out.append(p)
        if (s >= 0) != (t >= 0):
            k = s / (s - t)
            out.append((p[0] + k * (q[0] - p[0]), p[1] + k * (q[1] - p[1])))
    on_line = [abs(y - (a * x + b)) < 1e-6 * max(w, h) for x, y in out]
    for i in range(len(out)):  # start with the two points on the line
        if on_line[i] and on_line[(i + 1) % len(out)]:
            return out[i:] + out[:i]
    return out


def find(img, old_zone=(), other_side=False):
    """Returns the goal area as points from 0 to 1. img is a BGR picture.

    The goal is taken to be on the side where the area in use is, or else at the bottom.
    """
    h, w = img.shape[:2]
    # grass is dark in at least one colour; a white line is bright in all three, also with a tint
    low = cv2.GaussianBlur(img.min(axis=2), (5, 5), 0)
    level, mask = cv2.threshold(low, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if low[mask > 0].size == 0 or low[mask > 0].mean() - low[mask == 0].mean() < 40:
        raise NotFound("No white line in the picture.")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.005 * w * h:
            continue
        ys, xs = np.nonzero(labels == i)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        _, (s1, s2), _ = cv2.minAreaRect(pts[::max(1, len(pts) // 3000)].copy())
        length, width = max(s1, s2), min(s1, s2)
        if length >= 0.5 * min(w, h) and width <= 0.35 * length and (best is None or length > best[0]):
            best = (length, i, stats[i, cv2.CC_STAT_WIDTH] * h < stats[i, cv2.CC_STAT_HEIGHT] * w)
    if best is None:
        raise NotFound("No white goal line found. Click the points by hand.")
    _, label, upright = best
    line = labels == label
    if upright:
        line, w, h = line.T, h, w      # work on "y from x" in both cases
    cols = np.nonzero(line.any(axis=0))[0]
    first = line[:, cols].argmax(axis=0)
    last = h - line[::-1][:, cols].argmax(axis=0)
    ok = (first > 1) & (last < h - 1)  # not where the line leaves the picture
    if ok.sum() < 0.3 * w:
        raise NotFound("Only a small part of the line is in the picture. Click the points by hand.")
    upper, lower = _fit(cols[ok], first[ok]), _fit(cols[ok], last[ok])

    more = True                        # goal below (or right of) the line
    if len(old_zone) >= 3:
        cx = sum(p[0] for p in old_zone) / len(old_zone) * (h if upright else w)
        cy = sum(p[1] for p in old_zone) / len(old_zone) * (w if upright else h)
        u, v = (cy, cx) if upright else (cx, cy)
        more = v > (upper[0] + lower[0]) / 2 * u + (upper[1] + lower[1]) / 2
    if other_side:
        more = not more
    a, b = lower if more else upper
    poly = [(x / float(w), y / float(h)) for x, y in _half(a, b, more, w, h)]
    if upright:
        poly = [(y, x) for x, y in poly]
    poly = [(min(1.0, max(0.0, x)), min(1.0, max(0.0, y))) for x, y in poly]
    if zone.problem(poly):
        raise NotFound("There is too little room behind the line. Click the points by hand.")
    return poly
