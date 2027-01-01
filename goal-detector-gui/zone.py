"""Geometry of the goal area: a polygon with points from 0 to 1 (part of the picture's width and height)."""

EDGE = 0.02  # a click this near to the border of the picture means the border itself


def snap(x, y):
    def one(v):
        v = min(1.0, max(0.0, v))
        return 0.0 if v < EDGE else 1.0 if v > 1.0 - EDGE else v
    return one(x), one(y)


def nearest(points, x, y, max_dx, max_dy):
    """Index of the point at this position, or None."""
    best, found = 1.0, None
    for i, (px, py) in enumerate(points):
        d = ((px - x) / max_dx) ** 2 + ((py - y) / max_dy) ** 2
        if d <= best:
            best, found = d, i
    return found


def _side(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _cross(a, b, c, d):
    return _side(a, b, c) * _side(a, b, d) < 0 and _side(c, d, a) * _side(c, d, b) < 0


def area(points):
    n = len(points)
    return abs(sum(points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1]
                   for i in range(n))) / 2.0


def problem(points):
    """Why this can't be a goal area, or an empty text."""
    n = len(points)
    if n < 3:
        return "Click at least 3 points (now %d)." % n
    for i in range(n):
        for j in range(i + 1, n):
            if _cross(points[i], points[(i + 1) % n], points[j], points[(j + 1) % n]):
                return "The lines cross. Click the corners in order, or drag a point."
    if area(points) < 0.01:
        return "The area is too small."
    return ""
