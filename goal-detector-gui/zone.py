"""Geometry of the goal area. All positions are from 0 to 1 (part of the picture's width and height).

The person gives 3 points: two on the goal line and one in the goal. The goal area is the whole part of
the picture on that side of the line.
"""


def clamp(x, y):
    return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))


def half(a, b, c):
    """The part of the picture on the side of the line a-b where c is, as a polygon that starts with the line."""
    corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    sign = 1 if _side(a, b, c) >= 0 else -1
    s = [sign * _side(a, b, p) for p in corners]
    out, on_line = [], []
    for i in range(4):
        j = (i + 1) % 4
        if s[i] >= 0:
            out.append(corners[i])
            on_line.append(s[i] == 0)
        if s[i] * s[j] < 0:
            k = s[i] / (s[i] - s[j])
            out.append(tuple(p + k * (q - p) for p, q in zip(corners[i], corners[j])))
            on_line.append(True)
    for i in range(len(out)):
        if on_line[i] and on_line[(i + 1) % len(out)]:
            return out[i:] + out[:i]
    return out


def three_points(polygon):
    """The 3 points that give this area, or [] if it isn't one side of a straight line."""
    n = len(polygon)
    if n < 3:
        return []
    c = tuple(sum(p[i] for p in polygon) / n for i in (0, 1))
    for i in range(n):
        a, b = polygon[i], polygon[(i + 1) % n]
        whole = half(a, b, c)
        if len(whole) >= 3 and max(abs(a[0] - b[0]), abs(a[1] - b[1])) > MIN_LINE \
                and abs(area(whole) - area(polygon)) < 0.002 and not _on_border(a, b):
            # a little away from the border, where the points can be seen and dragged
            return [tuple(p + k * (q - p) for p, q in zip(a, b)) for k in (0.05, 0.95)] + [c]
    return []


def _on_border(a, b):
    return any(a[i] == b[i] and a[i] in (0.0, 1.0) for i in (0, 1))


MIN_LINE = 0.15  # the two points on the line must be this far apart
MIN_SIDE = 0.03  # the third point must be this far from the line


def hint(points):
    """What to do next, or an empty text when the 3 points are good."""
    if len(points) < 2:
        return ["Click one end of the goal line.", "Click the other end of the goal line."][len(points)]
    a, b = points[:2]
    length = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    if length < MIN_LINE:
        return "Points 1 and 2 are too near to each other. Drag one of them."
    if len(points) == 2:
        return "Now click once inside the goal."
    if abs(_side(a, b, points[2])) / length < MIN_SIDE:
        return "Point 3 is too near to the line. Click inside the goal."
    return problem(half(*points))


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
