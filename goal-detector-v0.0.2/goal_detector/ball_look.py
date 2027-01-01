"""Does a box of the ball model look like a ball? The model was trained without feet and hands and gives
them up to 0.95, so the confidence alone can't tell them from the ball.

A ball has bright white parts (or is strongly orange); skin and clothes have neither. Checked with the
goal pictures of 2027-01-01: a foot or leg gives 0.15 or less, a fast ball 0.23 or more in most pictures.
One picture can be wrong, so goal_logic.py uses the average. A shoe with white parts still looks like a ball.
"""

import numpy as np


def look(frame, box):
    """Share of the box (0 to 1) that is white or orange like a ball."""
    x1, y1, x2, y2 = box[:4]
    mx, my = (x2 - x1) * 0.15, (y2 - y1) * 0.15      # the corners of the box are grass
    p = frame[int(y1 + my):int(y2 - my) + 1:2, int(x1 + mx):int(x2 - mx) + 1:2].reshape(-1, 3).astype(np.float32)
    if not len(p):
        return 0.0
    grass = float(np.median(frame[::12, ::12].max(axis=2)))  # so that it works in a dark hall too
    low, high = p.min(axis=1), p.max(axis=1)
    colour = (high - low) / np.maximum(high, 1)
    white = ((colour < 0.25) & (low > grass)).mean()
    orange = ((colour > 0.6) & (p[:, 2] >= high)).mean()
    return float(max(white, orange))
