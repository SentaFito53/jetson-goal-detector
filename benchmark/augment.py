"""Photometric image changes. The ball does not move, so boxes stay valid."""
import cv2
import numpy as np


def augment(img, rng):
    """Lighting, colour, blur and noise changes. The ball does not move, so its boxes stay valid."""
    H, W = img.shape[:2]
    x = img.astype(np.float32) / 255
    x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.5) * rng.uniform(0.5, 1.25)
    x *= rng.uniform(0.85, 1.15, 3)                                    # white balance
    grey = x.mean(2, keepdims=True)
    x = grey + (x - grey) * rng.uniform(0.3, 1.3)                      # saturation
    if rng.random() < 0.5:                                             # soft shadow band
        a, c = rng.uniform(0, np.pi), rng.uniform(-300, 300)
        yy, xx = np.mgrid[0:H, 0:W]
        d = np.abs((xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a) - c)
        x *= (1 - rng.uniform(0.2, 0.5) / (1 + np.exp((d - rng.uniform(60, 220)) / 15)))[..., None]
    if rng.random() < 0.5:                                             # motion blur
        k = int(rng.integers(5, 16))
        m = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        line = np.zeros((k, k), np.float32); line[k // 2] = 1
        line = cv2.warpAffine(line, m, (k, k))
        x = cv2.filter2D(x.astype(np.float32), -1, line / line.sum(), borderType=cv2.BORDER_REFLECT)
    x = x + rng.normal(0, rng.uniform(0, 0.04), x.shape)
    x = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", x, [1, int(rng.integers(40, 90))])[1], 1)


