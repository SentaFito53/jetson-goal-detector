"""YOLO pre/post-processing. Works with YOLOv5 ([1,N,5+nc]), YOLOv8 ([1,4+nc,N]) and
end-to-end NMS outputs ([1,N,6] = x1,y1,x2,y2,conf,cls)."""

import cv2
import numpy as np


def letterbox(img, size, color=(114, 114, 114)):
    """Resize keeping aspect ratio and pad to size x size. Returns (img, ratio, (pad_x, pad_y))."""
    h, w = img.shape[:2]
    r = min(float(size) / h, float(size) / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) / 2.0, (size - nh) / 2.0
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def to_blob(img):
    """BGR uint8 HxWx3 -> float32 1x3xHxW, RGB, 0..1"""
    x = img[:, :, ::-1].transpose(2, 0, 1)
    x = np.ascontiguousarray(x, dtype=np.float32) * (1.0 / 255.0)
    return x[None]


def resize_into(img, w, h, out):
    """Fill out (1x3xHxW float32, RGB, 0..1) with the picture, padded right and bottom. Returns the ratio.

    This is how the benchmark models were trained and tested.
    """
    ih, iw = img.shape[:2]
    r = min(float(w) / iw, float(h) / ih)
    nw, nh = int(round(iw * r)), int(round(ih * r))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if (nw, nh) != (w, h):
        small = cv2.copyMakeBorder(small, 0, h - nh, 0, w - nw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    for k, channel in enumerate(cv2.split(small)[::-1]):
        cv2.multiply(channel, 1 / 255.0, out[0, k], dtype=cv2.CV_32F)
    return r


def detect_format(raw_shape, wanted="auto"):
    if wanted in ("v5", "v8", "nms"):
        return wanted
    shape = list(raw_shape)
    while len(shape) > 2 and shape[0] == 1:   # drop batch dims
        shape = shape[1:]
    if len(shape) != 2:
        raise ValueError("unexpected model output shape %s" % (raw_shape,))
    rows, cols = shape
    if cols in (6, 7) and rows <= 1000:
        return "nms"
    if rows < cols:          # channels-first, e.g. 84 x 8400
        return "v8"
    return "v5"              # e.g. 25200 x 85


def nms(xyxy, scores, thr):
    """Greedy non-maximum suppression, best score first. (cv2.dnn is missing in OpenCV 3.2.)"""
    x1, y1, x2, y2 = xyxy.T
    area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        w = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        h = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        inter = np.maximum(0, w) * np.maximum(0, h)
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[iou <= thr]
    return keep


def postprocess_boxes(boxes, scores, ratio, orig_shape, conf_thr, nms_thr, max_det=10):
    """For models with the outputs "boxes" (x1,y1,x2,y2 in input pixels) and "scores" (ball only)."""
    boxes, scores = boxes.reshape(-1, 4), scores.reshape(-1)
    keep = scores >= conf_thr
    if not np.any(keep):
        return []
    xyxy, scores = boxes[keep] / ratio, scores[keep]
    h, w = orig_shape[:2]
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w - 1)
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h - 1)
    return [tuple(float(v) for v in xyxy[i]) + (float(scores[i]),) for i in nms(xyxy, scores, float(nms_thr))[:max_det]]


def postprocess(raw, fmt, ratio, pad, orig_shape, ball_class, conf_thr, nms_thr, max_det=10):
    """Return a list of (x1, y1, x2, y2, conf) for the ball class in original image pixels."""
    out = np.asarray(raw, dtype=np.float32)
    while out.ndim > 2 and out.shape[0] == 1:
        out = out[0]
    if out.ndim != 2:
        return []

    if fmt == "nms":
        cls = out[:, 5].astype(np.int32)
        conf = out[:, 4]
        keep = (cls == ball_class) & (conf >= conf_thr)
        boxes = out[keep, :4]
        scores = conf[keep]
        xyxy = boxes.copy()
    else:
        if fmt == "v8":
            out = out.T
            nc = out.shape[1] - 4
            if ball_class >= nc:
                raise ValueError("ball_class_id %d but model has %d classes" % (ball_class, nc))
            conf = out[:, 4 + ball_class]
        else:
            nc = out.shape[1] - 5
            if ball_class >= nc:
                raise ValueError("ball_class_id %d but model has %d classes" % (ball_class, nc))
            conf = out[:, 4] * out[:, 5 + ball_class]
        keep = conf >= conf_thr
        if not np.any(keep):
            return []
        b = out[keep, :4]
        scores = conf[keep]
        xyxy = np.empty_like(b)
        xyxy[:, 0] = b[:, 0] - b[:, 2] / 2.0
        xyxy[:, 1] = b[:, 1] - b[:, 3] / 2.0
        xyxy[:, 2] = b[:, 0] + b[:, 2] / 2.0
        xyxy[:, 3] = b[:, 1] + b[:, 3] / 2.0

    if len(scores) == 0:
        return []

    # undo letterbox
    xyxy[:, [0, 2]] -= pad[0]
    xyxy[:, [1, 3]] -= pad[1]
    xyxy /= ratio
    h, w = orig_shape[:2]
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w - 1)
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h - 1)

    order = nms(xyxy, scores, float(nms_thr))[:max_det]
    return [(float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3]), float(scores[i]))
            for i in order]
