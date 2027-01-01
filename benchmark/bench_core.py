"""Shared by the lab PC and the Jetson, so every model is prepared and decoded identically.
Needs only numpy and OpenCV; runs on Python 3.6 with OpenCV 3.2.

Every exported model has the same interface:
  input  "images"  1x3xHxW float32, RGB, 0..1
  output "boxes"   1xNx4 x1,y1,x2,y2 in input pixels
  output "scores"  1xN   ball score 0..1
"""
import cv2
import numpy as np

IOU_NMS = 0.6
SCORE_MIN = 0.001     # for mAP
SCORE_USE = 0.25      # for counting and for speed tests
MAX_DET = 100
# YOLO26 gives one box per ball by itself, all others need non-maximum suppression.
NMS_FREE = ("yolo26",)


def needs_nms(name):
    return not name.startswith(NMS_FREE)


def preprocess(bgr, w, h):
    """Resize keeping the aspect ratio (1280x720 fits 512x288 exactly), pad right and bottom."""
    ih, iw = bgr.shape[:2]
    s = min(float(w) / iw, float(h) / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if (nw, nh) != (w, h):
        img = cv2.copyMakeBorder(img, 0, h - nh, 0, w - nw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32)
    x *= 1.0 / 255
    return np.ascontiguousarray(x[None]), s


def nms(b, s, thr):
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    order, keep = s.argsort()[::-1], []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        iw = np.minimum(b[i, 2], b[rest, 2]) - np.maximum(b[i, 0], b[rest, 0])
        ih = np.minimum(b[i, 3], b[rest, 3]) - np.maximum(b[i, 1], b[rest, 1])
        inter = np.maximum(iw, 0) * np.maximum(ih, 0)
        order = rest[inter <= thr * (area[i] + area[rest] - inter)]
    return np.array(keep, dtype=int)


def postprocess(boxes, scores, scale, shape, use_nms, conf):
    boxes, scores = boxes.reshape(-1, 4), scores.reshape(-1)
    m = scores >= conf
    boxes, scores = boxes[m].astype(np.float64), scores[m].astype(np.float64)
    if len(scores) > 1000:
        top = scores.argsort()[::-1][:1000]
        boxes, scores = boxes[top], scores[top]
    k = nms(boxes, scores, IOU_NMS) if use_nms else scores.argsort()[::-1]
    boxes, scores = boxes[k[:MAX_DET]] / scale, scores[k[:MAX_DET]]
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, shape[1])
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, shape[0])
    return boxes, scores
