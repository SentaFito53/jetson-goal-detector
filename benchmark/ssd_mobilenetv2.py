"""SSDLite with a MobileNetV2 backbone, built from torchvision parts. Trains with: python ssd_mobilenetv2.py --help"""
import argparse, random, sys, time
from functools import partial
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from torchvision.models.detection import _utils as U
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.ssdlite import SSDLiteHead, _mobilenet_extractor


def build(size, pretrained):
    """size = (width, height)"""
    norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
    net = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None)
    for block in net.features:                       # torchvision's SSDLite code expects the V3 attribute name
        if hasattr(block, "conv"):
            object.__setattr__(block, "block", block.conv)
    backbone = _mobilenet_extractor(net, 6, norm)
    anchors = DefaultBoxGenerator([[2, 3]] * 6, min_ratio=0.1, max_ratio=0.9)
    channels = U.retrieve_out_channels(backbone, size)
    head = SSDLiteHead(channels, anchors.num_anchors_per_location(), 2, norm)
    return SSD(backbone, anchors, size, 2, head=head, score_thresh=0.001, nms_thresh=0.6, detections_per_img=100,
               topk_candidates=300, image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])


class Balls(torch.utils.data.Dataset):
    def __init__(self, folder, split, size):
        self.imgs = sorted((Path(folder) / "images" / split).glob("*.jpg")); self.size = size; self.folder = Path(folder); self.split = split

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        p, (w, h) = self.imgs[i], self.size
        img = cv2.resize(cv2.imread(str(p)), (w, h))
        t = (self.folder / "labels" / self.split / (p.stem + ".txt")).read_text().split()
        r = np.array(t, np.float32).reshape(-1, 5)[:, 1:]
        b = np.stack([(r[:, 0]-r[:, 2]/2)*w, (r[:, 1]-r[:, 3]/2)*h, (r[:, 0]+r[:, 2]/2)*w, (r[:, 1]+r[:, 3]/2)*h], 1)
        s = random.uniform(0.6, 1.5)                 # scale, shift and flip, as the YOLO trainers do
        m = np.float32([[s, 0, w*(1-s)/2 + random.uniform(-.15, .15)*w], [0, s, h*(1-s)/2 + random.uniform(-.15, .15)*h]])
        img = cv2.warpAffine(img, m, (w, h), borderValue=(114, 114, 114))
        old = (b[:, 2]-b[:, 0]) * (b[:, 3]-b[:, 1]) * s * s
        b = b * s + np.float32([m[0, 2], m[1, 2]] * 2)
        b[:, 0::2] = b[:, 0::2].clip(0, w); b[:, 1::2] = b[:, 1::2].clip(0, h)
        bw, bh = b[:, 2]-b[:, 0], b[:, 3]-b[:, 1]
        b = b[(bw > 2) & (bh > 2) & (bw * bh > 0.1 * old)]
        if random.random() < 0.5:
            img = img[:, ::-1]; b = np.stack([w-b[:, 2], b[:, 1], w-b[:, 0], b[:, 3]], 1)
        x = torch.from_numpy(img[:, :, ::-1].transpose(2, 0, 1).copy()).float() / 255
        return x, dict(boxes=torch.from_numpy(b.copy()).float().reshape(-1, 4), labels=torch.ones(len(b), dtype=torch.int64))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True); a.add_argument("--out", required=True)
    a.add_argument("--width", type=int); a.add_argument("--height", type=int)
    a.add_argument("--epochs", type=int); a.add_argument("--batch", type=int); a.add_argument("--seed", type=int)
    a = a.parse_args()
    from evaluate import coco_map, run_torch
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    size, out = (a.width, a.height), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = build(size, True).cuda()
    dl = torch.utils.data.DataLoader(Balls(a.data, "train", size), a.batch, shuffle=True, num_workers=6, drop_last=True,
                                     pin_memory=True, persistent_workers=True, collate_fn=lambda b: tuple(zip(*b)),
                                     worker_init_fn=lambda i: (random.seed(a.seed*100+i), cv2.setNumThreads(1)))
    opt = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9, weight_decay=4e-5, nesterov=True)
    steps, warm = a.epochs * len(dl), min(300, len(dl) * 3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s+1)/warm if s < warm else 0.5*(1+np.cos(np.pi*(s-warm)/max(1, steps-warm)))+0.005)
    scaler, best = torch.amp.GradScaler("cuda"), -1.0
    for ep in range(1, a.epochs + 1):
        model.train(); t0, tot = time.time(), 0.0
        for n, (x, y) in enumerate(dl, 1):
            x = [i.cuda(non_blocking=True) for i in x]; y = [{k: v.cuda() for k, v in d.items()} for d in y]
            with torch.autocast("cuda"):
                loss = sum(model(x, y).values())
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
            print(f"\rEpoch {ep}/{a.epochs}  step {n}/{len(dl)}  loss {tot/n:.3f}  {time.time()-t0:.0f}s ", end="", flush=True)
        msg = ""
        if ep % 5 == 0 or ep == a.epochs:
            m = coco_map(a.data, "val", run_torch(model, a.data, "val", size))
            msg = f" val mAP50 {m['mAP50']:.3f} mAP50-95 {m['mAP50-95']:.3f}"
            if m["mAP50-95"] > best:
                best = m["mAP50-95"]; torch.save(dict(state_dict=model.state_dict(), size=size, epoch=ep), out / "best.pt")
        print(msg)
    print("best val mAP50-95", round(best, 4))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent)); main()
