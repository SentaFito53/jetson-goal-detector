#!/usr/bin/env python3
"""Lab PC: convert every trained model to ONNX with one common input and output (see bench_core.py).

  python export_all.py [--data name]
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def wrap(kind, run, weights, size):
    import torch
    from torch import nn

    class Yolo(nn.Module):                           # v8, 11 and 26
        def __init__(self):
            super().__init__()
            from ultralytics import YOLO
            m = YOLO(weights).model.float().eval(); h = m.model[-1]
            # YOLO26: use its one-to-one head (no NMS needed), without the top-k step that TensorRT 8.2 cannot run.
            # Ultralytics selects the other head by default, so this must be set before fuse() removes one of them.
            self.one2one = getattr(h, "one2one_cv2", None) is not None
            if self.one2one:
                h.end2end = True
            self.m = m.fuse(); h = self.m.model[-1]; h.export, h.xyxy = True, True
            h.postprocess = lambda y: y

        def forward(self, x):
            y = self.m(x)
            y = y if self.one2one else y.permute(0, 2, 1)
            return y[..., :4], y[..., 4]

    class Yolo5(nn.Module):
        def __init__(self):
            super().__init__(); sys.path.insert(0, str(ROOT / "repos/yolov5"))
            from models.experimental import attempt_load
            self.m = attempt_load(weights, device="cpu", inplace=False, fuse=True).eval(); self.m.model[-1].export = True

        def forward(self, x):
            y = self.m(x)[0]
            c, half = y[..., :2], y[..., 2:4] / 2
            return torch.cat((c - half, c + half), -1), y[..., 4] * y[..., 5]

    class Nano(nn.Module):
        def __init__(self):
            super().__init__(); sys.path.insert(0, str(ROOT / "repos/nanodet"))
            from nanodet.model.arch import build_model
            from nanodet.util import cfg, load_config
            load_config(cfg, str(run / "config.yml")); self.m = build_model(cfg.model).eval()
            sd = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"]
            sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
            miss = [k for k in self.m.load_state_dict(sd, strict=False).missing_keys if not k.startswith(("aux_", "head.distribution"))]
            assert not miss, miss
            w, h = size; pts = []
            for s in cfg.model.arch.head.strides:
                ys, xs = torch.meshgrid(torch.arange(-(-h // s)) * s, torch.arange(-(-w // s)) * s, indexing="ij")
                pts.append(torch.stack((xs.flatten(), ys.flatten(), torch.full((xs.numel(),), s)), -1))
            p = torch.cat(pts).float()[None]
            self.register_buffer("xy", p[..., :2]); self.register_buffer("stride", p[..., 2:])
            self.register_buffer("bins", torch.arange(8).float().view(1, 1, 1, 8))
            n = cfg.data.val.pipeline.normalize
            self.register_buffer("mean", torch.tensor(n[0]).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(n[1]).view(1, 3, 1, 1))

        def forward(self, x):
            x = (torch.cat((x[:, 2:3], x[:, 1:2], x[:, 0:1]), 1) * 255 - self.mean) / self.std
            y = self.m.head._forward_onnx(self.m.fpn(self.m.backbone(x)))
            d = (y[..., 1:].reshape(1, self.xy.shape[1], 4, 8).softmax(-1) * self.bins).sum(-1) * self.stride
            return torch.cat((self.xy - d[..., :2], self.xy + d[..., 2:]), -1), y[..., 0]

    class Ssd(nn.Module):
        def __init__(self):
            super().__init__(); from ssd_mobilenetv2 import build
            from torchvision.models.detection.image_list import ImageList
            self.m = build(size, False); self.m.load_state_dict(torch.load(weights, map_location="cpu")["state_dict"]); self.m.eval()
            x = torch.zeros(1, 3, size[1], size[0])
            with torch.no_grad():
                a = self.m.anchor_generator(ImageList(x, [(size[1], size[0])]), list(self.m.backbone(x).values()))[0]
            self.register_buffer("wh", (a[:, 2:] - a[:, :2])[None]); self.register_buffer("c", ((a[:, 2:] + a[:, :2]) / 2)[None])
            self.register_buffer("mean", torch.tensor(self.m.transform.image_mean).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(self.m.transform.image_std).view(1, 3, 1, 1))

        def forward(self, x):
            o = self.m.head(list(self.m.backbone((x - self.mean) / self.std).values())); r = o["bbox_regression"]
            c = r[..., :2] / 10 * self.wh + self.c
            half = torch.exp(torch.clamp(r[..., 2:] / 5, max=4.135)) * self.wh / 2
            return torch.cat((c - half, c + half), -1), o["cls_logits"].softmax(-1)[..., 1]

    return {"ultralytics": Yolo, "yolov5": Yolo5, "nanodet": Nano, "ssd": Ssd}[kind]()


def one(run, dst):
    import copy, numpy as np, onnx, onnxruntime as ort, onnxslim, thop, torch
    info = json.loads((run / "DONE.json").read_text()); w, h = info["input"]
    torch.manual_seed(0); x = torch.rand(1, 3, h, w)
    m = wrap(info["type"], run, info["weights"], (w, h)).eval()
    with torch.no_grad():
        m(x); want = [t.numpy() for t in m(x)]
        torch.onnx.export(m, x, str(dst), opset_version=12, input_names=["images"], output_names=["boxes", "scores"], do_constant_folding=True)
        onnx.save(onnxslim.slim(onnx.load(str(dst))), str(dst))
        macs = thop.profile(copy.deepcopy(m), (x,), verbose=False)[0]
    s = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    got = s.run(None, {"images": x.numpy()})
    diff = [float(np.abs(a - b).max()) for a, b in zip(want, got)]
    assert diff[0] < 0.5 and diff[1] < 0.01, f"ONNX differs from PyTorch: {diff}"
    params = sum(int(np.prod(i.dims)) for i in onnx.load(str(dst)).graph.initializer if i.data_type == 1)
    dst.with_suffix(".json").write_text(json.dumps(dict(input=f"{w}x{h}", params_M=round(params/1e6, 3), GFLOPs=round(macs*2/1e9, 2), epochs=info["epochs"], minutes=info["minutes"])))
    print(f"ok   {dst.name}: {params/1e6:.2f} M parameters, {macs*2/1e9:.2f} GFLOPs, {want[1].size} candidate boxes, "
          f"largest difference from PyTorch {diff[0]:.4f} px, {diff[1]:.6f} score")


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data"); a.add_argument("--one", nargs=2); a = a.parse_args()
    if a.one:
        return one(Path(a.one[0]), Path(a.one[1]))
    name = a.data or (ROOT / "datasets/CURRENT").read_text().strip()
    out = ROOT / "exports" / name; out.mkdir(parents=True, exist_ok=True); bad = 0
    env = dict(os.environ, PYTHONWARNINGS="ignore", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    runs = sorted(p.parent for p in (ROOT / "runs/bench" / name).glob("*/DONE.json"))
    for r in runs:
        py = ROOT / (".venv-nanodet" if json.loads((r / "DONE.json").read_text())["type"] == "nanodet" else ".venv") / "bin/python"
        p = subprocess.run([str(py), __file__, "--one", str(r), str(out / f"{r.name}.onnx")], env=env, capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("ok ")]
        print(line[0] if p.returncode == 0 and line else f"FAIL {r.name}\n{(p.stdout + p.stderr)[-1500:]}", flush=True); bad += p.returncode != 0
    print(f"{len(runs) - bad} of {len(runs)} models converted to {out}")
    sys.exit(bool(bad) or not runs)


if __name__ == "__main__":
    main()
