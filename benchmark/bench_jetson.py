#!/usr/bin/env python3
"""Jetson Nano: build a TensorRT engine from every ONNX model, measure speed and save predictions.

  python3 bench_jetson.py                    all models in models/, test images in images/
  python3 bench_jetson.py --precision fp32   also FP32
  python3 bench_jetson.py --live             every model on the live camera, one at a time (pictures in results/)
"""
import argparse, ctypes, glob, hashlib, json, os, signal, subprocess, sys, time
import cv2
import numpy as np
import tensorrt as trt
from bench_core import SCORE_MIN, SCORE_USE, needs_nms, postprocess, preprocess

HERE = os.path.dirname(os.path.abspath(__file__))
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
cuda = ctypes.CDLL("libcudart.so.10.2")


def ck(code):
    if code:
        raise RuntimeError("CUDA error %d" % code)


def mem_free():
    return int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) / 1024.0


def temp():
    t = [0]
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        if "GPU" in open(z + "/type").read():
            t.append(int(open(z + "/temp").read()) / 1000.0)
    return max(t)


class Model:
    def __init__(self, path):
        ck(cuda.cudaSetDevice(0))
        self.stream = ctypes.c_void_p(); ck(cuda.cudaStreamCreate(ctypes.byref(self.stream)))
        with open(path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(f.read())
        self.ctx, self.buf, self.host = self.engine.create_execution_context(), {}, {}
        for i in range(self.engine.num_bindings):
            n, shape = self.engine.get_binding_name(i), tuple(self.engine.get_binding_shape(i))
            assert self.engine.get_binding_dtype(i) == trt.float32, n
            size, d, h = int(np.prod(shape)) * 4, ctypes.c_void_p(), ctypes.c_void_p()
            ck(cuda.cudaMalloc(ctypes.byref(d), ctypes.c_size_t(size))); ck(cuda.cudaHostAlloc(ctypes.byref(h), ctypes.c_size_t(size), 0))
            self.buf[n] = d
            self.host[n] = np.frombuffer((ctypes.c_char * size).from_address(h.value), np.float32).reshape(shape)
        self.order = [self.buf[self.engine.get_binding_name(i)].value for i in range(self.engine.num_bindings)]
        self.h, self.w = self.host["images"].shape[2:]

    def copy(self, dst, src, size, kind):
        ck(cuda.cudaMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src), ctypes.c_size_t(size), kind, self.stream))

    def __call__(self, x):
        h = self.host["images"]; h[...] = x
        self.copy(self.buf["images"].value, h.ctypes.data, h.nbytes, 1)
        if not self.ctx.execute_async_v2(self.order, self.stream.value):
            raise RuntimeError("inference failed")
        for n in ("boxes", "scores"):
            self.copy(self.host[n].ctypes.data, self.buf[n].value, self.host[n].nbytes, 2)
        ck(cuda.cudaStreamSynchronize(self.stream))
        return self.host["boxes"], self.host["scores"]


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def build(onnx, precision):
    out = os.path.join(HERE, "engines", os.path.basename(onnx)[:-5] + "." + precision + ".engine")
    if os.path.exists(out) and os.path.exists(out + ".md5") and open(out + ".md5").read().strip() == md5(onnx):
        return out                                   # built from exactly this model
    print("  building the TensorRT engine, this takes a few minutes ...", flush=True)
    t = time.time(); tmp = out + ".part"
    cmd = [TRTEXEC, "--onnx=" + onnx, "--saveEngine=" + tmp, "--buildOnly"] + (["--fp16"] if precision == "fp16" else [])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    log = p.communicate()[0]
    with open(out + ".log", "w") as f:
        f.write(log)
    if p.returncode or not os.path.exists(tmp):
        raise RuntimeError("engine build failed, see " + out + ".log\n" + "\n".join([l for l in log.splitlines() if "rror" in l][:5]))
    os.rename(tmp, out)
    with open(out + ".md5", "w") as f:
        f.write(md5(onnx))
    print("  built in %.0f s" % (time.time() - t), flush=True)
    return out


def bench(onnx, precision, split, frames):
    name = os.path.basename(onnx)[:-5]
    print("%s %s" % (name, precision.upper()), flush=True)
    engine = build(onnx, precision)
    files = sorted(glob.glob(os.path.join(HERE, "images", "*.jpg")))
    if not files:
        sys.exit("No images in " + os.path.join(HERE, "images"))
    before = mem_free(); model = Model(engine); use = needs_nms(name)
    preds = {}
    for f in files:                                  # accuracy pass, every test image once
        img = cv2.imread(f); x, s = preprocess(img, model.w, model.h); b, c = model(x)
        b, c = postprocess(b, c, s, img.shape, use, SCORE_MIN)
        preds[os.path.basename(f)] = [[round(float(v), 3) for v in bb] + [round(float(cc), 5)] for bb, cc in zip(b, c)]
    imgs = [cv2.imread(f) for f in files[::max(1, len(files) // 20)][:20]]
    t = np.zeros((frames, 4))
    for i in range(-50, frames):                     # speed pass, 50 warm-up frames not counted
        img = imgs[i % len(imgs)]
        t0 = time.time(); x, s = preprocess(img, model.w, model.h)
        t1 = time.time(); b, c = model(x)
        t2 = time.time(); postprocess(b, c, s, img.shape, use, SCORE_USE)
        t3 = time.time()
        if i >= 0:
            t[i] = t1 - t0, t2 - t1, t3 - t2, t3 - t0
    t *= 1000; mean = t.mean(0)
    speed = dict(pre_ms=round(mean[0], 2), infer_ms=round(mean[1], 2), post_ms=round(mean[2], 2), total_ms=round(mean[3], 2),
                 total_p95_ms=round(float(np.percentile(t[:, 3], 95)), 2), fps=round(1000 / mean[3], 1), ram_MB=int(before - mem_free()),
                 gpu_temp_C=round(temp(), 1), engine_MB=round(os.path.getsize(engine) / 1e6, 1))
    with open(os.path.join(HERE, "results", "%s.%s.json" % (name, precision)), "w") as f:
        json.dump(dict(model=name, onnx_md5=md5(onnx), precision=precision, split=split, frames=frames, speed=speed, predictions=preds), f)
    print("  %.1f ms per frame = %.1f FPS (prepare %.1f, network %.1f, boxes %.1f)" % (mean[3], 1000 / mean[3], mean[0], mean[1], mean[2]), flush=True)


def live(name, precision, seconds, camera):
    """One model on the live camera: real speed including the camera, and how steadily it sees a ball."""
    model = Model(build(os.path.join(HERE, "models", name + ".onnx"), precision)); use = needs_nms(name)
    cap = cv2.VideoCapture(camera + cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
    ok, img = cap.read()
    if not ok:
        raise RuntimeError("The camera gives no picture. Is another program using it?")
    for i in range(45):                              # let the exposure settle and the network warm up
        ok, f = cap.read()
        if ok:
            img = f; model(preprocess(img, model.w, model.h)[0])
    counts, best, busy, start = [], [], [], time.time()
    while time.time() - start < seconds:
        ok, f = cap.read()
        if not ok:
            continue
        img = f; t = time.time(); x, s = preprocess(img, model.w, model.h); b, c = model(x)
        b, c = postprocess(b, c, s, img.shape, use, SCORE_USE); busy.append(1000 * (time.time() - t))
        counts.append(len(c)); best.append(float(c.max()) if len(c) else 0.0)
    took = time.time() - start; cap.release()
    if not counts:
        raise RuntimeError("The camera stopped giving pictures.")
    cv2.imwrite(os.path.join(HERE, "results", "live_raw.jpg"), img)
    for bb, cc in zip(b.astype(int), c):
        cv2.rectangle(img, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 255, 0), 2)
        cv2.putText(img, "%.2f" % cc, (int(bb[0]), max(20, int(bb[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(HERE, "results", "live_%s.jpg" % name), img)
    r = dict(model=name, precision=precision, frame="%dx%d" % (img.shape[1], img.shape[0]), frames=len(counts), fps=round(len(counts) / took, 1),
             work_ms=round(float(np.mean(busy)), 1), seen_percent=round(100.0 * np.mean(np.array(counts) > 0), 1),
             median_boxes=int(np.median(counts)), max_boxes=max(counts), mean_best_score=round(float(np.mean(best)), 3),
             last_boxes=[[int(v) for v in bb] + [round(float(cc), 3)] for bb, cc in list(zip(b, c))[:10]])
    with open(os.path.join(HERE, "results", "live_%s.json" % name), "w") as f:
        json.dump(r, f)
    print("LIVE %-20s %5.1f FPS with camera, %5.1f ms work per frame, detection in %5.1f%% of %d frames, boxes per frame %d (max %d), mean best score %.2f"
          % (name, r["fps"], r["work_ms"], r["seen_percent"], r["frames"], r["median_boxes"], r["max_boxes"], r["mean_best_score"]), flush=True)


def restore(saved):
    if os.path.exists(saved) and subprocess.call(["sudo", "-n", "jetson_clocks", "--restore", saved]) == 0:
        os.remove(saved)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--precision", nargs="+", default=["fp16"], choices=["fp16", "fp32"]); a.add_argument("--only", nargs="*")
    a.add_argument("--split", default="test"); a.add_argument("--frames", type=int, default=300)
    a.add_argument("--live", action="store_true"); a.add_argument("--seconds", type=float, default=15); a.add_argument("--camera", type=int, default=0)
    a.add_argument("--no-clocks", action="store_true"); a = a.parse_args()
    for d in ("models", "engines", "images", "results"):
        if not os.path.isdir(os.path.join(HERE, d)):
            os.makedirs(os.path.join(HERE, d))
    saved = os.path.join(HERE, "clocks.saved"); locked = False
    if not a.no_clocks:                              # full, fixed clock speed, restored at the end
        signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
        restore(saved)                               # left over when an earlier run was cut off
        locked = subprocess.call(["sudo", "-n", "jetson_clocks", "--store", saved]) == 0 and subprocess.call(["sudo", "-n", "jetson_clocks"]) == 0
        print("Clock speed fixed at maximum" if locked else "WARNING: clock speed not fixed, results will vary")
    bad = []
    try:
        models = [m for m in sorted(glob.glob(os.path.join(HERE, "models", "*.onnx"))) if not a.only or os.path.basename(m)[:-5] in a.only]
        for m in models:
            for p in a.precision:
                # one process per model, so memory of the last one is really free
                job = "live(%r, %r, %r, %r)" % (os.path.basename(m)[:-5], p, a.seconds, a.camera) if a.live else "bench(%r, %r, %r, %d)" % (m, p, a.split, a.frames)
                cmd = [sys.executable, "-c", "import sys; sys.path.insert(0, %r); import bench_jetson as b; b.%s" % (HERE, job)]
                if subprocess.call(cmd, cwd=HERE):
                    bad.append(os.path.basename(m) + " " + p)
        print(("LIVE TEST" if a.live else "JETSON BENCHMARK") + " FINISHED: %d of %d ok%s" % (len(models) * len(a.precision) - len(bad), len(models) * len(a.precision), ", failed: " + ", ".join(bad) if bad else ""))
    finally:
        if locked:
            restore(saved)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
