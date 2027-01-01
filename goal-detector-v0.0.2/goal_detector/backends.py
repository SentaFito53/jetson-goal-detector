"""Detector backends.

- TensorRTBackend : fast path on Jetson (engine built on the device with tools/build_engine.sh).
                    Uses libcudart through ctypes, so pycuda is NOT needed.
- OpenCVBackend   : runs the .onnx with cv2.dnn on the CPU. Slow on a Nano, but useful as a fallback
                    and for testing on a laptop.
- MockBackend     : no model at all; finds a white ball by colour. Only for testing the pipeline/GUI,
                    and only used when it is chosen explicitly, never as a fallback.
"""

import ctypes
import ctypes.util
import logging
import os
import time

import cv2
import numpy as np

from . import yolo

log = logging.getLogger("detector")


class BackendError(Exception):
    pass


# --------------------------------------------------------------------------- CUDA via ctypes
class _Cuda(object):
    H2D, D2H = 1, 2

    def __init__(self):
        cands = [ctypes.util.find_library("cudart"), "libcudart.so",
                 "/usr/local/cuda/lib64/libcudart.so", "/usr/local/cuda-10.2/lib64/libcudart.so.10.2"]
        self.lib = None
        for c in cands:
            if not c:
                continue
            try:
                self.lib = ctypes.CDLL(c)
                break
            except OSError:
                continue
        if self.lib is None:
            raise BackendError("libcudart not found (is CUDA installed? JetPack includes it)")

    def _check(self, err, what):
        if err != 0:
            raise BackendError("%s failed with CUDA error %d" % (what, err))

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cudaMalloc")
        return p.value

    def free(self, ptr):
        if ptr:
            self.lib.cudaFree(ctypes.c_void_p(ptr))

    def htod(self, dptr, arr):
        self._check(self.lib.cudaMemcpy(ctypes.c_void_p(dptr), arr.ctypes.data_as(ctypes.c_void_p),
                                        ctypes.c_size_t(arr.nbytes), ctypes.c_int(self.H2D)), "cudaMemcpy H2D")

    def dtoh(self, arr, dptr):
        self._check(self.lib.cudaMemcpy(arr.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(dptr),
                                        ctypes.c_size_t(arr.nbytes), ctypes.c_int(self.D2H)), "cudaMemcpy D2H")

    def sync(self):
        self._check(self.lib.cudaDeviceSynchronize(), "cudaDeviceSynchronize")


# --------------------------------------------------------------------------- TensorRT
class TensorRTBackend(object):
    name = "TensorRT"

    def __init__(self, engine_path):
        try:
            import tensorrt as trt
        except ImportError:
            raise BackendError("python3 'tensorrt' module not found")
        if not os.path.exists(engine_path):
            raise BackendError("engine not found: %s (run tools/build_engine.sh)" % engine_path)
        self.trt = trt
        self.cuda = _Cuda()
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise BackendError("could not load engine — it must be built on this device with this TensorRT version")
        self.context = self.engine.create_execution_context()
        self.legacy = hasattr(self.engine, "num_bindings")
        self.inputs, self.outputs, self.bindings = [], [], []
        self._setup()
        self.input_shape = tuple(self.inputs[0]["shape"])
        self.output_shape = tuple(self.outputs[0]["shape"])
        self.has_boxes = {"boxes", "scores"} <= {o["name"] for o in self.outputs}
        log.info("TensorRT %s engine loaded: input %s, output %s", trt.__version__, self.input_shape, self.output_shape)

    def _setup(self):
        trt = self.trt
        e = self.engine
        if self.legacy:
            n = e.num_bindings
            for i in range(n):
                shape = list(e.get_binding_shape(i))
                is_in = e.binding_is_input(i)
                if is_in and -1 in shape:
                    shape = [1, 3, 640, 640]
                    self.context.set_binding_shape(i, tuple(shape))
                if not is_in and -1 in shape:
                    shape = list(self.context.get_binding_shape(i))
                self._alloc(e.get_binding_name(i), shape, trt.nptype(e.get_binding_dtype(i)), is_in)
        else:  # TensorRT 10+ (e.g. Orin, newer JetPack)
            for i in range(e.num_io_tensors):
                name = e.get_tensor_name(i)
                is_in = e.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                shape = list(e.get_tensor_shape(name))
                if is_in and -1 in shape:
                    shape = [1, 3, 640, 640]
                    self.context.set_input_shape(name, tuple(shape))
                if not is_in and -1 in shape:
                    shape = list(self.context.get_tensor_shape(name))
                self._alloc(name, shape, trt.nptype(e.get_tensor_dtype(name)), is_in)

    def _alloc(self, name, shape, dtype, is_in):
        host = np.empty(int(np.prod(shape)), dtype=dtype)
        dptr = self.cuda.malloc(host.nbytes)
        item = {"name": name, "shape": shape, "host": host, "dptr": dptr}
        (self.inputs if is_in else self.outputs).append(item)
        self.bindings.append(dptr)
        if not self.legacy:
            self.context.set_tensor_address(name, dptr)

    def infer(self, blob):
        inp = self.inputs[0]
        x = np.ascontiguousarray(blob.reshape(-1), dtype=inp["host"].dtype)
        self.cuda.htod(inp["dptr"], x)
        if self.legacy:
            if not self.context.execute_v2(self.bindings):
                raise BackendError("TensorRT execution failed")
        else:
            if not self.context.execute_async_v3(0):
                raise BackendError("TensorRT execution failed")
            self.cuda.sync()
        for out in self.outputs:
            self.cuda.dtoh(out["host"], out["dptr"])
        named = {o["name"]: o["host"].reshape(o["shape"]) for o in self.outputs}
        return (named["boxes"], named["scores"]) if self.has_boxes else named[self.outputs[0]["name"]]

    def close(self):
        for item in self.inputs + self.outputs:
            self.cuda.free(item["dptr"])


# --------------------------------------------------------------------------- OpenCV DNN
class OpenCVBackend(object):
    name = "OpenCV DNN (CPU)"

    def __init__(self, onnx_path, input_size):
        if not os.path.exists(onnx_path):
            raise BackendError("ONNX model not found: %s" % onnx_path)
        if not hasattr(getattr(cv2, "dnn", None), "readNetFromONNX"):
            raise BackendError("OpenCV %s cannot run ONNX models" % cv2.__version__)
        try:
            self.net = cv2.dnn.readNetFromONNX(onnx_path)
        except cv2.error as e:
            raise BackendError("OpenCV could not read the ONNX model: %s" % str(e).strip().splitlines()[-1])
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                self.name = "OpenCV DNN (CUDA)"
        except Exception:
            pass
        self.has_boxes = {"boxes", "scores"} <= set(self.net.getUnconnectedOutLayersNames())
        self.input_shape = (1, 3, 288, 512) if self.has_boxes else (1, 3, input_size, input_size)
        self.output_shape = None

    def infer(self, blob):
        self.net.setInput(blob)
        if self.has_boxes:
            return tuple(self.net.forward(["boxes", "scores"]))
        out = self.net.forward()
        self.output_shape = out.shape
        return out

    def close(self):
        pass


# --------------------------------------------------------------------------- Mock (no model)
class MockBackend(object):
    """Finds the brightest round white blob. Lets you test camera, calibration and GUI without a model."""
    name = "Mock (white-ball colour finder, NO model)"
    direct = True
    is_mock = True

    def __init__(self, input_size):
        self.input_shape = (1, 3, input_size, input_size)
        self.output_shape = None

    def detect(self, frame, conf_thr):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, 200), (180, 50, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        res = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = res[0] if len(res) == 2 else res[1]
        best = None
        for c in contours:
            area = cv2.contourArea(c)
            if area < 30:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not (0.6 < w / float(h) < 1.6):
                continue
            fill = area / float(w * h)
            if fill < 0.55:
                continue
            score = min(0.99, 0.5 + fill * 0.5)
            if best is None or area > best[1]:
                best = ((float(x), float(y), float(x + w), float(y + h), score), area)
        return [best[0]] if best and best[0][4] >= conf_thr else []

    def close(self):
        pass


# --------------------------------------------------------------------------- Detector facade
class Detector(object):
    def __init__(self, store):
        cfg = store.get()
        m = cfg["model"]
        self.store = store
        self.warnings = []
        self.backend = self._create(m, store)
        self.model_file = getattr(self, "_model_file", "")
        self.input_size = int(self.backend.input_shape[-1])
        self.fmt = None
        self.last_ms = 0.0
        self.avg_ms = 0.0

    def _create(self, m, store):
        choice = m.get("backend", "auto")
        engine = store.abspath(m["engine"])
        onnx = store.abspath(m["onnx"])
        size = int(m.get("input_size", 640))
        errors = []

        if choice in ("auto", "tensorrt"):
            try:
                b = TensorRTBackend(engine)
                self._model_file = engine
                return b
            except BackendError as e:
                errors.append(str(e))
                if choice == "tensorrt":
                    self.warnings.append("TensorRT failed: %s" % e)
                    log.error("TensorRT failed: %s", e)
        if choice in ("auto", "opencv", "tensorrt"):
            try:
                b = OpenCVBackend(onnx, size)
                self._model_file = onnx
                if choice != "opencv":
                    self.warnings.append("TensorRT engine not used (%s). Running the ONNX model on the CPU "
                                         "with OpenCV — this is slow. Build the engine with tools/build_engine.sh."
                                         % errors[0])
                return b
            except BackendError as e:
                errors.append(str(e))
        if choice != "mock":
            raise BackendError("no ball model could be loaded (%s)" % "; ".join(errors))
        self._model_file = ""
        self.warnings.append("Mock backend selected — results are not real. "
                             "Monitoring does not start by itself in this mode.")
        for w in self.warnings:
            log.warning(w)
        return MockBackend(size)

    def detect(self, frame):
        m = self.store.get()["model"]
        t0 = time.time()
        if getattr(self.backend, "direct", False):
            dets = self.backend.detect(frame, float(m["conf_threshold"]))
        elif getattr(self.backend, "has_boxes", False):
            if self.fmt is None:
                self.fmt = "boxes"
                self.blob = np.empty(self.backend.input_shape, np.float32)
            h, w = self.blob.shape[2:]
            r = yolo.resize_into(frame, w, h, self.blob)
            boxes, scores = self.backend.infer(self.blob)
            dets = yolo.postprocess_boxes(boxes, scores, r, frame.shape, float(m["conf_threshold"]), float(m["nms_threshold"]))
        else:
            img, r, pad = yolo.letterbox(frame, self.input_size)
            raw = self.backend.infer(yolo.to_blob(img))
            if self.fmt is None:
                self.fmt = yolo.detect_format(raw.shape, m.get("output_format", "auto"))
                log.info("model output %s -> format %s", tuple(raw.shape), self.fmt)
            dets = yolo.postprocess(raw, self.fmt, r, pad, frame.shape, int(m["ball_class_id"]),
                                    float(m["conf_threshold"]), float(m["nms_threshold"]))
        self.last_ms = (time.time() - t0) * 1000.0
        self.avg_ms = self.last_ms if self.avg_ms == 0 else self.avg_ms * 0.9 + self.last_ms * 0.1
        return dets

    @property
    def is_mock(self):
        return getattr(self.backend, "is_mock", False)

    def info(self):
        return {
            "backend": self.backend.name,
            "model_file": os.path.basename(self.model_file) if self.model_file else "—",
            "input_size": self.input_size,
            "output_format": self.fmt or "—",
            "warnings": list(self.warnings),
        }

    def close(self):
        self.backend.close()
