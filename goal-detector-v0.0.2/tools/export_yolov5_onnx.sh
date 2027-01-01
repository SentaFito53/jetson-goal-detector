#!/usr/bin/env bash
# Run this on your LAPTOP / PC / Google Colab (not on the Jetson): it needs PyTorch.
# Exports a YOLOv5 model to ONNX in the format TensorRT 8.2 on the Jetson Nano can build.
#
#   ./export_yolov5_onnx.sh                 # COCO yolov5n (ball = class 32 "sports ball")
#   ./export_yolov5_onnx.sh my_best.pt 640  # your own trained YOLOv5 weights
#
# Then copy the .onnx to the Jetson:  scp yolov5n.onnx nano@<jetson-ip>:~/goal-detector-v0.0.1/models/
# (and if you use a custom model, set its ball class id in the web GUI → Settings).
set -e
WEIGHTS="${1:-yolov5n.pt}"
IMGSZ="${2:-640}"
WORK="${WORK:-$HOME/yolov5-export}"
# a local .pt file -> absolute path (yolov5n.pt etc. are downloaded automatically by export.py)
if [ -f "$WEIGHTS" ]; then WEIGHTS="$(cd "$(dirname "$WEIGHTS")" && pwd)/$(basename "$WEIGHTS")"; fi

mkdir -p "$WORK" && cd "$WORK"
if [ ! -d yolov5 ]; then git clone --depth 1 https://github.com/ultralytics/yolov5.git; fi
python3 -m venv venv
. venv/bin/activate
pip install -q --upgrade pip
pip install -q -r yolov5/requirements.txt onnx onnxsim

cd yolov5
# opset 12 + static 1x3xIMGSZxIMGSZ input works with TensorRT 8.2 (JetPack 4.6)
python export.py --weights "$WEIGHTS" --include onnx --imgsz "$IMGSZ" --opset 12 --simplify --batch-size 1
OUT="${WEIGHTS%.pt}.onnx"
[ -f "$OUT" ] || OUT="$(basename "${WEIGHTS%.pt}").onnx"
echo
echo "Exported: $WORK/yolov5/$OUT"
echo "Copy it to the Jetson into models/, then set model.onnx, model.engine and model.ball_class_id in config/config.json."
