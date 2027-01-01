#!/usr/bin/env bash
# Build a TensorRT FP16 engine from an ONNX model ON THE JETSON (engines are device/version specific).
#   ./tools/build_engine.sh [model.onnx] [output.engine]
set -e
cd "$(dirname "$0")/.."
ONNX="${1:-models/yolov5n_s0.onnx}"
ENGINE="${2:-models/yolov5n_s0.fp16.engine}"
TRTEXEC=/usr/src/tensorrt/bin/trtexec

[ -f "$ONNX" ] || { echo "ONNX not found: $ONNX"; exit 1; }
[ -x "$TRTEXEC" ] || { echo "trtexec not found at $TRTEXEC (it ships with JetPack's TensorRT)"; exit 1; }

TRT_VER=$(python3 -c "import tensorrt;print(tensorrt.__version__)" 2>/dev/null || echo "8.2")
MAJOR=${TRT_VER%%.*}; REST=${TRT_VER#*.}; MINOR=${REST%%.*}
if [ "$MAJOR" -lt 8 ] || { [ "$MAJOR" -eq 8 ] && [ "$MINOR" -lt 4 ]; }; then
  MEM="--workspace=1024"          # TensorRT 8.2 (JetPack 4.6)
else
  MEM="--memPoolSize=workspace:1024"
fi

echo "TensorRT $TRT_VER — building $ENGINE from $ONNX (FP16). This takes a while..."
START=$(date +%s)
"$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" --fp16 $MEM 2>&1 | grep -E "Error|error|ERROR|Warning: .*(onnx|ONNX)|Throughput|GPU Compute Time|mean" || true
[ -f "$ENGINE" ] || { echo "Engine build FAILED. Run the trtexec command above without the grep to see the full log."; exit 1; }
echo "Done in $(( $(date +%s) - START )) s: $ENGINE ($(du -h "$ENGINE" | cut -f1))"
