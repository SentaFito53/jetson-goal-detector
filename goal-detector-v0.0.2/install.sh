#!/usr/bin/env bash
# Goal Detector v0.0.2 — one-time setup on the Jetson Nano (JetPack 4.6.x).
#
#   ./install.sh              check the system, build the TensorRT engine if an ONNX model is present
#   ./install.sh --service    ...and install + start the systemd service (starts on every boot)
#
# No pip packages and no internet are needed: it only uses python3, numpy, OpenCV and TensorRT
# that come with JetPack.
set -u
cd "$(dirname "$0")"
DIR="$(pwd)"
WANT_SERVICE=0
for a in "$@"; do [ "$a" = "--service" ] && WANT_SERVICE=1; done

ok()   { echo -e "  \e[32m✔\e[0m $*"; }
warn() { echo -e "  \e[33m!\e[0m $*"; }
bad()  { echo -e "  \e[31m✘\e[0m $*"; }

echo "== Goal Detector v$(cat VERSION) setup =="
echo
echo "Device : $(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo unknown)"
echo "L4T    : $(head -n1 /etc/nv_tegra_release 2>/dev/null | cut -d, -f1-2 || echo 'not a Jetson?')"
echo

echo "[1/5] Python modules"
export OPENBLAS_CORETYPE=ARMV8
MISSING=0
for mod in numpy cv2 tensorrt; do
  if python3 -c "import $mod" 2>/dev/null; then
    ver=$(python3 -c "import $mod; print(getattr($mod,'__version__','?'))" 2>/dev/null)
    ok "$mod $ver"
  else
    if [ "$mod" = "tensorrt" ]; then
      warn "tensorrt not importable — the slow OpenCV CPU fallback needs OpenCV 4 (better: install JetPack's python3-libnvinfer)"
    else
      bad "$mod missing"; MISSING=1
    fi
  fi
done
if [ $MISSING -eq 1 ]; then
  echo "    Install with:  sudo apt-get update && sudo apt-get install -y python3-numpy python3-opencv"
  exit 1
fi

echo "[2/5] Camera"
if ls /dev/video* >/dev/null 2>&1; then
  ok "found: $(ls /dev/video* | tr '\n' ' ')"
else
  warn "no /dev/video* found — plug in the USB camera (you can still test with a video file)"
fi
if ! id -nG "$USER" | grep -qw video; then
  warn "adding $USER to the 'video' group (log out and in again for it to apply)"
  sudo usermod -aG video "$USER" || true
else
  ok "$USER is in the video group"
fi

echo "[3/5] Memory"
SWAP_MB=$(awk '/SwapTotal/ {print int($2/1024)}' /proc/meminfo)
MEM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
ok "RAM ${MEM_MB} MB, swap ${SWAP_MB} MB"
if [ "$MEM_MB" -lt 3000 ] && [ "$SWAP_MB" -lt 3000 ]; then
  warn "Building the TensorRT engine on a 2 GB Nano needs swap. Recommended (one time):"
  echo "      sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile"
  echo "      echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab"
fi

echo "[4/5] Model"
mkdir -p data/events
ONNX=$(python3 -c "import json;print(json.load(open('config/config.json'))['model']['onnx'])")
ENGINE=$(python3 -c "import json;print(json.load(open('config/config.json'))['model']['engine'])")
if [ -f "$ENGINE" ]; then
  ok "TensorRT engine ready: $ENGINE"
elif [ -f "$ONNX" ]; then
  warn "engine not built yet — building from $ONNX (10–25 minutes on a Nano, keep it powered)"
  ./tools/build_engine.sh "$ONNX" "$ENGINE" || warn "engine build failed — see the messages above"
else
  warn "no model found at $ONNX"
  echo "      Export one on your laptop with tools/export_yolov5_onnx.sh and copy it to models/,"
  echo "      then run ./install.sh again. Until then the app shows the camera but counts no goals."
fi

echo "[5/5] Service"
if [ $WANT_SERVICE -eq 1 ]; then
  sed -e "s#__USER__#$USER#g" -e "s#__DIR__#$DIR#g" systemd/goal-detector.service | \
    sudo tee /etc/systemd/system/goal-detector.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable --now goal-detector.service
  ok "service installed and started (sudo systemctl status goal-detector)"
else
  ok "skipped (run ./install.sh --service to start automatically on boot)"
fi

PORT=$(python3 -c "import json;print(json.load(open('config/config.json'))['web']['port'])")
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
echo
echo "Done. Start it with ./run.sh (or the service), then open  http://${IP:-<jetson-ip>}:${PORT}/  in a browser."
