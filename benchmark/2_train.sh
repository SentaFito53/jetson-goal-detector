#!/usr/bin/env bash
# Mac: start training all models on the lab PC. Progress opens in a terminal on the PC's desktop.
#   bash 2_train.sh [--epochs 100] [--seeds 0 1 2] [--only yolov5n yolo26n]
. "$(dirname "$0")/common.sh"
$SSH_PC $PC "DISPLAY=:1 bash $W/benchmark/start_benchmark.sh $*"
echo "Training runs on the lab PC. It is finished when the window shows BENCHMARK_PC_FINISHED."
