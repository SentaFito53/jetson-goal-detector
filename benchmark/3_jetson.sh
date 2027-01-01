#!/usr/bin/env bash
# Mac: copy the converted models and test images to the Jetson, time them there, and print the final table.
#   bash 3_jetson.sh [--precision fp16 fp32] [--only yolov5n_s0]
set -euo pipefail
. "$(dirname "$0")/common.sh"
caffeinate -ims -w $$ &   # keep this Mac awake until the script ends
D=$($SSH_PC $PC "cat $W/datasets/CURRENT"); T="$HERE/transfer/$D"; mkdir -p "$T/models" "$T/images" "$T/results"
echo "Dataset: $D"
rsync -a --delete -e "$SSH_PC" $PC:$W/exports/$D/ "$T/models/"
rsync -a --delete -e "$SSH_PC" $PC:$W/datasets/$D/images/test/ "$T/images/"
if $SSH_JETSON $JETSON 'kill -0 "$(cat goal-benchmark/bench.pid 2>/dev/null)" 2>/dev/null'; then echo "Jetson is busy, files not replaced."; else
rsync -a -e "$SSH_JETSON" "$HERE/bench_core.py" "$HERE/bench_jetson.py" $JETSON:goal-benchmark/
rsync -a --delete --include='*.onnx' --exclude='*' -e "$SSH_JETSON" "$T/models/" $JETSON:goal-benchmark/models/
rsync -a --delete -e "$SSH_JETSON" "$T/images/" $JETSON:goal-benchmark/images/
fi
# The benchmark keeps running on the Jetson if this connection drops. Run this script again to follow it.
$SSH_JETSON $JETSON "bash -s -- $*" <<'R'
cd ~/goal-benchmark
if [ -f bench.pid ] && kill -0 "$(cat bench.pid)" 2>/dev/null; then
  echo "A benchmark is already running, following it."
else
  setsid nohup python3 -u bench_jetson.py "$@" > bench.log 2>&1 < /dev/null &
  echo $! > bench.pid
fi
tail -n +1 -f bench.log --pid="$(cat bench.pid)"
R
rsync -a -e "$SSH_JETSON" $JETSON:goal-benchmark/results/ "$T/results/"
rsync -a -e "$SSH_PC" "$T/results/" $PC:$W/results/$D/
$SSH_PC $PC "cd $W/benchmark && ../.venv/bin/python evaluate.py --data $D 2>/dev/null"
rsync -a -e "$SSH_PC" $PC:$W/results/$D/summary.csv "$T/"
echo "Copy on this Mac: $T/summary.csv"
