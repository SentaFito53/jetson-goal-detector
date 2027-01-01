#!/usr/bin/env bash
# Run the goal detector in the foreground. Ctrl+C to stop.
# Extra arguments are passed on, e.g.:  ./run.sh --source data/demo.mp4 --backend mock
cd "$(dirname "$0")" || exit 1

# avoids "Illegal instruction" from numpy/OpenBLAS on some Jetson images
export OPENBLAS_CORETYPE=ARMV8
export PYTHONUNBUFFERED=1

while true; do
  python3 -m goal_detector --config config/config.json "$@"
  code=$?
  if [ "$code" -eq 3 ]; then
    echo "[run.sh] restart requested from the web GUI — restarting in 1 s"
    sleep 1
    continue
  fi
  exit $code
done
