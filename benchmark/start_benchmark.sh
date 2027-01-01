#!/usr/bin/env bash
# Lab PC: train all models, then convert them and measure accuracy. Live progress opens in a desktop terminal.
# Closing that window does not stop the training. Options are passed to train_all.py, for example --epochs 100 --seeds 0 1 2
cd "$HOME/goal-detector-training" || exit 1
if { [ -f .bench.pid ] && kill -0 "$(cat .bench.pid)" 2>/dev/null; }; then
  echo "The benchmark training is already running."
else
  . .venv/bin/activate
  : > bench.log
  ARGS="$*" setsid nohup script -qefc 'stty cols 130; cd benchmark; python -u train_all.py $ARGS; python -u export_all.py && python -u evaluate.py; echo BENCHMARK_PC_FINISHED' /dev/null > bench.log 2>&1 < /dev/null &
  echo $! > .bench.pid
fi
export DISPLAY="${DISPLAY:-:1}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
gnome-terminal --title="Benchmark training" --geometry=135x35 -- bash -c "tail -n +1 -f bench.log" || echo "No desktop window could be opened. Progress is in ~/goal-detector-training/bench.log"
