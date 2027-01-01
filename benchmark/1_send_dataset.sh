#!/usr/bin/env bash
# Mac: send labeled exports to the lab PC and build the benchmark dataset there.
#   bash 1_send_dataset.sh NAME --train EXPORT_FOLDER [MORE...] --test EXPORT_FOLDER
set -euo pipefail
. "$(dirname "$0")/common.sh"
[ $# -ge 3 ] || { sed -n 2,3p "$0"; exit 1; }
NAME=$1; shift
[[ $NAME =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Use only letters, numbers, - and _ in the name."; exit 1; }
rsync -a --exclude __pycache__ --exclude transfer -e "$SSH_PC" "$HERE/" $PC:$W/benchmark/
ARGS=(); n=0
for a in "$@"; do
  case $a in
    --*) ARGS+=("$a") ;;
    *) [ -d "$a/images" ] && [ -d "$a/labels" ] || { echo "$a must contain images/ and labels/ (Label Studio export 'YOLO with Images', unzipped)."; exit 1; }
       n=$((n+1)); echo "Sending $a ..."
       $SSH_PC $PC "mkdir -p $W/incoming/$NAME/$n"
       rsync -a -e "$SSH_PC" "$a/images" "$a/labels" $PC:$W/incoming/$NAME/$n/
       ARGS+=("../incoming/$NAME/$n") ;;
  esac
done
$SSH_PC $PC "cd $W/benchmark && ../.venv/bin/python make_dataset.py --name $NAME ${ARGS[*]}"
