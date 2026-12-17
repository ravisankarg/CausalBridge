#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
p="$PWD/../CGQP/.venv/bin/python"
out="$PWD/local-runs/shared-01"
umask 077
mkdir -p "$out"
test ! -e "$out/complete.json" || { echo "Screen already complete"; exit 0; }
exec systemd-run --user --unit=causalbridge-alm --collect --working-directory="$PWD" \
   -p StandardOutput=append:"$out/train.log" -p StandardError=inherit \
   -p Environment=HF_HUB_OFFLINE=1 -p Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   "$p" -Bu -m bridge.run
