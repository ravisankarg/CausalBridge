#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
py="$PWD/../CGQP/.venv/bin/python"
out="$PWD/local-runs/uld-01"
umask 077
mkdir -p "$out"
test ! -e "$out/complete.json" || { echo "Screen already complete"; exit 0; }
test -s "$out/audit.json" && test -f "$PWD/local-runs/shared-01/complete.json" || { echo 'Missing audit or reference screen'; exit 1; }
exec systemd-run --user --unit=causalbridge-uld --collect --working-directory="$PWD" \
  -p StandardOutput=append:"$out/train.log" -p StandardError=inherit \
  -p Environment=HF_HUB_OFFLINE=1 -p Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$py" -Bu -m ranked.run
