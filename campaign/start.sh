#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
end=${1:?Pass an ISO 8601 deadline with UTC offset}
seconds=$(( $(date --date="$end" +%s) - $(date +%s) - 22 ))
test "$seconds" -gt 60 || { echo "Deadline too close or expired"; exit 1; }
out="$PWD/local-runs/day-01"
umask 077
mkdir -p "$out"
exec systemd-run --user --unit=causalbridge-day --collect --working-directory="$PWD" \
  -p RuntimeMaxSec="$seconds" -p TimeoutStopSec=15s \
  -p StandardOutput=append:"$out/train.log" -p StandardError=inherit \
  -p Environment=HF_HUB_OFFLINE=1 -p Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /bin/bash campaign/queue.sh "$end"
