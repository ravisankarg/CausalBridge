#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
umask 077
out="$PWD/local-runs/papers-03"
mkdir -p "$out"
end=$(date --date="2026-12-19T18:00:00+05:30" +%s)
seconds=$((end - $(date +%s) - 30))
test "$seconds" -gt 120
unit="causalbridge-papers-$1"
shift
for spec in '35 stop' '56 kill'; do
  read -r second action <<<"$spec"
  args=("$action")
  if [[ "$action" = kill ]]; then args+=(--signal=KILL); fi
  systemd-run --user --collect --unit="$unit-$action" --on-calendar="2026-12-19 17:59:$second Asia/Kolkata" --timer-property=AccuracySec=1s /usr/bin/systemctl --user "${args[@]}" "$unit.service"
done
exec systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
  -p RuntimeMaxSec="$seconds" -p TimeoutStopSec=12s -p UMask=0077 \
  -p StandardOutput=append:"$out/train.log" -p StandardError=inherit \
  -p Environment=HF_HUB_OFFLINE=1 -p Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$@"
