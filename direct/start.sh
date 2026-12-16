#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
py=${CAUSALBRIDGE_PYTHON:-"$PWD"/../CGQP/.venv/bin/python}
exec systemd-run --user --unit=direct-gemma --collect --working-directory="$PWD" \
    -p StandardOutput=append:"$PWD"/direct/train.log -p StandardError=inherit \
    -p Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$py" -u direct/run.py
