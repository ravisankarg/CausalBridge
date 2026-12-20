#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
py="$PWD/../CGQP/.venv/bin/python"
extra="$PWD/local-runs/source-02/jaxcuda"
site=$("$py" -B -c 'import torch; from pathlib import Path;print(Path(torch.__file__).resolve().parents[1])')
export PYTHONPATH="$extra${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$extra/nvidia/cuda_nvcc"
export PATH="$extra/nvidia/cuda_nvcc/bin:$PATH"
for lib in "$site"/nvidia/*/lib; do export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; done
exec "$py" -Bu -m faithful.reference_old
