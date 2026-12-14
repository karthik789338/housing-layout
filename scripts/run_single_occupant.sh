#!/bin/bash

set -e

ROOT="$HOME/saferetrofit"
PY="$ROOT/.venv-biomechanics/bin/python"
SCRIPT="$ROOT/experiments/E14/e14_single_occupant.py"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$ROOT"

"$PY" -u "$SCRIPT" \
    --stage replay \
    --workers 8 \
    --replicates 512 \
    --seed 2041

"$PY" -u "$SCRIPT" --stage economic

cd "$ROOT/results/E14/independent_housing"

"$PY" -u "$SCRIPT" \
    --stage replay \
    --workers 8 \
    --replicates 512 \
    --seed 2042

"$PY" -u "$SCRIPT" --stage economic

echo "[PASS] Single-occupant evaluation completed"
