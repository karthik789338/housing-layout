#!/bin/bash
set -e

ROOT="$HOME/saferetrofit"
PY="$ROOT/.venv-biomechanics/bin/python"
SCRIPT="$ROOT/experiments/E14/e14_budget_lifecycle.py"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$ROOT"

"$PY" -u "$SCRIPT" --stage freeze

"$PY" -u "$SCRIPT" \
    --stage replay \
    --replicates 512 \
    --seed 2045 \
    --workers 8

cd "$ROOT/results/E14/independent_housing"

"$PY" -u "$SCRIPT" --stage freeze

"$PY" -u "$SCRIPT" \
    --stage replay \
    --replicates 512 \
    --seed 2046 \
    --workers 8

echo "[PASS] Budget and lifecycle optimization completed"
