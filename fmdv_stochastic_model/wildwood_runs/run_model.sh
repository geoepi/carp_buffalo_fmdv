#!/bin/bash

set -euo pipefail

# Both arguments are required: no defaults
if [ $# -ne 2 ]; then
    echo "Usage: sbatch run_model.sh <model.py> <params.json>" >&2
    exit 1
fi

MODEL="$1"
PARAMS="$2"

[ -f "$MODEL" ]  || { echo "Model script not found: $MODEL" >&2; exit 1; }
[ -f "$PARAMS" ] || { echo "Parameter file not found: $PARAMS" >&2; exit 1; }

# Make pixi visible on the compute node and move to the project folder
export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"

# Stop NumPy/OpenBLAS from starting extra threads in each joblib worker
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "Model:  $MODEL"
echo "Params: $PARAMS"

pixi run --frozen python "$MODEL" "$PARAMS"
