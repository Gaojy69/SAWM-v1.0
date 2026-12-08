#!/usr/bin/env bash
set -euo pipefail
ROOT=/hy-tmp/SAWM-v1.0
export PYTHONPATH="$ROOT/navsim_v2"
export NUPLAN_MAPS_ROOT=/hy-tmp/sawm-data/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_EXP_ROOT="$ROOT/exp" OPENSCENE_DATA_ROOT=/hy-tmp/sawm-data
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0,1
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/navsim_v2"
for size in 32; do
  run="/hy-tmp/sawm-runs/performance-20261208/b${size}-sim6"
  "$ROOT/.venv-sawm/bin/python" "$ROOT/scripts/sawm/monitor_training.py" --interval 1 --run-dir "$run" -- \
    "$ROOT/.venv-sawm/bin/python" -m torch.distributed.run --standalone --nproc_per_node=2 \
    "$ROOT/scripts/sawm/benchmark_runtime.py" --batch-size "$size" --run-dir "$run" --steps 8 --warmup 3 --sim-workers 6
 done
