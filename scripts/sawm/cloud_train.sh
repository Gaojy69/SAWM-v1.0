#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data_root="${SAWM_DATA_ROOT:-${OPENSCENE_DATA_ROOT:-/hy-tmp/sawm-data}}"
export PYTHONPATH="$ROOT/navsim_v2${PYTHONPATH:+:$PYTHONPATH}"
export NUPLAN_MAPS_ROOT="$data_root/maps" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_EXP_ROOT="$ROOT/exp" OPENSCENE_DATA_ROOT="$data_root"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0,1
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/navsim_v2"
run_dir="${SAWM_RUN_DIR:-$(dirname "$data_root")/sawm-runs/stage1-full}"
exec "$ROOT/.venv-sawm/bin/python" -u "$ROOT/scripts/sawm/monitor_training.py" --run-dir "$run_dir" -- \
  "$ROOT/.venv-sawm/bin/python" -m torch.distributed.run --standalone --nproc_per_node=2 \
  "$ROOT/scripts/sawm/train_cloud.py" --data-root "$data_root" --run-dir "$run_dir" "$@"
