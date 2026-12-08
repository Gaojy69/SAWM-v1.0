#!/usr/bin/env bash
set -euo pipefail
root=/home/liulk/gaojy/SAWM
data=/data/liulk/gaojy/SAWM
out="${1:?Specify a new run directory}"
shift
py="$root/.venv-sawm/bin/python"
launch="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
test -d "$out"
test ! -e "$out/train.pid"
nvidia-smi -i 4,5 --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv > "$out/selected-gpus.csv"
uuid4="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"
uuid5="$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)"
test -n "$uuid4" && test -n "$uuid5" && test "$uuid4" != "$uuid5"
active="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
if [[ "$active" == *"$uuid4"* || "$active" == *"$uuid5"* ]]; then
  echo "Requested physical GPU 4 or 5 already has a compute process." >&2
  exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid4,$uuid5"
export PYTHONPATH="$root/navsim_v2${PYTHONPATH:+:$PYTHONPATH}"
export NUPLAN_MAPS_ROOT="$data/maps" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_EXP_ROOT="$root/exp" OPENSCENE_DATA_ROOT="$data"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
git -C "$root" rev-parse HEAD > "$out/source-commit.txt"
printf 'CUDA_VISIBLE_DEVICES=%s\nCUDA_DEVICE_ORDER=%s\nNCCL_P2P_DISABLE=%s\n' "$CUDA_VISIBLE_DEVICES" "$CUDA_DEVICE_ORDER" "${NCCL_P2P_DISABLE:-unset}" > "$out/cuda-environment.txt"
cd "$root/navsim_v2"
exec "$py" -u "$launch/monitor_lab.py" --gpu-ids 4,5 --run-dir "$out" -- \
  "$py" -m torch.distributed.run --standalone --nproc_per_node=2 \
  "$launch/train_lab.py" --repo-root "$root" --data-root "$data" --run-dir "$out" \
  --stage 1 --epochs 5 --batch-size 32 --workers 4 --simulator-workers 8 --accumulate 1 "$@"
