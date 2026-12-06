#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/activate.sh"
stage="${SAWM_STAGE:-1}"
vlm=False
if [[ "$stage" == 2 ]]; then
  : "${SAWM_SEMANTIC_LABEL_DIR:?Set reviewed offline semantic label directory}"
  vlm=True
fi
: "${SAWM_CACHE_PATH:?Set SAWM feature/target cache path}"
: "${SAWM_METRIC_CACHE_PATH:?Set train_metric_cache_v2_pruned path}"
# Default one GPU / one sample until memory measured on the intended workload.
python -m torch.distributed.run --standalone --nproc_per_node="${SAWM_GPUS:-1}" \
  navsim/planning/script/run_training.py agent=sawm_jepa_agent \
  +agent.config.enable_vlm="$vlm" \
  +agent.config.semantic_label_dir="${SAWM_SEMANTIC_LABEL_DIR:-}" \
  +agent.config.vlm_model_name="${SAWM_VLM_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}" \
  +agent.config.metric_cache_path="$SAWM_METRIC_CACHE_PATH" \
  agent.checkpoint_path="${SAWM_INIT_CHECKPOINT:-}" \
  dataloader.params.batch_size="${SAWM_BATCH_SIZE:-1}" \
  trainer.params.precision=bf16-mixed trainer.params.strategy=ddp_find_unused_parameters_true \
  trainer.params.max_epochs=20 cache_path="$SAWM_CACHE_PATH" \
  use_cache_without_dataset=True force_cache_computation=False \
  experiment_name="sawm_stage${stage}" "$@"
