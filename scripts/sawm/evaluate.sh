#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/activate.sh"
: "${SAWM_CHECKPOINT:?Set trained SAWM checkpoint}"
python navsim/planning/script/run_pdm_score_sequential.py agent=sawm_jepa_agent \
  agent.checkpoint_path="$SAWM_CHECKPOINT" train_test_split=navtest \
  worker=single_machine_thread_pool worker.max_workers=1 worker.use_process_pool=true experiment_name=sawm_eval "$@"
