#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/activate.sh"
: "${SAWM_CACHE_PATH:?Set new SAWM cache path (do not reuse baseline features)}"
python navsim/planning/script/run_dataset_caching.py agent=sawm_jepa_agent \
  +agent.config.cache_only=True train_test_split=navtrain cache_path="$SAWM_CACHE_PATH" "$@"
