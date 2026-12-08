#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/SAWM-v1.0
until test -s /hy-tmp/sawm-data/manifests/train_metric_cache_v2_pruned.json; do sleep 10; done
/hy-tmp/sawm-data-tools/bin/python scripts/sawm/relocate_metric_cache.py /hy-tmp/sawm-data/Drive-JEPA-cache/train_metric_cache_v2_pruned
/hy-tmp/sawm-data-tools/bin/python scripts/sawm/make_debug_index.py --data-root /hy-tmp/sawm-data
export SAWM_RUN_DIR=/hy-tmp/sawm-runs/debug-real-v1
exec bash scripts/sawm/cloud_train.sh --debug --index /hy-tmp/sawm-data/indexes/debug.json --batch-size 4 --accumulate 1 --max-steps 4 --epochs 3
