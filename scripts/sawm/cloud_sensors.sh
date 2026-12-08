#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/SAWM-v1.0
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
until test -s /hy-tmp/sawm-data/indexes/navtrain_images.json; do sleep 10; done
/hy-tmp/sawm-data-tools/bin/python -u scripts/sawm/download_cloud_sensors.py --data-root /hy-tmp/sawm-data --staging /hy-tmp/sawm-downloads/sensors --split trainval --workers 8
/hy-tmp/sawm-data-tools/bin/python -u scripts/sawm/download_cloud_sensors.py --data-root /hy-tmp/sawm-data --staging /hy-tmp/sawm-downloads/sensors --split test --workers 8
