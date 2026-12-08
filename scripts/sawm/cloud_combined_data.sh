#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/SAWM-v1.0
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
PY=/hy-tmp/sawm-data-tools/bin/python
"$PY" -u scripts/sawm/download_front_mirror.py --data-root /hy-tmp/sawm-data --staging /hy-tmp/sawm-downloads/front-mirror --checksums /hy-tmp/sawm-downloads/front-mirror-audit/SHA256SUMS --workers 4 > /hy-tmp/sawm-runs/setup/front-mirror-full.log 2>&1 &
mirror_pid=$!
"$PY" -u scripts/sawm/download_cloud_sensors.py --data-root /hy-tmp/sawm-data --staging /hy-tmp/sawm-downloads/sensors --split trainval --workers 2 --reserve-gib 35 --shards 83 135 158 180 192 193 194 195 196 197 198 199 > /hy-tmp/sawm-runs/setup/sensor-supplement.log 2>&1 &
supplement_pid=$!
mirror_status=0; supplement_status=0
wait "$mirror_pid" || mirror_status=$?
wait "$supplement_pid" || supplement_status=$?
if [[ "$mirror_status" != 0 || "$supplement_status" != 0 ]]; then
  echo "DATA_DOWNLOAD_FAILED mirror=$mirror_status supplement=$supplement_status"
  exit 1
fi
"$PY" scripts/sawm/audit_cloud_data.py --data-root /hy-tmp/sawm-data
"$PY" -u scripts/sawm/download_cloud_sensors.py --data-root /hy-tmp/sawm-data --staging /hy-tmp/sawm-downloads/sensors --split test --workers 4 --reserve-gib 35 > /hy-tmp/sawm-runs/setup/sensors-test.log 2>&1
"$PY" scripts/sawm/relocate_metric_cache.py /hy-tmp/sawm-data/Drive-JEPA-cache/metric_cache_v2
"$PY" scripts/sawm/audit_cloud_data.py --data-root /hy-tmp/sawm-data --split navtest
echo ALL_PLANNED_DATA_READY
