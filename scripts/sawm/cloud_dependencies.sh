#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/SAWM-v1.0
export UV_CACHE_DIR=/hy-tmp/sawm-cache/uv UV_HTTP_TIMEOUT=180
source .venv-sawm/bin/activate
sed '/^nuplan-devkit @ git+/d' requirements-sawm.txt > /hy-tmp/sawm-runs/setup/requirements-without-git.txt
uv pip install --no-build-isolation --index-url https://mirrors.aliyun.com/pypi/simple -r /hy-tmp/sawm-runs/setup/requirements-without-git.txt /hy-tmp/sawm-downloads/nuplan-ce3c323.tar.gz
uv pip install --no-build-isolation --no-deps -e navsim_v2
uv pip check
python -m pip freeze > /hy-tmp/sawm-runs/setup/requirements-resolved.txt
python -c 'import torch; print(torch.__version__,torch.version.cuda); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'
