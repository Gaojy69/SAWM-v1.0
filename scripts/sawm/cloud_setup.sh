#!/usr/bin/env bash
set -euo pipefail
cd /hy-tmp/SAWM-v1.0
mkdir -p /hy-tmp/sawm-runs/setup /hy-tmp/sawm-downloads
export UV_CACHE_DIR=/hy-tmp/sawm-cache/uv PIP_CACHE_DIR=/hy-tmp/sawm-cache/pip
export UV_PYTHON_INSTALL_DIR=/hy-tmp/python UV_HTTP_TIMEOUT=180
command -v uv >/dev/null || python -m pip install --no-cache-dir uv
uv python install 3.10
if [[ ! -x .venv-sawm/bin/python ]]; then uv venv --python 3.10 --seed .venv-sawm; fi
source .venv-sawm/bin/activate
uv pip install --index-url https://mirrors.aliyun.com/pypi/simple setuptools==69.5.1 wheel packaging
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
# Same nuplan-devkit-v1.2 commit as requirements-sawm.txt; codeload avoids Git TLS failures.
if [[ ! -s /hy-tmp/sawm-downloads/nuplan-ce3c323.tar.gz ]]; then
  curl -fL --retry 3 --connect-timeout 20 https://codeload.github.com/motional/nuplan-devkit/tar.gz/ce3c323af01c0d7ec5672f7832ef53f9c679aab0 -o /hy-tmp/sawm-downloads/nuplan-ce3c323.tar.gz
fi
bash scripts/sawm/cloud_dependencies.sh
