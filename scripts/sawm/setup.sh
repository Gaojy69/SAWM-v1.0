#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Portable fresh install. Server deployment instead reuses existing read-only
# torch packages through .pth to save disk; all added packages are isolated.
"${SAWM_PYTHON:-python3.10}" -m venv .venv-sawm
source .venv-sawm/bin/activate
python -m pip install --index-url https://pypi.org/simple 'setuptools==69.5.1' wheel
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-build-isolation --index-url https://pypi.org/simple -r requirements-sawm.txt
python -m pip install --no-build-isolation --no-deps -e navsim_v2
python -m pip check
