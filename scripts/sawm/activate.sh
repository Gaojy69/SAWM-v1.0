#!/usr/bin/env bash
# Source this script; it changes only the current shell.
SAWM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$SAWM_ROOT/.venv-sawm/bin/activate"
export PYTHONPATH="$SAWM_ROOT/navsim_v2${PYTHONPATH:+:$PYTHONPATH}"
export NAVSIM_DEVKIT_ROOT="$SAWM_ROOT/navsim_v2"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$SAWM_ROOT/exp}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$SAWM_ROOT/dataset/maps}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$SAWM_ROOT/dataset}"
cd "$SAWM_ROOT/navsim_v2"
