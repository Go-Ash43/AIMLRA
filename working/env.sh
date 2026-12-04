#!/usr/bin/env bash
# Source this file; all paths are derived from its new installation directory.
export W="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export EDGE_SLIDE_V1="$W/v1"
export PY="${PY:-python3}"
export PYTHONPATH="$W/extensions:$EDGE_SLIDE_V1"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$W/cache/mpl" XDG_CACHE_HOME="$W/cache/xdg"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTEST_ADDOPTS="-p no:cacheprovider"
export EDGE_SLIDE_OUTPUT="$W/outputs"
mkdir -p "$W/cache/mpl" "$W/cache/xdg" "$W/cache/pytest" "$W/logs" "$W/outputs"
