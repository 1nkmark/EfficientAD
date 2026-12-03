#!/usr/bin/env bash
set -euo pipefail

# This launcher does not create an environment or install packages.
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${EFFICIENTAD_PYTHON:-/data/jch/envs/efficientad/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  echo "Missing interpreter: $python_bin. Configure the dedicated environment in the next phase." >&2
  exit 2
fi
if [[ -z "${EFFICIENTAD_GPU:-}" || ! "${EFFICIENTAD_GPU}" =~ ^[0-9]+$ ]]; then
  echo 'Set EFFICIENTAD_GPU to one explicitly selected physical GPU id.' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$EFFICIENTAD_GPU"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
export TORCH_HOME=/data/jch/cache/torch
export XDG_CACHE_HOME=/data/jch/cache/xdg
export TMPDIR=/data/jch/tmp
unset PYTHONPATH
cd "$project_root"
exec "$python_bin" run.py "$@"
