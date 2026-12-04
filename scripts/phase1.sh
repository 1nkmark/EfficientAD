#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONNOUSERSITE=1 PYTHONUTF8=1 PYTHONUNBUFFERED=1
unset PYTHONPATH
exec /data/jch/envs/efficientad/bin/python "$project_root/experiment.py" "$@"

