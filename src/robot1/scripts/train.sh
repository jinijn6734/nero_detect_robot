#!/usr/bin/env bash
# Start TRAIN_TARGET from robot1/learning.py; --target explicitly overrides it.
# Edit TRAIN_PARAMS for common values and HANDLING_TRAIN_PARAMS for label overrides.
# --dry-run resolves the existing current without publishing a dataset/best link.
# --data PATH explicitly selects an immutable baseline; current stays selected.
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
learn_python="${LEARN_PY:-/usr/bin/python3}"
if [[ ! -x "$learn_python" ]]; then
    echo "Set LEARN_PY to a Python interpreter with torch and ultralytics installed." >&2
    exit 1
fi

unset PYTHONHOME PYTHONPATH PYTHONNOUSERSITE
# Source import is explicit and isolated from the caller's ROS Python overlay.
export PYTHONPATH="$project_dir/src/robot1"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$project_dir/output/runs/mujoco/learning_settings}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$project_dir/output/runs/mujoco/learning_mpl}"
export YOLO_OFFLINE="${YOLO_OFFLINE:-true}"
export YOLO_AUTOINSTALL="${YOLO_AUTOINSTALL:-false}"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

exec "$learn_python" -B -m robot1.learning configured-train --project-root "$project_dir" "$@"
