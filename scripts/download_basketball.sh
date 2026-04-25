#!/usr/bin/env bash
# Download the Roboflow Universe dataset used by configs/default.yaml:
#   https://universe.roboflow.com/basketball-6vyfz/basketball-detection-srfkd
# Exports in YOLOv8 format so YOLO-NAS / super-gradients can train on it
# directly.
#
# Requires:
#   pip install roboflow
#   export ROBOFLOW_API_KEY=<your key>     # from https://app.roboflow.com/settings/api

set -euo pipefail

: "${ROBOFLOW_API_KEY:?Set ROBOFLOW_API_KEY (https://app.roboflow.com/settings/api)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

python "$SCRIPT_DIR/download_dataset.py" \
    --workspace basketball-6vyfz \
    --project   basketball-detection-srfkd \
    --version   "${VERSION:-1}" \
    --format    yolov8 \
    --output    "$REPO_ROOT/data"
