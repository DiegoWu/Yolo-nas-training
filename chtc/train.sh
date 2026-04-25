#!/usr/bin/env bash
# Entry point executed by the HTCondor container job.
#
# HTCondor runs this script inside the Docker image with:
#   CWD = job scratch dir (NOT the Dockerfile's WORKDIR)
#   transfer_input_files already extracted alongside this script
#
# Any path used below is relative to the scratch dir.

set -euo pipefail

echo "===================================================================="
echo "Host:            $(hostname)"
echo "Date (UTC):      $(date -u)"
echo "Scratch dir:     $(pwd)"
echo "Python:          $(python --version)"
echo "PyTorch:         $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')"
echo "super-gradients: $(python -c 'import super_gradients as sg; print(sg.__version__)')"
echo "--- nvidia-smi -----------------------------------------------------"
nvidia-smi || echo "WARNING: nvidia-smi not available"
echo "--- contents -------------------------------------------------------"
ls -la
echo "===================================================================="

# If a dataset tarball was transferred, extract it.
for tarball in data*.tar.gz dataset*.tar.gz; do
  if [[ -f "${tarball}" ]]; then
    echo "==> Extracting ${tarball}"
    tar -xzf "${tarball}"
  fi
done

# Training writes to ./runs/<timestamp>/ so HTCondor picks it up via
# transfer_output_files = runs.
RUN_NAME="yolonas-$(date -u +%Y%m%dT%H%M%S)"
OUTPUT_DIR="runs/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}"

python scripts/train.py \
  --config configs/chtc.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --experiment-name "${RUN_NAME}" \
  "$@"

echo
echo "==> Training complete. Output: ${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}"
