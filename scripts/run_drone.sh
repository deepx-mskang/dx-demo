#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE="${ROOT_DIR}/workspace"

if [ -f "${ROOT_DIR}/config.sh" ]; then
    source "${ROOT_DIR}/config.sh"
fi

"$(dirname "$0")/kill_drone.sh"

if [ ! -d "${WORKSPACE}/models" ] || [ ! -d "${WORKSPACE}/videos" ]; then
    echo "Workspace assets not found. Downloading..."
    "${ROOT_DIR}/setup_assets.sh"
fi

if [ "${DX_BACKEND:-}" == "python" ]; then
    echo "Running Python backend..."
    cd "${ROOT_DIR}/apps/drone/python"
    source "${ROOT_DIR}/.venv/bin/activate"
    exec python main.py \
        --backend dxnn \
        --model "${WORKSPACE}/models/drone/mixformer_sim.dxnn" \
        --camera "${DX_CAMERA_IDX:-0}" \
        --width 1280 \
        --height 720 \
        --exit-btn \
        --full-screen \
        --loop
else
    echo "Running C++ backend..."
    cd "${ROOT_DIR}/apps/drone/cpp"
    exec ./build/drone_mixformer \
        --backend dxnn \
        --model "${WORKSPACE}/models/drone/mixformer_sim.dxnn" \
        --camera "${DX_CAMERA_IDX:-0}" \
        --width 1280 \
        --height 720 \
        --exit-btn \
        --full-screen \
        --loop
fi
