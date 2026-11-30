#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE="${ROOT_DIR}/workspace"
EGOLANES="${WORKSPACE}/models/automotive/EgoLanes_qat_bs1.dxnn"
AUTOSPEED="${WORKSPACE}/models/automotive/autospeed_2_batch1.dxnn"
VIDEO="${WORKSPACE}/videos/automotive/autoware.mp4"

"$(dirname "$0")/kill_automotive.sh"

if [ ! -f "${EGOLANES}" ] || [ ! -f "${AUTOSPEED}" ] || [ ! -f "${VIDEO}" ]; then
    echo "Autoware assets not found. Running setup_assets.sh..."
    "${ROOT_DIR}/setup_assets.sh"
fi

for f in "${EGOLANES}" "${AUTOSPEED}" "${VIDEO}"; do
    if [ ! -f "${f}" ]; then
        echo "Error: missing asset ${f}" >&2
        echo "Run ./setup_assets.sh --force to re-download assets (v2)." >&2
        exit 1
    fi
done

if [ "${DX_BACKEND:-}" == "python" ]; then
    echo "Running Python backend..."
    cd "${ROOT_DIR}/apps/automotive/python/autoware"
    source "${ROOT_DIR}/.venv/bin/activate"
    exec python main.py \
        --egolanes-model "${EGOLANES}" \
        --autospeed-model "${AUTOSPEED}" \
        -v "${VIDEO}" \
        --loop \
        --exit-btn
else
    echo "Running C++ backend..."
    APP_DIR="${ROOT_DIR}/apps/automotive/cpp/autoware"
    APP="${APP_DIR}/build/autoware_demo"
    if [ ! -x "${APP}" ]; then
        echo "Error: ${APP} not built. Run: (cd ${APP_DIR} && ./build.sh)" >&2
        exit 1
    fi
    cd "${APP_DIR}"
    exec "${APP}" \
        --egolanes-model "${EGOLANES}" \
        --autospeed-model "${AUTOSPEED}" \
        -v "${VIDEO}" \
        --loop \
        --exit-btn
fi
