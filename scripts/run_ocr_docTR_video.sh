#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE="${ROOT_DIR}/workspace"
MODEL_DIR="${WORKSPACE}/models/ocr/doctr"
VIDEO="${WORKSPACE}/videos/ocr/ocr_test_3x_slow.mp4"

"$(dirname "$0")/kill_ocr.sh"

if [ ! -d "${MODEL_DIR}" ] || [ ! -f "${VIDEO}" ]; then
    echo "docTR assets not found. Running setup_assets.sh..."
    "${ROOT_DIR}/setup_assets.sh"
fi

if [ ! -d "${MODEL_DIR}" ] || [ ! -f "${VIDEO}" ]; then
    echo "Error: missing docTR assets (${MODEL_DIR} or ${VIDEO})" >&2
    echo "Run ./setup_assets.sh --force to re-download assets (v2)." >&2
    exit 1
fi

if [ "${DX_BACKEND:-}" == "python" ]; then
    echo "Running Python backend..."
    cd "${ROOT_DIR}/apps/paddle-ocr/python/docTR-wide"
    source "${ROOT_DIR}/.venv/bin/activate"
    exec python main.py \
        --model-dir "${MODEL_DIR}" \
        --video "${VIDEO}" \
        --enable-sharpness
else
    echo "Running C++ backend..."
    APP_DIR="${ROOT_DIR}/apps/paddle-ocr/cpp/docTR-wide"
    APP="${APP_DIR}/build/doctr_wide_ocr_demo"
    if [ ! -x "${APP}" ]; then
        echo "Error: ${APP} not built. Run: (cd ${APP_DIR} && ./build.sh)" >&2
        exit 1
    fi
    cd "${APP_DIR}"
    exec "${APP}" \
        --model-dir "${MODEL_DIR}" \
        --video "${VIDEO}" \
        --enable-sharpness
fi
