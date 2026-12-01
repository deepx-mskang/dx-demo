#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE="${ROOT_DIR}/workspace"
MODEL_DIR="${WORKSPACE}/models/ocr/doctr"

if [ -f "${ROOT_DIR}/config.sh" ]; then
    source "${ROOT_DIR}/config.sh"
fi

"$(dirname "$0")/kill_ocr.sh"

if [ ! -d "${MODEL_DIR}" ]; then
    echo "docTR model directory not found. Running setup_assets.sh..."
    "${ROOT_DIR}/setup_assets.sh"
fi

if [ ! -d "${MODEL_DIR}" ]; then
    echo "Error: missing docTR model directory ${MODEL_DIR}" >&2
    echo "Run ./setup_assets.sh --force to re-download assets (v2)." >&2
    exit 1
fi

if [ "${DX_BACKEND:-}" == "python" ]; then
    echo "Running Python backend..."
    cd "${ROOT_DIR}/apps/paddle-ocr/python/docTR-wide"
    source "${ROOT_DIR}/.venv/bin/activate"
    exec python main.py \
        --camera "${DX_CAMERA_IDX:-0}" \
        --resolution 1920x1080 \
        --fps 15 \
        --model-dir "${MODEL_DIR}" \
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
        --camera "${DX_CAMERA_IDX:-0}" \
        --resolution 1920x1080 \
        --fps 15 \
        --model-dir "${MODEL_DIR}" \
        --enable-sharpness
fi
