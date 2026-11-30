#!/usr/bin/env bash
# Launch the DEEPX AI Demo Launcher (PySide6 / Qt 6 QML).
# Enforces a single instance: if already running, activates the existing window.
set -euo pipefail

LAUNCHER_DIR="$(cd "$(dirname "$0")" && pwd -P)"
ROOT_DIR="$(cd "${LAUNCHER_DIR}/.." && pwd -P)"
export DISPLAY="${DISPLAY:-:0}"

# Load top-level configuration (DX_CAMERA_IDX, DX_CAMERA_DEV, DX_OCR_API_URL, DX_BROWSER)
if [ -f "${ROOT_DIR}/config.sh" ]; then
    source "${ROOT_DIR}/config.sh"
fi

# Single-instance check: activate existing launcher window if already running
for pid in $(pgrep -f "${LAUNCHER_DIR}/main\.py" 2>/dev/null || true); do
    [ "$pid" != "$$" ] || continue
    if command -v xdotool >/dev/null 2>&1; then
        for w in $(xdotool search --pid "$pid" 2>/dev/null || true); do
            xdotool windowactivate "$w" 2>/dev/null && break
        done
    fi
    echo "[launcher] already running (pid $pid); brought it to the front"
    exit 0
done

PY="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "${PY}" ]; then
    PY="$(command -v python3)"
fi

export DX_LAUNCHER_ROOT="${LAUNCHER_DIR}"
exec "${PY}" "${LAUNCHER_DIR}/main.py" "$@"
