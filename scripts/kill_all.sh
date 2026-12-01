#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

"${SCRIPT_DIR}/kill_clip.sh"
"${SCRIPT_DIR}/kill_depth.sh"
"${SCRIPT_DIR}/kill_drone.sh"
"${SCRIPT_DIR}/kill_hands.sh"
"${SCRIPT_DIR}/kill_modelzoo.sh"
"${SCRIPT_DIR}/kill_ocr.sh"
"${SCRIPT_DIR}/kill_ocr_web.sh"
"${SCRIPT_DIR}/kill_perf.sh"
"${SCRIPT_DIR}/kill_yolo26.sh"
"${SCRIPT_DIR}/kill_yolo_multi.sh"
"${SCRIPT_DIR}/kill_automotive.sh"
"${SCRIPT_DIR}/kill_3d.sh"
if [ -x "${ROOT_DIR}/apps/ai-codes/stop.sh" ]; then
    "${ROOT_DIR}/apps/ai-codes/stop.sh" || true
fi
if [ -x "${ROOT_DIR}/launcher/scripts/close-browser.sh" ]; then
    "${ROOT_DIR}/launcher/scripts/close-browser.sh" "$HOME/.ai-studio-chrome" >/dev/null 2>&1 || true
fi

sleep 0.1
