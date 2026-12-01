#!/usr/bin/env bash
set -euo pipefail

pkill -TERM -f 'cam_ppocr_v6_demo' 2>/dev/null || true
pkill -TERM -f 'doctr_wide_ocr_demo' 2>/dev/null || true
# The DX_BACKEND=python paths run demo-ocr.py (PaddleOCR) or docTR-wide/main.py
pkill -TERM -f 'demo-ocr\.py' 2>/dev/null || true
pkill -TERM -f 'python .*main\.py .*--model-dir .*doctr' 2>/dev/null || true
