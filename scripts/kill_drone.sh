#!/usr/bin/env bash
set -euo pipefail

pkill -TERM -f 'drone_mixformer' 2>/dev/null || true
pkill -TERM -f 'python .*main\.py --backend dxnn --model .*mixformer' 2>/dev/null || true
