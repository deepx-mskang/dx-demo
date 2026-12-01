#!/usr/bin/env bash
set -euo pipefail

pkill -TERM -f 'sfa3d_async' 2>/dev/null || true
pkill -TERM -f 'python .*main\.py .*--model .*sfa3d' 2>/dev/null || true
