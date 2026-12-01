#!/usr/bin/env bash
set -euo pipefail

pkill -TERM -f 'depth-demo' 2>/dev/null || true
pkill -TERM -f 'python .*main\.py .*--model .*depth' 2>/dev/null || true

