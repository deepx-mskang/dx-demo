#!/usr/bin/env bash
set -euo pipefail

pkill -TERM -f 'pidnet_s_cityscapes_async' 2>/dev/null || true
pkill -TERM -f 'pidnet_s_cityscapes_sync' 2>/dev/null || true
pkill -TERM -f 'yolopv2_async' 2>/dev/null || true
pkill -TERM -f 'autoware_demo' 2>/dev/null || true
pkill -TERM -f 'python .*main\.py --egolanes-model' 2>/dev/null || true
pkill -TERM -f 'python .*main\.py .*--model .*pidnet' 2>/dev/null || true
pkill -TERM -f 'python .*main\.py .*--model .*yolopv2' 2>/dev/null || true
