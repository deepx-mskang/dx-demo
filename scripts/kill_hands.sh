#!/usr/bin/env bash
set -euo pipefail

pkill -TERM -f 'hand-landmark-pose' 2>/dev/null || true
pkill -TERM -f 'hand_landmark_pose\.py' 2>/dev/null || true
