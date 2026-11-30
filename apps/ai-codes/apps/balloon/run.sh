#!/usr/bin/env bash
# Balloon Pop on the DEEPX NPU.
#   ./run.sh                      live camera 0, full screen (Q / ESC quits)
#   ./run.sh --windowed           in a window
#   ./run.sh --video clip.mp4     a video file instead of the camera
#   ./run.sh --video clip.mp4 --no-display --frames 600 --save out.mp4   headless check
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-}"
for c in "$HERE/.venv/bin/python" "$HERE/../../.venv/bin/python"; do
    [ -z "$PY" ] && [ -x "$c" ] && PY="$c"
done
PY="${PY:-python3}"
cd "$HERE"
exec "$PY" balloon_pop.py "$@"
