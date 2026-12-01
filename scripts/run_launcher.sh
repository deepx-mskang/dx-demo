#!/bin/bash
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# Kill any existing demo processes
"${ROOT_DIR}/scripts/kill_all.sh"

# Run the launcher GUI (single-instance aware, forwards CLI flags)
exec "${ROOT_DIR}/launcher/run.sh" "$@"
