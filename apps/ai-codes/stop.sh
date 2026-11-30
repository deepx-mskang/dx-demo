#!/usr/bin/env bash
# Stop AI Codes. DEEPX Runs.: the page server (which stops a running game) and its kiosk browser.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
pkill -TERM -f "[a]i-codes/server.py" 2>/dev/null || true
"${DX_LAUNCHER_ROOT:-$REPO_ROOT/launcher}/scripts/close-browser.sh" "$HOME/.ai-codes-chrome" >/dev/null 2>&1 || true
# a game left over from a crash
pkill -TERM -f "[a]i-codes/apps/balloon/balloon_pop.py" 2>/dev/null || true
pkill -TERM -f "[k]iosk_run.py apps/" 2>/dev/null || true
exit 0
