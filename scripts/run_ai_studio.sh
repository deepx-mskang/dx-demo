#!/usr/bin/env bash
# DX AI Studio for the DEEPX launcher: starts the studio (dx-ai-studio/launcher.sh, which boots
# every module server) and opens its hub in a full-screen kiosk browser.
#
# Ending it: Escape in the kiosk, Alt+F4, or Stop in the launcher. The kiosk extension
# also supports Q outside text fields when the browser loads it. When the browser
# closes, this script stops the studio launcher and all its module servers.
#
#   run_ai_studio.sh                  start (the launcher passes --language; the studio keeps its own)
#   NO_BROWSER=1 run_ai_studio.sh     no kiosk; open the printed URL yourself, Ctrl+C ends it
set -uo pipefail

STUDIO="${AI_STUDIO_DIR:-}"
if [ -z "$STUDIO" ]; then
  for _cand in "$HOME/dx-all-suite/dx-ai-studio" "$HOME/m1/dx-all-suite/dx-ai-studio"; do
    if [ -x "$_cand/launcher.sh" ]; then
      STUDIO="$_cand"
      break
    fi
  done
  STUDIO="${STUDIO:-$HOME/dx-all-suite/dx-ai-studio}"
fi
LOG="${AI_STUDIO_LOG_DIR:-$HOME/logs/ai-studio}"
PROFILE="${CHROME_PROFILE:-$HOME/.ai-studio-chrome}"
BOOT_TIMEOUT_S="${AI_STUDIO_BOOT_TIMEOUT:-240}"
mkdir -p "$LOG"

if [ ! -x "$STUDIO/launcher.sh" ]; then
  echo "[ai-studio] not found: $STUDIO/launcher.sh" >&2
  exit 1
fi

# Every studio process of this checkout, the same patterns launcher.sh uses for its stale-server
# cleanup: the launcher (by path, or re-exec'd as "python -m launcher.launcher" from this cwd)
# and the module servers, which run detached from the launcher's process group.
studio_pids() {
  local here pid
  here="$(cd "$STUDIO" && pwd -P)"
  pgrep -f -- "$STUDIO/launcher/launcher\.py" 2>/dev/null
  for pid in $(pgrep -f -- "-m launcher\.launcher" 2>/dev/null); do
    [ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" = "$here" ] && echo "$pid"
  done
  pgrep -f -- "$STUDIO/dx_[a-z_]*/server\.py" 2>/dev/null
}

SERVER_PID="" BROWSER_PID="" ESCAPE_PID=""
cleanup() {
  trap - EXIT TERM HUP INT
  [ -z "$ESCAPE_PID" ] || kill -TERM "$ESCAPE_PID" 2>/dev/null || true
  [ -z "$BROWSER_PID" ] || kill -TERM -- "-$BROWSER_PID" 2>/dev/null || true
  echo "[ai-studio] stopping the studio servers ..."
  [ -z "$SERVER_PID" ] || kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
  local pids
  pids="$(studio_pids)"
  [ -z "$pids" ] || kill -TERM $pids 2>/dev/null || true
  for _ in $(seq 20); do
    [ -n "$(studio_pids)" ] || break
    sleep 0.5
  done
  pids="$(studio_pids)"
  [ -z "$pids" ] || kill -KILL $pids 2>/dev/null || true
  echo "[ai-studio] stopped"
}
trap cleanup EXIT
trap 'exit 143' TERM HUP INT

# 1. the studio (launcher.sh itself clears stale servers of an earlier run and picks the port)
echo "[ai-studio] starting $STUDIO/launcher.sh (log: $LOG/studio.log)"
setsid "$STUDIO/launcher.sh" --fast --no-browser >"$LOG/studio.log" 2>&1 &
SERVER_PID=$!

# 2. wait for the hub; launcher.sh writes the port it chose to .launcher-port
PORT=""
for _ in $(seq $((BOOT_TIMEOUT_S * 2))); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ai-studio] the studio ended while starting; see $LOG/studio.log" >&2
    tail -n 20 "$LOG/studio.log" >&2
    exit 1
  fi
  PORT="$(cat "$STUDIO/.launcher-port" 2>/dev/null)"
  if [[ "$PORT" =~ ^[0-9]+$ ]] && curl -fs -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/"; then
    break
  fi
  PORT=""
  sleep 0.5
done
if [ -z "$PORT" ]; then
  echo "[ai-studio] the hub did not answer within ${BOOT_TIMEOUT_S}s; see $LOG/studio.log" >&2
  exit 1
fi
URL="http://localhost:$PORT"
echo "[ai-studio] hub is up: $URL"

# 3. full-screen kiosk browser
if [ -n "${NO_BROWSER:-}" ] || [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  [ -z "${DX_LAUNCHER_READY_FILE:-}" ] || echo ready >"$DX_LAUNCHER_READY_FILE"
  wait "$SERVER_PID" || true
  exit 0
fi
CHROME="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [ -z "$CHROME" ]; then
  echo "[ai-studio] no Chrome/Chromium found; open $URL yourself" >&2
  [ -z "${DX_LAUNCHER_READY_FILE:-}" ] || echo ready >"$DX_LAUNCHER_READY_FILE"
  wait "$SERVER_PID" || true
  exit 0
fi
# persistent profile: a fresh one makes every start a "first run" with dialogs over the kiosk,
# and the studio keeps its language/theme/tutorial choices in this profile's localStorage
mkdir -p "$PROFILE" && touch "$PROFILE/First Run"
KEYS_EXT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ai-studio-kiosk-ext"
setsid "$CHROME" --kiosk --noerrdialogs --disable-infobars --no-first-run --no-default-browser-check \
  --disable-session-crashed-bubble --disable-renderer-accessibility --password-store=basic \
  --load-extension="$KEYS_EXT" \
  --user-data-dir="$PROFILE" "$URL" >"$LOG/browser.log" 2>&1 &
BROWSER_PID=$!
if [ -n "${DISPLAY:-}" ] && [ "${XDG_SESSION_TYPE:-x11}" = x11 ] && command -v xprop >/dev/null; then
  python3 "$(dirname "$KEYS_EXT")/ai_studio_escape.py" "$BROWSER_PID" >>"$LOG/browser.log" 2>&1 &
  ESCAPE_PID=$!
fi
[ -z "${DX_LAUNCHER_READY_FILE:-}" ] || echo ready >"$DX_LAUNCHER_READY_FILE"

# Alt+F4 (or Stop in the launcher) ends the browser; a crashed studio ends it too
wait -n "$SERVER_PID" "$BROWSER_PID" || true
exit 0
