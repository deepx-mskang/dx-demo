#!/usr/bin/env bash
# AI Codes. DEEPX Runs. — the launcher's slot-17 demo.
#   pick one of three prompts -> watch the recorded AI-agent build session -> run the app it
#   built (squat coach, stretching coach, balloon-pop game) on the live camera and the NPU.
#
#   ./run.sh                 page server (:8771) + full-screen kiosk browser
#   NO_BROWSER=1 ./run.sh    server only; open http://127.0.0.1:8771 yourself
# Q / ESC on the page ends it (Alt+F4 or the launcher's Stop too); Q / ESC in a game returns
# to the page. Env: AI_CODES_CAMERA (default 0), AI_CODES_MODEL (yolo26n-pose .dxnn).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
if [ -f "$REPO_ROOT/config.sh" ]; then
  source "$REPO_ROOT/config.sh"
fi
export AI_CODES_CAMERA="${AI_CODES_CAMERA:-${DX_CAMERA_IDX:-0}}"
PORT="${AI_CODES_PORT:-8771}"
LOG="${AI_CODES_LOG_DIR:-$HOME/logs/ai-codes}"
PROFILE="${CHROME_PROFILE:-$HOME/.ai-codes-chrome}"
mkdir -p "$LOG"
PY="$HERE/.venv/bin/python"
[ -x "$PY" ] || PY="$REPO_ROOT/.venv/bin/python"
[ -x "$PY" ] || PY=python3

if pgrep -f "[a]i-codes/server.py" >/dev/null; then
  echo "[ai-codes] already running (./stop.sh to end it)" >&2
  exit 1
fi

APP_PID="" BROWSER_PID=""
cleanup() {
  trap - EXIT TERM HUP INT
  [ -z "$BROWSER_PID" ] || kill -TERM -- "-$BROWSER_PID" 2>/dev/null || true
  [ -z "$APP_PID" ] || kill -TERM "$APP_PID" 2>/dev/null || true   # it stops a running game too
  for _ in $(seq 20); do [ -n "$APP_PID" ] && kill -0 "$APP_PID" 2>/dev/null || break; sleep 0.25; done
  [ -z "$APP_PID" ] || kill -KILL "$APP_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM HUP INT

"$PY" -u "$HERE/server.py" --port "$PORT" "$@" >"$LOG/server.log" 2>&1 &
APP_PID=$!
for _ in $(seq 50); do
  curl -fs -o /dev/null "http://127.0.0.1:$PORT/api/status" && break
  kill -0 "$APP_PID" 2>/dev/null || { echo "[ai-codes] server failed; see $LOG/server.log" >&2; tail -5 "$LOG/server.log" >&2; exit 1; }
  sleep 0.2
done
URL="http://127.0.0.1:$PORT/"
echo "[ai-codes] $URL"

if [ -n "${NO_BROWSER:-}" ] || [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  wait "$APP_PID" || true
  exit 0
fi
CHROME="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
[ -n "$CHROME" ] || { echo "[ai-codes] no Chromium found; open $URL yourself" >&2; wait "$APP_PID" || true; exit 0; }
mkdir -p "$PROFILE" && touch "$PROFILE/First Run"
setsid "$CHROME" --kiosk --noerrdialogs --disable-infobars --no-first-run --no-default-browser-check \
  --disable-session-crashed-bubble --disable-renderer-accessibility --password-store=basic \
  --autoplay-policy=no-user-gesture-required ${CHROME_FLAGS:-} \
  --user-data-dir="$PROFILE" "$URL" >"$LOG/browser.log" 2>&1 &
BROWSER_PID=$!
# Q / ESC on the page ends the server (POST /quit), Alt+F4 ends the browser; either way the other follows
wait -n "$APP_PID" "$BROWSER_PID" || true
exit 0
