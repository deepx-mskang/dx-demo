#!/usr/bin/env bash
# close-browser.sh <profile dir> — the "Stop" of a kiosk demo: close the browser that runs with
# that --user-data-dir, the way Alt+F4 would. The demo's own start script, waiting on that
# browser, then ends the app and its model server itself, so the NPU is freed cleanly.
#
# Why not the demo's stop.sh: a web app that streams video to its page (fall_demo's MJPEG
# /stream) does not exit on SIGTERM while the browser keeps that stream open; closing the
# browser drops the stream first.
#
#   close-browser.sh ~/.fall-demo-chrome
set -uo pipefail
PROFILE="${1:?usage: $0 <browser profile dir>}"
case "$PROFILE" in "~"*) PROFILE="$HOME${PROFILE#\~}" ;; esac

pids=""
for p in $(pgrep -f -- "--user-data-dir=$PROFILE" 2>/dev/null); do
    case "$(cat /proc/"$p"/comm 2>/dev/null)" in chrom*|google-chrome*) pids="$pids $p" ;; esac
done
if [ -z "$pids" ]; then
    echo "[close-browser] no browser with the profile $PROFILE"
    exit 0
fi
kill -TERM $pids 2>/dev/null
echo "[close-browser] closed the browser ($PROFILE); the demo is shutting down"
