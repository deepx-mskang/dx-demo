#!/usr/bin/env bash
# Start this launcher at login: write ~/.config/autostart/dx-launcher.desktop pointing at this
# copy of the launcher, wherever it is. Its output goes to ~/logs/launcher/launcher.log.
#
#   ./install-autostart.sh                 start in the mode it was last in (window or full screen)
#   ./install-autostart.sh --fullscreen    always start in full screen (a booth)
#   ./install-autostart.sh --remove        undo
#
# Either way it starts in English (--language en); the language menu still changes it until the
# next start. LAUNCHER_LANGUAGE=ko ./install-autostart.sh starts in another one,
# LAUNCHER_LANGUAGE= keeps the last one.
#
# The entry has the same name as the one of the older ~/dx-llm/launcher, so it replaces it
# (one launcher at login); a different existing entry is kept as dx-launcher.desktop.bak.
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd -P)"
target="$HOME/.config/autostart/dx-launcher.desktop"

mode=""
case "${1:-}" in
  --remove)
    rm -f "$target"
    echo "autostart removed: $target"
    exit 0 ;;
  --fullscreen) mode=" --fullscreen" ;;
  "") ;;
  *) echo "usage: $0 [--fullscreen | --remove]" >&2; exit 64 ;;
esac

lang="${LAUNCHER_LANGUAGE-en}"   # not LANGUAGE: that is the locale (en_US.UTF-8)
[ -n "$lang" ] && mode="$mode --language $lang"

mkdir -p "$HOME/.config/autostart" "$HOME/logs/launcher"
if [ -e "$target" ] && ! grep -qF "'$dir/run.sh'" "$target"; then
  cp "$target" "$target.bak"
  echo "kept the previous entry as $target.bak:"
  grep '^Exec=' "$target.bak" | sed 's/^/  /'
fi

# sleep 5: let the desktop come up first; mkdir: ~/logs may have been cleaned since
cat > "$target" <<EOF
[Desktop Entry]
Type=Application
Name=DEEPX Demo Launcher
Comment=Start the DEEPX demo launcher at login
Exec=/bin/bash -lc "mkdir -p '$HOME/logs/launcher'; sleep 5; '$dir/run.sh'$mode >> '$HOME/logs/launcher/launcher.log' 2>&1"
X-GNOME-Autostart-enabled=true
Terminal=false
EOF
echo "autostart: $target -> $dir/run.sh$mode"

# a demo set to start at login as well would take the board before anyone picks one here
for other in "$HOME"/.config/autostart/vlm-demo.desktop; do
  [ -e "$other" ] && echo "note: $other also starts at login (the VLM demo); remove it to start from the launcher only"
done
exit 0
