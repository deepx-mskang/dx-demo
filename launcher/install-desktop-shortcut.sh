#!/usr/bin/env bash
# Install a clickable desktop shortcut (and app menu entry) for the DEEPX AI Demo Launcher.
#
#   ./install-desktop-shortcut.sh           create/update Desktop + Applications shortcuts
#   ./install-desktop-shortcut.sh --remove  remove installed shortcuts
set -euo pipefail

LAUNCHER_DIR="$(cd "$(dirname "$0")" && pwd -P)"
RUN_SCRIPT="${LAUNCHER_DIR}/run.sh"
APPS_DIR="${HOME}/.local/share/applications"
APP_FILE="${APPS_DIR}/dx-launcher.desktop"

resolve_desktop_dir() {
    local d=""
    if command -v xdg-user-dir >/dev/null 2>&1; then
        d="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
    fi
    if [ -z "${d}" ] || [ "${d}" = "${HOME}" ]; then
        if [ -d "${HOME}/Desktop" ]; then
            d="${HOME}/Desktop"
        elif [ -d "${HOME}/desktop" ]; then
            d="${HOME}/desktop"
        else
            d="${HOME}/Desktop"
        fi
    fi
    echo "${d}"
}

DESKTOP_DIR="$(resolve_desktop_dir)"
DESKTOP_FILE="${DESKTOP_DIR}/dx-launcher.desktop"

case "${1:-}" in
    --remove)
        rm -f "${DESKTOP_FILE}" "${APP_FILE}"
        echo "Desktop shortcut removed."
        exit 0
        ;;
    "")
        ;;
    -h|--help)
        echo "Usage: $0 [--remove]"
        exit 0
        ;;
    *)
        echo "Unknown argument: $1" >&2
        echo "Usage: $0 [--remove]" >&2
        exit 64
        ;;
esac

if [ ! -x "${RUN_SCRIPT}" ]; then
    chmod +x "${RUN_SCRIPT}" 2>/dev/null || true
fi

ICON_PATH="${LAUNCHER_DIR}/res/dx-m1.jpg"
if [ ! -f "${ICON_PATH}" ]; then
    ICON_PATH="${LAUNCHER_DIR}/res/deepx-logo-white.png"
fi

write_entry() {
    local dest="$1"
    cat > "${dest}" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=DEEPX AI Demo Launcher
Name[ko]=DEEPX AI 데모 런처
Comment=Launch the DEEPX DX-M1 AI Demo Launcher
Comment[ko]=DEEPX DX-M1 AI 데모 런처 실행
Exec=/bin/bash -lc "mkdir -p '${HOME}/logs/launcher'; '${RUN_SCRIPT}' >> '${HOME}/logs/launcher/launcher.log' 2>&1"
Path=${LAUNCHER_DIR}
Icon=${ICON_PATH}
Terminal=false
Categories=Utility;
StartupNotify=true
EOF
    chmod 755 "${dest}"
}

mkdir -p "${APPS_DIR}"
write_entry "${APP_FILE}"
echo "Installed app menu entry: ${APP_FILE}"

mkdir -p "${DESKTOP_DIR}"
write_entry "${DESKTOP_FILE}"
# Mark trusted on Ubuntu/GNOME desktops so double-click launches immediately
# without requiring "Right-click -> Allow Launching".
if command -v gio >/dev/null 2>&1; then
    gio set "${DESKTOP_FILE}" metadata::trusted true 2>/dev/null || true
fi
echo "Installed desktop shortcut: ${DESKTOP_FILE}"
