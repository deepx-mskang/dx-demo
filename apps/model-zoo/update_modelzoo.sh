#!/usr/bin/env bash
set -euo pipefail

# Download the latest Model Zoo page as DX_ModelZoo_<YYYYMMDD>.html and repoint
# the DX_ModelZoo_latest.html symlink at it - run_modelzoo.sh opens that symlink.
#
# By default, fetches the standalone Model Zoo HTML embedded in
# https://developer.deepx.ai/modelzoo/ (via the #dx-modelzoo-frame iframe),
# falling back to https://developer.deepx.ai/wp-content/uploads/modelzoo.html.
# Set DX_MODELZOO_URL to override with a direct HTML URL (e.g. internal publish API).

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PORTAL_URL="https://developer.deepx.ai/modelzoo/"
FALLBACK_URL="https://developer.deepx.ai/wp-content/uploads/modelzoo.html"
DEST="${APP_DIR}/DX_ModelZoo_$(date +%Y%m%d).html"
TMP_FILE="$(mktemp "${APP_DIR}/.DX_ModelZoo.XXXXXX.tmp")"
trap 'rm -f "${TMP_FILE}"' EXIT

fetch_url() {
    local url="$1"
    local out="$2"
    local curl_opts=(-fsSL --connect-timeout 15 --max-time 60)
    local wget_opts=(-q --timeout=30 -O "${out}")

    # Internal devops.dpx.ai endpoints use DEEPX's internal CA.
    if [[ "${DX_MODELZOO_INSECURE:-0}" == "1" || "${url}" == *".devops.dpx.ai"* ]]; then
        curl_opts+=(-k)
        wget_opts+=(--no-check-certificate)
    fi

    if command -v curl >/dev/null 2>&1; then
        curl "${curl_opts[@]}" -o "${out}" "${url}"
    else
        wget "${wget_opts[@]}" "${url}"
    fi
}

resolve_source_url() {
    if [[ -n "${DX_MODELZOO_URL:-}" ]]; then
        echo "${DX_MODELZOO_URL}"
        return 0
    fi

    local portal_html=""
    if portal_html="$(fetch_url "${PORTAL_URL}" - 2>/dev/null || true)"; then
        local iframe_src
        iframe_src="$(printf '%s' "${portal_html}" \
            | grep -oE '<iframe[^>]*id="dx-modelzoo-frame"[^>]*src="[^"]+"' \
            | sed -E 's/.*src="([^"]+)".*/\1/' \
            | head -n 1 || true)"
        if [[ -n "${iframe_src}" ]]; then
            echo "${iframe_src}"
            return 0
        fi
    fi

    echo "${FALLBACK_URL}"
}

URL="$(resolve_source_url)"
echo "Downloading Model Zoo from: ${URL}"
fetch_url "${URL}" "${TMP_FILE}"

# Verify we got a non-empty standalone HTML document before replacing latest.
if [[ ! -s "${TMP_FILE}" ]] || ! grep -qiE '<!doctype html|<html' "${TMP_FILE}"; then
    echo "Error: downloaded file does not appear to be valid HTML." >&2
    exit 1
fi

mv -f "${TMP_FILE}" "${DEST}"
chmod 0644 "${DEST}"
ln -sfn "$(basename "${DEST}")" "${APP_DIR}/DX_ModelZoo_latest.html"

echo "Saved $(basename "${DEST}") ($(stat -c %s "${DEST}") bytes)"
echo "DX_ModelZoo_latest.html -> $(basename "${DEST}")"
