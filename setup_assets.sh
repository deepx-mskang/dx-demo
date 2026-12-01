#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE_DIR="$REPO_ROOT/workspace"
ASSETS_VERSION="v2"
ARCHIVE_NAME="demo_assets_${ASSETS_VERSION}.tar.gz"
ASSETS_URL="${DX_DEMOS_ASSETS_URL:-https://cs.deepx.ai/_deepx_fae_archive/demo_application/${ARCHIVE_NAME}}"
CACHE_DIR="$REPO_ROOT/.cache"
TAR_FILE="$CACHE_DIR/${ARCHIVE_NAME}"
VERSION_FILE="$WORKSPACE_DIR/.assets_version"

usage() {
    echo "Usage: $0 [--force] [--help]"
    echo "Downloads and extracts demo models and videos (${ASSETS_VERSION}) into workspace/."
    echo "  --force   Force re-download and extraction even if workspace matches ${ASSETS_VERSION}"
    echo ""
    echo "Environment:"
    echo "  DX_DEMOS_ASSETS_URL   Override download URL (default: ${ASSETS_URL})"
}

FORCE=false
while (( $# )); do
    case "$1" in
        --force) FORCE=true; shift;;
        --help|-h) usage; exit 0;;
        *) echo "Unknown option: $1"; usage; exit 1;;
    esac
done

INSTALLED_VERSION=""
if [ -f "$VERSION_FILE" ]; then
    INSTALLED_VERSION="$(tr -d '[:space:]' < "$VERSION_FILE")"
fi

if [ "$FORCE" = false ] \
    && [ -d "$WORKSPACE_DIR/models" ] \
    && [ -d "$WORKSPACE_DIR/videos" ] \
    && [ "$INSTALLED_VERSION" = "$ASSETS_VERSION" ]; then
    echo "Assets (${ASSETS_VERSION}) already exist in workspace/. Use --force to overwrite."
    exit 0
fi

echo "========================================"
if [ -d "$WORKSPACE_DIR/models" ] || [ -d "$WORKSPACE_DIR/videos" ]; then
    echo "Updating Demo Assets (${INSTALLED_VERSION:-unversioned} -> ${ASSETS_VERSION})"
else
    echo "Downloading Demo Assets (${ASSETS_VERSION})"
fi
echo "========================================"

mkdir -p "$CACHE_DIR"
mkdir -p "$WORKSPACE_DIR"

if [ "$FORCE" = true ] || [ ! -f "$TAR_FILE" ]; then
    echo "Downloading from $ASSETS_URL ..."
    TMP_TAR="${TAR_FILE}.part"
    rm -f "$TMP_TAR"
    if command -v wget &> /dev/null; then
        wget -O "$TMP_TAR" "$ASSETS_URL"
    elif command -v curl &> /dev/null; then
        curl -fL --retry 3 --retry-delay 2 -o "$TMP_TAR" "$ASSETS_URL"
    else
        echo "Error: Neither wget nor curl found. Please install one of them." >&2
        exit 1
    fi
    mv "$TMP_TAR" "$TAR_FILE"
else
    echo "Using cached archive: $TAR_FILE"
fi

echo "Extracting assets to workspace/ ..."
# Extract cleanly into a staging directory first so an interrupted extract does not
# leave workspace/ half-updated, then swap into workspace/.
STAGE_DIR="$(mktemp -d "${WORKSPACE_DIR}/.stage.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

TOP_LEVEL_DIRS="$(tar -tzf "$TAR_FILE" | awk -F/ '{print $1}' | sort -u)"
if [ "$TOP_LEVEL_DIRS" = "workspace" ]; then
    tar -xzf "$TAR_FILE" -C "$STAGE_DIR" --strip-components=1
else
    tar -xzf "$TAR_FILE" -C "$STAGE_DIR"
fi

if [ ! -d "$STAGE_DIR/models" ] || [ ! -d "$STAGE_DIR/videos" ]; then
    echo "Error: Unexpected archive layout. Expected models/ and videos/ directories." >&2
    exit 1
fi

rm -rf "$WORKSPACE_DIR/models" "$WORKSPACE_DIR/videos" "$WORKSPACE_DIR/assets"
mv "$STAGE_DIR/models" "$WORKSPACE_DIR/models"
mv "$STAGE_DIR/videos" "$WORKSPACE_DIR/videos"
if [ -d "$STAGE_DIR/assets" ]; then
    mv "$STAGE_DIR/assets" "$WORKSPACE_DIR/assets"
fi

printf '%s\n' "$ASSETS_VERSION" > "$VERSION_FILE"
rm -rf "$STAGE_DIR"
trap - EXIT

echo "Done! Assets (${ASSETS_VERSION}) are ready in $WORKSPACE_DIR"
