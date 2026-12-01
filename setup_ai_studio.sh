#!/usr/bin/env bash
# Clone (or optionally update) DEEPX dx-all-suite so DX AI Studio is available.
#
# By default, checks existing dx-all-suite locations first and does NOTHING if
# DX AI Studio is already present (so an existing SDK checkout is never touched).
# When missing, clones https://github.com/DEEPX-AI/dx-all-suite.git (main branch)
# with shallow history + shallow submodules (~630 MB vs ~13 GB full history).
set -euo pipefail

REPO_URL="${DX_ALL_SUITE_REPO:-https://github.com/DEEPX-AI/dx-all-suite.git}"
BRANCH="${DX_ALL_SUITE_BRANCH:-main}"
TARGET_DIR="${DX_ALL_SUITE_DIR:-$HOME/dx-all-suite}"
EXPLICIT_DIR=false
DO_UPDATE=false
FULL_HISTORY=false

usage() {
    cat <<'EOF'
Usage: ./setup_ai_studio.sh [OPTIONS]

Ensures DEEPX dx-all-suite (including dx-ai-studio) is installed.
If an existing checkout is already found, this script exits without modifying it
unless --update is explicitly passed.

Options:
  --dir <PATH>      Clone destination (default: ~/dx-all-suite, or $DX_ALL_SUITE_DIR)
  --branch <NAME>   Git branch to clone (default: main, or $DX_ALL_SUITE_BRANCH)
  --repo <URL>      Git repository URL (default: https://github.com/DEEPX-AI/dx-all-suite.git)
  --update          Fast-forward update an existing clean checkout + submodules
  --full-history    Clone full git history instead of shallow (--depth 1)
  -h, --help        Show this help message

Environment variables:
  AI_STUDIO_DIR         Existing dx-ai-studio directory override
  DX_ALL_SUITE_DIR      Default dx-all-suite directory (default: ~/dx-all-suite)
  DX_ALL_SUITE_BRANCH   Default branch (default: main)
  DX_ALL_SUITE_REPO     Default repository URL
EOF
}

while (( $# )); do
    case "$1" in
        --dir)
            [ $# -ge 2 ] || { echo "Error: --dir requires a path" >&2; exit 1; }
            TARGET_DIR="$2"
            EXPLICIT_DIR=true
            shift 2
            ;;
        --branch)
            [ $# -ge 2 ] || { echo "Error: --branch requires a branch name" >&2; exit 1; }
            BRANCH="$2"
            shift 2
            ;;
        --repo)
            [ $# -ge 2 ] || { echo "Error: --repo requires a URL" >&2; exit 1; }
            REPO_URL="$2"
            shift 2
            ;;
        --update)
            DO_UPDATE=true
            shift
            ;;
        --full-history)
            FULL_HISTORY=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

find_existing_studio() {
    local candidates=()
    if [ -n "${AI_STUDIO_DIR:-}" ]; then
        candidates+=("${AI_STUDIO_DIR}")
    fi
    candidates+=("${TARGET_DIR}/dx-ai-studio")
    if [ "${EXPLICIT_DIR}" = false ]; then
        candidates+=(
            "$HOME/dx-all-suite/dx-ai-studio"
            "$HOME/m1/dx-all-suite/dx-ai-studio"
        )
    fi

    local cand
    for cand in "${candidates[@]}"; do
        if [ -x "${cand}/launcher.sh" ]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

if EXISTING_STUDIO="$(find_existing_studio)"; then
    echo "[setup_ai_studio] Found existing DX AI Studio: ${EXISTING_STUDIO}"
    if [ "${DO_UPDATE}" = false ]; then
        echo "[setup_ai_studio] Already installed. Pass --update to pull latest changes."
        exit 0
    fi

    SUITE_ROOT="$(git -C "${EXISTING_STUDIO}" rev-parse --show-toplevel 2>/dev/null || true)"
    if [ -z "${SUITE_ROOT}" ]; then
        echo "[setup_ai_studio] Warning: ${EXISTING_STUDIO} is not inside a git repository; cannot --update." >&2
        exit 1
    fi

    if [ -n "$(git -C "${SUITE_ROOT}" status --porcelain --untracked-files=no)" ]; then
        echo "[setup_ai_studio] Refusing to update ${SUITE_ROOT}: tracked files have uncommitted changes." >&2
        echo "[setup_ai_studio] Commit or stash your local changes first, then retry --update." >&2
        exit 1
    fi

    echo "[setup_ai_studio] Updating ${SUITE_ROOT} (branch: ${BRANCH}) ..."
    git -C "${SUITE_ROOT}" fetch origin "${BRANCH}"
    git -C "${SUITE_ROOT}" checkout "${BRANCH}"
    git -C "${SUITE_ROOT}" pull --ff-only origin "${BRANCH}"
    if [ "${FULL_HISTORY}" = true ]; then
        git -C "${SUITE_ROOT}" submodule update --init --recursive
    else
        git -C "${SUITE_ROOT}" submodule update --init --recursive --depth 1
    fi
    echo "[setup_ai_studio] Update complete: ${EXISTING_STUDIO}"
    exit 0
fi

if ! command -v git >/dev/null 2>&1; then
    echo "[setup_ai_studio] Error: git is not installed. Run: sudo apt-get install -y git" >&2
    exit 1
fi

if [ -e "${TARGET_DIR}" ]; then
    if [ ! -d "${TARGET_DIR}" ]; then
        echo "[setup_ai_studio] Error: ${TARGET_DIR} exists and is not a directory." >&2
        exit 1
    fi
    if [ -n "$(ls -A "${TARGET_DIR}" 2>/dev/null)" ]; then
        echo "[setup_ai_studio] Error: ${TARGET_DIR} already exists and is not empty (missing dx-ai-studio/launcher.sh)." >&2
        echo "[setup_ai_studio] Remove it or specify another directory with --dir <PATH>." >&2
        exit 1
    fi
fi

CREATED_DIR=false
cleanup_on_failure() {
    local rc=$?
    if [ "${rc}" -ne 0 ] && [ "${CREATED_DIR}" = true ] && [ -d "${TARGET_DIR}" ]; then
        echo "[setup_ai_studio] Clone failed; cleaning up incomplete directory ${TARGET_DIR} ..." >&2
        rm -rf "${TARGET_DIR}"
    fi
}
trap cleanup_on_failure EXIT

if [ ! -e "${TARGET_DIR}" ]; then
    mkdir -p "$(dirname "${TARGET_DIR}")"
    CREATED_DIR=true
fi

echo "========================================"
echo "Cloning DEEPX dx-all-suite (for DX AI Studio)"
echo "  Repo   : ${REPO_URL}"
echo "  Branch : ${BRANCH}"
echo "  Target : ${TARGET_DIR}"
echo "========================================"

CLONE_ARGS=(
    --branch "${BRANCH}"
    --single-branch
    --recurse-submodules
)
if [ "${FULL_HISTORY}" = false ]; then
    CLONE_ARGS+=(--depth 1 --shallow-submodules)
fi

git clone "${CLONE_ARGS[@]}" "${REPO_URL}" "${TARGET_DIR}"

if [ ! -f "${TARGET_DIR}/dx-ai-studio/launcher.sh" ]; then
    echo "[setup_ai_studio] Error: cloned repository does not contain dx-ai-studio/launcher.sh" >&2
    exit 1
fi
chmod +x "${TARGET_DIR}/dx-ai-studio/launcher.sh"

CREATED_DIR=false
echo "[setup_ai_studio] Ready: ${TARGET_DIR}/dx-ai-studio"
