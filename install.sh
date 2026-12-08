#!/usr/bin/env sh
# Universal one-line installer for LK · LocalKoder (macOS & Linux)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/AnassKartit/localkoder/main/install.sh | sh
#   ./install.sh --local /path/to/localkoder
set -eu

PKG_SPEC="localkoder"
EDITABLE=""

while [ $# -gt 0 ]; do
    case "$1" in
        --local)
            PKG_SPEC="${2:-.}"
            EDITABLE="-e"
            shift 2
            ;;
        --version)
            PKG_SPEC="localkoder==${2}"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

BIN_DIR="${HOME}/.local/bin"
VENV_DIR="${HOME}/.localkoder/venv"
mkdir -p "${BIN_DIR}"

printf "\n◆ Installing LK · LocalKoder (%s)...\n" "${PKG_SPEC}"

if command -v uv >/dev/null 2>&1; then
    printf "  Using uv tool (isolated environment)...\n"
    if [ -n "${EDITABLE}" ]; then
        uv tool install --force --editable "${PKG_SPEC}"
    else
        uv tool install --force --upgrade "${PKG_SPEC}"
    fi
elif command -v pipx >/dev/null 2>&1; then
    printf "  Using pipx (isolated environment)...\n"
    if [ -n "${EDITABLE}" ]; then
        pipx install --force --editable "${PKG_SPEC}"
    else
        pipx install --force "${PKG_SPEC}"
    fi
else
    PY=""
    for cand in python3.13 python3.12 python3.11 python3.10 python3; do
        if command -v "${cand}" >/dev/null 2>&1; then
            if "${cand}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
                PY="${cand}"
                break
            fi
        fi
    done
    if [ -z "${PY}" ]; then
        printf "  Error: Python 3.10+ is required. Install Python or uv (https://astral.sh/uv) and retry.\n" >&2
        exit 1
    fi
    printf "  Creating isolated venv at %s (%s)...\n" "${VENV_DIR}" "${PY}"
    "${PY}" -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --quiet --upgrade pip
    if [ -n "${EDITABLE}" ]; then
        "${VENV_DIR}/bin/pip" install --quiet -e "${PKG_SPEC}"
    else
        "${VENV_DIR}/bin/pip" install --quiet --upgrade "${PKG_SPEC}"
    fi
    ln -sf "${VENV_DIR}/bin/lk" "${BIN_DIR}/lk"
    ln -sf "${VENV_DIR}/bin/localkoder" "${BIN_DIR}/localkoder"
fi

case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *)
        printf "\n  Add ~/.local/bin to your PATH:\n"
        printf "    export PATH=\"%s:\$PATH\"\n" "${BIN_DIR}"
        ;;
esac

printf "\n✓ LK · LocalKoder installed! Try:\n"
printf "    lk --version\n"
printf "    lk run gemma4-26b --web         # one-shot Gemma 4 QAT 4-bit + WebChat\n"
printf "    lk run medgemma2-26b --web      # one-shot MedGemma 2 scanner/audio studio\n"
printf "    lk compat gemma                 # 4D fit & tok/s for your Mac/GPU\n"
printf "    lk web --yolo                   # ~42MB multimodal WebChat + OpenAI /v1 gateway\n\n"
