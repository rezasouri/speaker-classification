#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "This release supports Linux x86_64." >&2
    exit 1
fi
missing=()
for command in git curl ffmpeg ffprobe; do
    command -v "$command" >/dev/null || missing+=("$command")
done
if (( ${#missing[@]} )); then
    echo "Missing tools: ${missing[*]}. On Debian/Ubuntu run: sudo apt install git curl ffmpeg" >&2
    exit 1
fi
export PATH="$PWD/.tools/bin:$PATH"
if ! command -v uv >/dev/null; then
    command -v python3 >/dev/null || { echo "Install uv or Python 3 with venv" >&2; exit 1; }
    python3 -m venv .tools
    .tools/bin/python -m pip install uv==0.13.9
fi
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
uv sync --locked --no-dev --python 3.12
.venv/bin/python scripts/setup_models.py --production
.venv/bin/python scripts/launch.py --check
