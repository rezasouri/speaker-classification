#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "$0")" && pwd)"
if [[ ! -x "$project/.venv/bin/python" ]]; then
    echo "Run $project/install.sh first." >&2
    exit 1
fi
exec "$project/.venv/bin/python" "$project/scripts/launch.py" "$@"
