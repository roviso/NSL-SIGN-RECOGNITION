#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
    if ! command -v python3.11 >/dev/null; then
        echo "Python 3.11 is required. Install Python 3.11 and rerun this launcher."
        exit 1
    fi
    python3.11 -m venv .venv
fi
if ! cmp -s requirements-lock.txt .venv/installed-requirements.txt; then
    if command -v uv >/dev/null; then
        uv pip install --no-cache --python .venv/bin/python -r requirements-lock.txt
    else
        .venv/bin/python -m pip install --no-cache-dir -r requirements-lock.txt
    fi
    cp requirements-lock.txt .venv/installed-requirements.txt
fi
exec .venv/bin/python -u run.py "$@"
