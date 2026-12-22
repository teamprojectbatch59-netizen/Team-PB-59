#!/bin/sh
set -eu
cd "$(dirname "$0")"

# Keep the Mac environment separate when the project is shared with Windows.
venv=".venv-macos"
if [ ! -x "$venv/bin/python" ]; then
    if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        echo "Install Python 3.10 or newer, then run this launcher again." >&2
        exit 1
    fi
    python3 -m venv "$venv"
fi

if ! cmp -s requirements.txt "$venv/installed-requirements.txt"; then
    "$venv/bin/python" -m pip install -r requirements.txt
    cp requirements.txt "$venv/installed-requirements.txt"
fi

exec "$venv/bin/python" app.py
