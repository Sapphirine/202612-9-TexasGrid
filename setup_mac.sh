#!/bin/bash
# TexasGrid setup for macOS (also works on Linux). Save next to SETUP.cmd with LF line endings.
# Run:  bash setup_mac.sh        Safe to run again at any time.
set -euo pipefail
cd -P "$(dirname "$0")"

is_311() { "$1" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' >/dev/null 2>&1; }

if ! is_311 .venv/bin/python; then
  PY=""
  for candidate in python3.11 /opt/homebrew/bin/python3.11 /usr/local/bin/python3.11; do
    if is_311 "$candidate"; then PY="$candidate"; break; fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3.11 was not found (this project needs exactly 3.11, not 3.12 or newer)."
    echo "Install it, then run this script again:"
    echo "  brew install python@3.11          (Homebrew itself: https://brew.sh)"
    echo "  or the macOS installer for 3.11.9 from https://www.python.org/downloads/release/python-3119/"
    exit 1
  fi
  if [ -e .venv ]; then echo "Rebuilding .venv (it was copied from Windows or is not Python 3.11)."; fi
  "$PY" -m venv --clear .venv
fi

.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -c 'import texasgrid.app; print("Import check passed.")'
echo "Setup complete. Start the dashboard with:  bash start_mac.sh"
