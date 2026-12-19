#!/bin/bash
# Start the TexasGrid dashboard on macOS (also works on Linux). Save next to START_DEMO.cmd with LF line endings.
# Run:  bash start_mac.sh        Other port:  PORT=8770 bash start_mac.sh
set -eo pipefail
cd -P "$(dirname "$0")"
PORT="${PORT:-8765}"
URL="http://127.0.0.1:$PORT"

if [ ! -x .venv/bin/python ]; then
  echo "Run setup first:  bash setup_mac.sh"
  exit 1
fi
source .venv/bin/activate
export PYTHONPATH="$PWD/src"   # keeps working even if the folder was moved after setup

if "$PWD/.venv/bin/python" -c 'import socket,sys; sys.exit(socket.socket().connect_ex(("127.0.0.1", int(sys.argv[1]))))' "$PORT" 2>/dev/null; then
  echo "Port $PORT is already in use. The dashboard may already be running: $URL"
  echo "Stop the old one with Ctrl+C in its Terminal window, or use another port:  PORT=8770 bash start_mac.sh"
  exit 1
fi

echo "TexasGrid dashboard: $URL"
echo "Keep this window open. Press Ctrl+C to stop."
if [ "$(uname)" = "Darwin" ]; then
  (for _ in $(seq 1 60); do sleep 1; if curl -s -o /dev/null "$URL"; then open "$URL"; break; fi; done) &
fi
exec "$PWD/.venv/bin/python" -m uvicorn texasgrid.app:app --host 127.0.0.1 --port "$PORT"
