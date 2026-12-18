#!/bin/bash
# Download every listed ERCOT node report that is not archived yet and add it to the node archive.
# Run:  bash capture_mac.sh      The dashboard can stay open in another Terminal window while this runs.
set -eo pipefail
cd -P "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "Run setup first:  bash setup_mac.sh"
  exit 1
fi
export PYTHONPATH="$PWD/src"   # keeps working even if the folder was moved after setup

echo "Downloading the ERCOT reports that are not archived yet."
echo "ERCOT lists a report for about seven days. After a week without a capture this takes about ten minutes."
exec "$PWD/.venv/bin/python" -m texasgrid.nodes --capture
