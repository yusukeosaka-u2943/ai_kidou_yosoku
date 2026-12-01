#!/usr/bin/env bash
set -euo pipefail

TOOL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${ORBIT_PROJECT:-$HOME/ai_kidou_yosoku/mamba2_3}"

if ! command -v pythonc >/dev/null 2>&1; then
  if [ -x /usr/local/bin/pythonc ]; then
    export PATH="/usr/local/bin:$PATH"
  else
    echo "Error: pythonc is missing; activate the original 110 environment." >&2
    exit 1
  fi
fi
python -B -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else 1)' || {
  echo "Error: activate the original virtual environment first." >&2
  exit 1
}
cd "$PROJECT_DIR"
python -B -m unittest discover -s "$TOOL_DIR" -p 'test_*.py' -v
export ORBIT_PYTHONC_ACTIVE=1
exec pythonc -B "$TOOL_DIR/run_all_110.py" --execute "$@"
