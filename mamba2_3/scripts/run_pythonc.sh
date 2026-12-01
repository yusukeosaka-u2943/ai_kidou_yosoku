#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${ORBIT_CONFIG:-configs/production_120s_no_search.json}"

if ! command -v pythonc >/dev/null 2>&1; then
  if [ -x /usr/local/bin/pythonc ]; then
    export PATH="/usr/local/bin:$PATH"
  else
    echo "Error: 'pythonc' command not found in PATH or /usr/local/bin/pythonc." >&2
    exit 1
  fi
fi

if ! command -v python >/dev/null 2>&1; then
  echo "Error: 'python' command not found. Activate your virtual environment first." >&2
  exit 1
fi

python -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else 1)' || {
  echo "Error: Activate your virtual environment before running pythonc." >&2
  exit 1
}

export ORBIT_PYTHONC_ACTIVE=1

usage() {
  cat <<'EOF'
Usage: ./scripts/run_pythonc.sh <stage> [args...]

Stages:
  prepare             Read-only configuration check
  inspect             Print configuration summary JSON
  build [jobs]        Build Fortran native executables under pythonc (default jobs=4)
  plan                Draw/verify cases and data coverage under pythonc
  collect             Run generation=0 collection under pythonc
  train [gen]         Train model for generation (default: 0) under pythonc
  dagger [gen]        Run self-rollout + retrain for generation (default: 1) under pythonc
  evaluate [gen]      Evaluate closed-loop performance for generation (default: 0) under pythonc
  verify              Verify saved run artifacts under pythonc
EOF
}

if [ $# -lt 1 ]; then
  usage
  exit 2
fi

STAGE="$1"
shift

cd "$PROJECT_DIR"

case "$STAGE" in
  prepare)
    exec pythonc -B scripts/prepare_run.py production "$@"
    ;;
  inspect)
    exec pythonc -B -m orbit_policy inspect --config "$CONFIG_PATH" "$@"
    ;;
  build)
    JOBS="${1:-4}"
    if [ $# -gt 0 ]; then shift; fi
    exec pythonc -B scripts/build_native_no_search.py --execute --jobs "$JOBS" "$@"
    ;;
  plan)
    exec pythonc -B -m orbit_policy plan --config "$CONFIG_PATH" --execute "$@"
    ;;
  collect)
    exec pythonc -B -m orbit_policy collect --config "$CONFIG_PATH" --execute "$@"
    ;;
  train)
    GEN="${1:-0}"
    if [ $# -gt 0 ]; then shift; fi
    exec pythonc -B -m orbit_policy train --config "$CONFIG_PATH" --generation "$GEN" --execute "$@"
    ;;
  dagger)
    GEN="${1:-1}"
    if [ $# -gt 0 ]; then shift; fi
    exec pythonc -B -m orbit_policy dagger --config "$CONFIG_PATH" --generation "$GEN" --execute "$@"
    ;;
  evaluate)
    GEN="${1:-0}"
    if [ $# -gt 0 ]; then shift; fi
    exec pythonc -B -m orbit_policy evaluate --config "$CONFIG_PATH" --generation "$GEN" --execute "$@"
    ;;
  verify)
    exec pythonc -B -m orbit_policy.verify_saved runs/production_120s_no_search_v5 "$@"
    ;;
  *)
    usage
    exit 2
    ;;
esac
