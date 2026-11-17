#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
# Use the already activated environment; optionally activate the caller's path.
if [[ -n "${ORBIT_ENV_DIR:-}" ]]; then
  source "$ORBIT_ENV_DIR/bin/activate"
  export VIRTUAL_ENV="$ORBIT_ENV_DIR"
  export PATH="$ORBIT_ENV_DIR/bin:$PATH"
fi
py="${ORBIT_PYTHON:-python3}"
mode="${1:-plan}"
"$py" scripts/verify_position_update.py
case "$mode" in
  plan) "$py" scripts/prepare_run.py production ;;
  teachers)
    "$py" scripts/prepare_run.py production
    "$py" -m orbit_policy generate --config configs/production_64.json --allow-production ;;
  smoke)
    "$py" scripts/prepare_run.py smoke
    "$py" -m orbit_policy run --config configs/smoke.json
    "$py" -m orbit_policy.verify_saved runs/smoke_position_fd_19_v3 ;;
  production)
    config="${2:-configs/production_64.json}"
    "$py" -c 'from orbit_policy.config import load_config, require_training_choices; require_training_choices(load_config(__import__("sys").argv[1]))' "$config"
    "$py" scripts/prepare_run.py production --config "$config"
    "$py" -m orbit_policy run --config "$config" --allow-production
    "$py" -m orbit_policy.verify_saved runs/production_64_position_fd_19_v3_mamba_only ;;
  *) echo 'Use plan, teachers, smoke, or production' >&2; exit 2 ;;
esac
