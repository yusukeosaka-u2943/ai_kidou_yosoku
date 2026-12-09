#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-check}" == --help || "${1:-check}" == -h ]]; then
  echo "Usage: bash scripts/run_blockwise.sh check | all --execute"; exit 0
fi
ORBIT_MODE="${1:-check}"
if [[ "$ORBIT_MODE" != check && "$ORBIT_MODE" != all ]]; then echo "Unknown mode" >&2; exit 2; fi
if [[ "$ORBIT_MODE" == all && "${2:-}" != --execute ]]; then echo "all starts real work; --execute required" >&2; exit 2; fi
cd "$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ORBIT_ACTIVE_PYTHON="${ORBIT_PYTHON:-$(type -P python || type -P python3)}"
export ORBIT_PYTHON="$("$ORBIT_ACTIVE_PYTHON" -c 'import sys; sys.prefix != sys.base_prefix or sys.exit("Activate the existing virtual environment"); print(sys.executable)')"
ORBIT_CONFIG="configs/production_50s.json"
echo "0: RAID, configuration and capacity (no archive prompt)"
"$ORBIT_PYTHON" -B scripts/check_raid_storage.py
"$ORBIT_PYTHON" -B -m orbit_policy inspect --config "$ORBIT_CONFIG"
"$ORBIT_PYTHON" -B -m orbit_policy.storage_cli space-check --config "$ORBIT_CONFIG"
if [[ "$ORBIT_MODE" == check ]]; then exit 0; fi
ORBIT_NAMESPACE="/mnt/raid5data/ai_kidou_yosoku/mamba2_DAgger_1/blockwise_dagger_v4"
mkdir -p "$ORBIT_NAMESPACE/logs"
ORBIT_LOG="$(mktemp "$ORBIT_NAMESPACE/logs/all-XXXXXXXX.log")"
exec > >(tee -a "$ORBIT_LOG") 2>&1
echo "1: Dedicated BLOCK reset-v2 native build"
"$ORBIT_PYTHON" -B scripts/build_native_50s.py --execute --jobs "${ORBIT_BUILD_JOBS:-4}"
echo "2: Persisted fixed case plan"
"$ORBIT_PYTHON" -B -m orbit_policy plan --config "$ORBIT_CONFIG" --execute
echo "3: Each 2000-case block: collect -> initial train -> DAgger -> post train; no old-block replay or final cumulative fit"
"$ORBIT_PYTHON" -B -m orbit_policy run-all --config "$ORBIT_CONFIG" --execute
echo "4: Saved artifact verification"
"$ORBIT_PYTHON" -B -m orbit_policy.verify_saved "$ORBIT_NAMESPACE/runs/production_200000_100_100_blockwise"
