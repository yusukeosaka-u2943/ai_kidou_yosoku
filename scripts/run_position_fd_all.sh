#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export ORBIT_ENV_DIR="${ORBIT_ENV_DIR:-$HOME/venvs/ai_kidou_yosoku/.venv}"
source "$ORBIT_ENV_DIR/bin/activate"
export VIRTUAL_ENV="$ORBIT_ENV_DIR"
export PATH="$ORBIT_ENV_DIR/bin:$HOME/.local/bin:$PATH"
export ORBIT_PYTHON="$ORBIT_ENV_DIR/bin/python"
hash -r
py="$ORBIT_PYTHON"
cd "$root"
echo '0: Existing environment and transfer verification'
"$py" --version
"$py" scripts/verify_position_update.py
"$py" -c 'from orbit_policy.config import load_config, require_training_choices; require_training_choices(load_config("configs/production_64.json"))'
echo '1: Fresh Fortran build, or verification of the matching existing build'
"$py" scripts/ensure_position_build.py --jobs "${BUILD_JOBS:-4}"
echo '2: Official Mamba-2 GPU forward/backward preflight (19 features)'
"$py" - <<'PYCODE'
import numpy
import torch
from orbit_policy.config import load_config
from orbit_policy.models import SignedSPolicy
c=load_config('configs/production_64.json')
m=SignedSPolicy(c['model']).to(c['model']['device'])
y=m(torch.zeros(2,60,19,device=c['model']['device']))
assert torch.isfinite(y).all()
y.square().mean().backward()
assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
print('Official GPU forward/backward passed')
PYCODE
echo '3: Real-Fortran smoke run, h=3 and delta=1 m'
bash scripts/run_position_fd_19.sh smoke
"$py" scripts/prepare_h3_resume.py --config configs/production_64.json

echo '4: Initial teachers (100 cases)'
bash scripts/run_position_fd_19.sh teachers
echo '5: Validation finite-difference diagnostics for the selected values'
# A fresh directory preserves prior diagnostics when this script is restarted.
diagnostics="$("$py" -c 'from pathlib import Path; import tempfile; Path("checks").mkdir(exist_ok=True); print(tempfile.mkdtemp(prefix="position_h3_delta1_",dir="checks"))')"
# diagnose_position creates its own output directory.
diagnostics="$diagnostics/report"
"$py" -m orbit_policy.diagnose_position --config configs/production_64.json \
  --output "$diagnostics" --cases 15 --points 16 --deltas 1 --widths 3
"$py" scripts/check_position_diagnostics.py --config configs/production_64.json \
  --report "$diagnostics/diagnostics.json"
echo '6: Mamba-2-only training, added train-case collection, retraining, evaluation and saved-result verification'
bash scripts/run_position_fd_19.sh production configs/production_64.json
echo 'Completed: runs/production_64_position_fd_19_v3_mamba_only'
