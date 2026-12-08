"""Pure path/provenance boundary for the isolated 50-second experiment."""
from pathlib import Path
from .io import fingerprint
PROJECT_ROOT=Path(__file__).resolve().parents[1]
REFERENCE_ROOT=PROJECT_ROOT.parent/"mamba2_2"

def ensure_output_path(path):
    path=Path(path).resolve()
    if path==PROJECT_ROOT or not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"writes must stay inside the new project: {path}")
    return path

def native_identity(sim):
    row=sim.manifests[-1]
    if row.get("backend")=="analytic_mock_TEST_ONLY":return fingerprint(row)
    return fingerprint({k:row.get(k) for k in ("exe_sha256","input_sha256","resources","initial_state_si","epoch_utc","transport_provenance")})
