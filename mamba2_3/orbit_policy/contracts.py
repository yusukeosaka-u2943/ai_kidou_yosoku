"""Pure schema/path/native-identity contract. Import has no filesystem effects."""
from pathlib import Path
from . import SCHEMA
from .io import fingerprint
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = PROJECT_ROOT.parent / "mamba2_2"
NATIVE_ID_KEYS = ("exe_sha256","input_sha256","resources","initial_state_si","epoch_utc","transport_provenance")

def ensure_output_path(path):
    target = Path(path).resolve()
    if not target.is_relative_to(PROJECT_ROOT) or target == PROJECT_ROOT:
        raise ValueError(f"output must stay in the new project: {target}")
    return target

def native_identity(sim):
    manifest=sim.manifests[-1]
    if manifest.get("backend")=="analytic_mock_TEST_ONLY":
        return fingerprint(manifest)
    return fingerprint({key:manifest.get(key) for key in NATIVE_ID_KEYS})
