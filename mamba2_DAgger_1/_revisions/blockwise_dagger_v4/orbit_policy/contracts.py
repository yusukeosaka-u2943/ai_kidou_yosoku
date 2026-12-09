"""Write boundaries for isolated code and explicitly mounted RAID namespace."""
from pathlib import Path
from .io import fingerprint
PROJECT_ROOT=Path(__file__).resolve().parents[1]
SOURCE_PROJECT_ROOT=PROJECT_ROOT.parents[1]
REFERENCE_ROOT=SOURCE_PROJECT_ROOT.parent/"mamba2_2"
RAID_ROOT=Path("/mnt/raid5data/ai_kidou_yosoku")
RAID_NAMESPACE=RAID_ROOT/"mamba2_DAgger_1/blockwise_dagger_v4"
EXPECTED_RAID_MOUNT=Path("/mnt/raid5data")

def ensure_output_path(path):
    path=Path(path).resolve()
    if path!=PROJECT_ROOT and path.is_relative_to(PROJECT_ROOT):return path
    if path.is_relative_to(RAID_NAMESPACE):
        from .raid_storage import validate_raid
        validate_raid(path,root=RAID_ROOT,expected_mount=str(EXPECTED_RAID_MOUNT))
        return path
    raise ValueError(f"writes must stay inside isolated revision or explicit RAID namespace: {path}")

def native_identity(sim):
    row=sim.manifests[-1]
    if row.get("backend")=="analytic_mock_TEST_ONLY":return fingerprint(row)
    return fingerprint({k:row.get(k) for k in ("exe_sha256","input_sha256","resources","initial_state_si","epoch_utc","transport_provenance")})
