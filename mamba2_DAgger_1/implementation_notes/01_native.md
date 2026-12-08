# 01 — Native transport and 50-second control holding

Scope: only orbit_policy/native.py, history_mlp/simulator.py,
tests/units/test_native.py, and this note were edited by specialist 1.

## API and physical boundary

- propagate_interval(sim,t0,t1,state,S,sample_interval_sec=1) returns each
  integer endpoint t0+1 through t1 as [N,6] GCRF SI states, excluding t0.
- Default propagation calls the unchanged explicit one-second native solver
  repeatedly. A 50-second control interval sends the same signed absolute S on
  all 50 calls. There is no clipping, sign/range restriction, multiplication by
  previous S, or S generation at the terminal empty interval.
- Every request receives complete explicit time and an independent six-value
  state. Candidate requests cannot mutate the caller's state. A failed native
  candidate discards its transport; the next candidate reopens a transport and
  starts at the caller's supplied state/time.
- The preexisting optional BLOCK sampled protocol is permitted only after an
  explicit native.sampled_propagation=true plus matching build dense_protocol.
  Otherwise the existing one-second path is always used. No new Fortran ABI.
- Feature transport remains FEATURES/HISTORY_MLP_FEATURES with 14 transport
  values for the existing dtm-current-state-19-v3 feature assembly. Existing
  state units, conversion /1000 on send and *1000 on receive, UT1/ITRF/weather
  conversion, force flags, wind choice, epoch and CERES month rule remain.
- NRLMSIS2.1 spelling is normalized to the case-sensitive native identifier
  nrlmsis2.1. Raw DTM densities must be positive and finite; effective DTM
  density must equal absolute S times raw density, including S<=0.
- No physical Fortran source or native build file was edited or executed.
  Transport provenance continues to SHA256 native_pool.py, simulator.py and
  the existing two Fortran bridge files before opening a process.

## Storage and lifecycle

- Work roots are checked with contracts.ensure_output_path. Each simulator
  creates one UUID directory with a private ownership marker and records its
  resolved path plus filesystem device/inode.
- Shared input files, including NetCDF and binary kernels, use symlinks only.
  There is no hardlink or copy fallback. The four existing small SPICE text
  kernels retain the existing private LF normalization; no shared file is
  chmodded, normalized, overwritten or deleted.
- Stage-prepared verified_resource_hashes use data_dir-relative POSIX names and
  {sha256,stat:[st_size,st_mtime_ns,st_ino,st_dev]}. Every resource stat is checked
  before Popen; validated hashes are reused rather than hashing large inputs
  per session. If absent, the fallback only reads and hashes the source.
- close first closes/waits/kills only its own native process, confirms exit,
  stops its reader and closes streams. It then verifies the exact owned path,
  inode and ownership marker before deleting only that new UUID directory.
  Symlink targets remain untouched. An active process/reader or ownership
  mismatch refuses deletion.
- Native log storage is a bounded 20-line in-memory tail, each at most 2048
  characters. A failed closed session writes a small JSON diagnostic with tail
  and manifest under work_root/failure. Diagnostic write failure still triggers
  owned-work cleanup; there is no retained full native log/work tree.
- NativeSession.manifests retains the latest manifest, while starts retains the
  cumulative restart count; this avoids growing memory with session count.
  Collection should retain manifests/identity in its episode metadata before
  closing the context. No collection-side recursive deletion is required.
- Old source/data/results/checkpoints/logs are never cleanup targets.

## Restricted verification performed

Before execution, the complete test file and central conftest were inspected
and the individual mock checks were reported to the parent. The central and
local autouse guards fail immediately on real subprocess calls, native/session
constructors, open_session and explicit pipeline stage entries. All native
objects under test are made with __new__ and hand-written tiny transports.

Syntax parse of the two implementation files and test file, plus native module
import, passed using the existing Linux Python with -B and
PYTHONDONTWRITEBYTECODE=1. No session opened.

Only this command was run for tests:

    PYTHONDONTWRITEBYTECODE=1 /home/yusuke/venvs/ai_kidou_yosoku/.venv/bin/python -B -m pytest tests/units/test_native.py -q -p no:cacheprovider --basetemp _checks/tmp/native_units_20261201_a

Result: 25 passed in 0.12s. Checks cover signed negative/zero/positive and large
finite S, 50 one-second holds, zero then nonzero, candidate input restoration,
failed candidate restart, the 5950..6000 endpoint, invalid intervals, explicit
sampled opt-in, absolute-S/full-state serialization, owned cleanup ordering,
symlink target preservation, ownership mismatch refusal, bounded failure
records, simulated full-disk diagnostic failure, hash/stat reuse, NRL spelling
and unchanged unrelated namelist settings.

These are isolated software mock/unit results only. No real Fortran, build,
case drawing, collection, training, GPU, validation/evaluation, production or
end-to-end execution was performed. No dependency was installed.

