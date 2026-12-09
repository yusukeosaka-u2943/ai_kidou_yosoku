# SQLite write contention fix - 2026-12-09

This correction applies ONLY to `_revisions/blockwise_dagger_v4`.
The reported failure was `sqlite3.OperationalError: database is locked` while
`EpisodeCatalog.set_progress` recorded collection progress. No collection,
Fortran propagation, learning, evaluation or production restart was run as part
of this correction.

## Changes

- `orbit_policy/sqlite_access.py` (new): serialize short DB access scopes in one
  process with an RLock; begin writes using BEGIN IMMEDIATE; retry only SQLite
  BUSY/LOCKED statement/COMMIT failures using bounded backoff. The default queue
  wait and each SQLite operation retry budget are 120 seconds. Connections
  close in finally; failed transactions roll back. Non-lock errors propagate.
- `orbit_policy/storage.py`: use the common connection helper; close lookup
  connections before resolving artifact files; fetch catalog pages before
  yielding. No DB connection is retained while the caller processes an item.
- `orbit_policy/artifacts.py`: use the helper, including the seal's catalog
  read; fetch artifact pages before yielding. File hash/copy work is outside
  DB transactions.
- `tests/units/test_sqlite_concurrency_fix.py` (new): 11 isolated small DB tests.

No schema, numeric precision, physics, loss, teacher-search settings, case
seed/count, update interval, native sources or collection concurrency changed.
Existing journal mode and durability settings are retained. No S clipping,
placeholder labels, ignored DB errors, deletion or automatic data replacement
was added.

## Verification

- Syntax/AST: all 4 changed/added Python files passed.
- New units: 11 passed on project storage; 11 passed on the actual RAID in an
  isolated `_checks` directory (53.29 seconds). Coverage includes 64 concurrent
  progress writers and artifact registrations, external write locks, COMMIT
  lock retry, bounded failure, rollback, read-only access, iterator lock release,
  pagination, and saved failed-progress reopening.
- Existing selected storage units: 17 passed, 9 failed. Loading the backed-up
  PRE-FIX storage/artifact modules into memory produced exactly the same
  17 passes and same 9 failures. Seven older train fixtures lack the current
  position_response schema; two older Dataset fixtures lack the required v4
  current-block-only view. These are not treated as passing tests, and current
  production data checks were NOT weakened to accept those fixtures.
- The initial RAID unit invocation failed at test setup because the new test
  parent directory did not exist. After creating only that isolated parent,
  all 11 tests passed in a fresh directory.
- `bash scripts/run_blockwise.sh check` passed: read-only RAID/config/capacity
  checks only. Production pipelines were not started.
- All 40 completed validation episodes were loaded with current catalog and
  shared-reference checks. Both production databases passed quick_check.
- Production DB and cases.sqlite3 hashes match the pre-fix values exactly.
  The protected collection/search/teacher/native/loss/learning/config/Fortran
  files also match their pre-fix hashes.
- Inspection still found validation generation 0: 40 complete and 24 failed
  with partial progress. The remaining 36 of the configured 100 have not yet
  started. No trained phase checkpoint was present in this run at inspection.

The failed/partial case files and journals are preserved. Their ACTUAL native
resume was not executed. Existing identity, journal and ownership checks stay
in force; this fix never skips a damaged or incompatible prefix.

## Restart later (user action)

Use one terminal for the production invocation. Do not start two copies.
The same all command uses the existing persisted case plan and verified complete
cases; compatible partial cases use the existing checked journal resume path.
Do not delete the run directory or change the scientific config to restart.

```bash
source "$HOME/venvs/ai_kidou_yosoku/.venv/bin/activate"
cd "$HOME/ai_kidou_yosoku/mamba2_DAgger_1/_revisions/blockwise_dagger_v4"
export ORBIT_PYTHON="$HOME/venvs/ai_kidou_yosoku/.venv/bin/python"
bash scripts/run_blockwise.sh all --execute
```

No package installation or special rebuild is needed for the SQLite Python fix;
the existing all script retains its normal dedicated build verification step.

This addresses transient SQLite contention, not every possible future failure.
A persistent external lock beyond the bounded wait, disk error/full disk,
non-finite propagation, or corrupt data still stops with an explicit error and
preserves the saved data. Actual Fortran continuation, GPU learning and final
closed-loop accuracy remain unverified by this correction.

## Backup and detailed evidence

`_checks/sqlite_lock_fix_20261209_d0f8bf90/` contains the two original source
files, read-only-created database backup snapshots, baseline hashes,
`preservation_check.json` and `verification_report.json`.

SQLite reference: https://www.sqlite.org/lang_transaction.html
