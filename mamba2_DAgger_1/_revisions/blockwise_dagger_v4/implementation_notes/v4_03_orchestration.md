# Specialist 3: explicit current-block orchestration and CLI

Edits only orbit_policy/blockwise.py, orbit_policy/__main__.py, tests/units/test_blockwise_v4.py and this note in isolated v4. v3/original/reference/data/jobs untouched. Read V4_CONTRACT before editing.

## APIs and behavior

training_scope/store block checks define initial gen0 or sameblock post gen0+1. Previous POSTBEST links to next INITIAL; current INITIALBEST drives sameblock DAgger and initializes POST. Model result passes previous training_scope/scaler path and hashes to AI specialist API. No global training or prior-block replay and no final cumulative fit.

train_block requires only currentblock completion plus fixed validation100, not test or all20万 completion. BlockCatalogView and ensure_block_complete are specialist1 APIs. Missing completed artifacts from a retired block cause explicit refusal, not automatic retraining. Completed phase summary validates schema/scope/config/source, exact best/last/scaler paths+SHA and predecessor artifact/summary hashes, then is reused without invoking fit.

phase directories: models/blocks/train-00000/{initial,post_dagger}; phase_summary.json commit only after train_policies returns and files validate. Locks are exclusive and only our own inode/token may be removed; existing/replaced locks remain explicit errors. Atomic blockwise_progress.json completion markers have checksums and strict stage ordering; no stage is marked complete before its action returned. A separate root progress lock serializes marker updates.

run_all requires persisted plan. It collects fixed validation first, loops current-block four-stage cycles, collects test last and evaluates only finalblock POSTBEST. No finish fit reads all blocks. Final evaluation may read saved earlier baselines as EVALUATION, never train samples. Model eval/no_grad remain existing functions.

CLI exposes inspect/plan/collect/train/dagger/evaluate/run-block/run-all/final-evaluate. Collect/train/dagger/run-block require explicit --block. train accepts initial/post phase or generation0/1 alias, rejects conflicting args; dagger collects generation1 only and never trains implicitly. evaluate/final-evaluate select final policy; no generation arg. Future parent wrapper must call run-all, not legacy cumulative train/dagger.

## Limited checks

Owned code AST parsing passed. Dedicated selected helper unit: **15 passed in0.12s**. Cases are arithmetic block-ID fixtures, inert byte checkpoint files/JSON, source AST checks, progress/lock helper checks and CLI routing with dummy callbacks. All native/process/teacher-search/model.fit/stages are forbidden by guards. No run_block/run_all/evaluate_final complete workflow was executed, even mocked. No real Fortran/build/teacher generation/train/GPU/DAgger/eval/transfer/delete/RAID probe occurred.

Tests cover exact predecessor scopes, invalid block/phase, completed-summary/hash/source handoffs, corrupt progress/stage skips/duplicate commits, lock collision/replacement preservation, validation-only readiness graph, no final cumulative training call graph, explicit CLI block routing and retired phase refusal. Parent integration remains authoritative. Actual GPU/Fortran/convergence/forgetting/performance unverified.
