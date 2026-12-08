# Storage specialist 3 — blocks, archive locations, and all-train learning

Implemented only owned files artifacts.py, blocks.py, cases.py, datasets.py,
features.py, ml.py and the dedicated test_blocks_v2.py. Physics, forces, units,
precision, 1Hz reference/position arrays, loss A, model and teacher math were not
changed. The annotated mixed loss/dynamic alpha remain proposals, unimplemented.

## Artifact IDs and explicit locations

ArtifactStore stores immutable content hashes and logical metadata in a local
SQLite registry. IDs do not contain absolute paths. Work root is stored as '.'
so a whole run may be read at another work path. Archives are used only after
an explicit named root is registered; reference/source/code/project ancestors
are protected. register_file rejects conflicting logical_key content.

resolve reads only the registered PRIMARY, verifies size/hash, and fails when
missing/corrupt. It never recomputes, substitutes another case, follows an old
copy as fallback, or chooses a new archive path. discover_store reads ancestor
registries; only an explicit save with create=True creates a standalone store.
Archived readers pass the common catalog/store explicitly.

A block is sealed only after its expected unique cases, references, completed
episodes for every selected generation, and train teacher audits are present.
Active/preserved collection locks and known incomplete catalog rows refuse a
seal/copy. copy_block defaults to dry-run. Explicit execution copies, validates
bytes/size/hash, switches all PRIMARY pointers transactionally, and re-resolves.
Originals are ALWAYS retained; a failure leaves them available. Location changes
during copy refuse switching; post-switch verification failure restores old
PRIMARY pointers. No original-data deletion API was added. rebind_root changes
an explicitly selected moved archive location only after every active artifact
has been verified at that location.

## 2,000-case blocks and RNG preservation

Cases have split_index from the split count before increment and block_id from
split_index//2000. The original random generator calls/order, elements, UTC
sampling, seeds and exact-count split draws remain unchanged. Production train
therefore has 100 blocks; validation/test each have their own one block.
CaseStore iter_block/iter_split(block_id=)/block_counts/block_ids read lazily.
Existing old case databases are rejected read-only BEFORE any table/index write.

## Learning scope and bounded memory

TeacherDataset retains case metadata/offsets, not millions of row histories.
All initial and DAgger train generations remain eligible; no block is trained
and discarded. A bounded two-case LRU reconstructs 60x19 histories within the
same case/generation. Cache hits also require the PRIMARY artifact to remain
available. Archive moves resolve by ID through catalog.load rather than stale
record paths. The scaler still streams initial generation0 TRAIN decision rows
only and is reused unchanged in later generations.

Sampling order is shuffled block, then shuffled case/generation inside that
block, then its at-most120 eligible rows. Every eligible sample is visited once
per epoch. Only one block's case permutation and one case's row permutation are
materialized. Model/optimizer/scaler are never reset at block boundaries.
Array prefetch is disabled (prefetch_blocks=0 required); no hidden block cache.

Sampler state_dict includes dataset identity, block/case/row order and cursors,
completed epoch count, and generator RNG. It is saved in the SAME last.pt commit
as model/optimizer/general RNG. The trainer intentionally keeps epoch commits,
not costly per-batch weight files. On interruption, the entire uncommitted epoch
is rolled back to last.pt and replayed in the same order. This is not double
learning: uncommitted weight updates are discarded. Cursor-only advancement
without matching optimizer/model state is never accepted. Standalone sampler
helper tests cover exact continuation from a jointly committed batch snapshot.

## Restricted checks

Six implementation modules passed AST parsing. The dedicated test file was
read before execution; its autouse guards reject real/mock stages, trajectories,
native/process and fitting entry points. First 12 isolated helper units passed
in0.27s. They use inert bytes, tiny artificial arrays and a four-case metadata
fixture only. They check 1999/2000 boundary arithmetically (no2,000-case draw),
whole-work relocation, explicit archive copy and rebind, absent/corrupt archive,
copy interruption, insufficient-space refusal, no deletion, all generations and
blocks, bounded cache, global scaler, and sampler cursor coverage.

One additional helper was added for duplicate expected-case IDs and a partial
later generation's audit. Parent final integration/re-run remains authoritative.
No actual Fortran/build/teacher search/collection/training/GPU/DAgger/validation/
evaluation or end-to-end flow was executed. No real data was transferred or
deleted. Fixture writes/copies/removal are confined to new _checks/tmp directories.
