# 親が確定したAPI・所有範囲（2026-11-24）

## 実行禁止
実Fortran、220000ケース抽選、収集・学習・自己走行・軌道評価ジョブ、全工程/E2E試験を実行しない。
元mamba2_2を編集しない、ジョブを停止しない。限定mock単体テストだけ。実入口はmockで即失敗させる。
旧testsはreference_legacyに.txtで保管。新tests/no_searchだけを内容確認後に個別実行する。
ファイル書込みはこのプロジェクト内。テスト一時先も_checks/tmp以下。実Fortran/GPU確認済みと報告しない。

## schema
SCHEMA=orbit-policy-120s-no-search-v5 (親__init__/contracts.pyで設定)
120 intervals, times[121], states[121,6] GCRF m,m/s, reference[121,6], features[121,19],
applied_S[120]（実適用値）, decision_times=0..119。actions/teacher_S/behavior_actions/candidatesは保存しない。
metadata: case, case_id, id, split, generation, complete, collection_kind(initial_S1/self_rollout),
model_identity(None/gen0 or fixed best identity), native_manifests[-1] and native_identity, history_startup.
sourceの19特徴/地方時/宇宙天気定義を保持。warmup_sec=0。全120 originsを学習対象にする。

## ケース管理（担当1）
cases.CaseStore(path) read-only by default; iteration yields case dict(id,split,patch,draw_index,...).
properties: count, counts(dict), identity; methods iter_split(split), get(case_id).
load_or_create_case_store(config,path) is EXPLICIT expensive case drawing function, never called by import/load_config.
SQLite store; lazy iteration, persisted seeds/RNG states, atomic batches/resume, fixed conditions no resampling.
root/config path safety uses contracts.ensure_output_path. Case count production 200000/10000/10000 duration120.

## エピソードcatalog（親storage.py）
EpisodeCatalog(run_root,create=False). Explicit create only; DB root/episode_catalog.sqlite3.
register(record): case_id,split,generation,path,sha256,rows,intervals,identity,native_identity,collection_kind.
set_progress(case_id,split,generation,status,t_TCG,error=None).
lookup(case_id,generation) returns record or None. iter_refs(split=None,maximum_generation=0) yields COMPLETE refs,
with absolute path. count(split=None,generation=None,status=complete), data_identity(maximum_generation).
No arrays are stored in catalog, no candidate logs needed. SQLite connections are per method, bounded.

## 収集（担当2）
collection.collect_case(config,case,catalog,generation=0,policy=None,policy_identity=None,opener=None)
collection.collect_cases(config,case_iter,catalog,generation=0,policy=None,policy_identity=None)
policy_identity is a nonempty fixed fingerprint string; collection_resource_identity is required.
initial: exact constant S=1 all intervals; reference from same initial state/time. generation>0 train-only fixed policy.
Checkpoint payload and finished episode use the new schema above, no labels/candidate file dependencies.
Use contracts.native_identity(sim) (parent pipeline exports alias for existing PositionOracle).
Case status persists complete/failed/progress; case iteration/submission bounded (not 220k futures).

## 学習（担当3）
PositionDataset(catalog,scaler,split,points=60,maximum_generation=0), lazy case-file cache.
__getitem__ -> (history tensor,index), context(index) -> case,t_TCG,state_si,reference_position_next_m,native_identity.
CaseBatchSampler works with compact per-episode offsets, no all-sample tuple list.
ml.train_policies(catalog,config,out_dir,previous=None,maximum_generation=0).
Mamba-only, initial train scaler streaming; previous scaler fixed; source h=3 delta=1/stability unchanged.
Best/last semantics source unchanged; keep current (last) training weights on a non-best epoch.
Unit tests only tiny artificial networks/arrays with native/mock oracle, never invoke train job/E2E.

## 評価（担当4）
evaluate_no_search.evaluate(config,case_store,catalog,summary,generation) (explicit later job).
Methods: uncorrected_dtm + mamba2, no teacher and no optimized constant-S search. Iterate case refs, stream aggregates.
Use own state and history, no NRL reset. Source rollout can be adapted. metrics full120 endpoints (t1..120).
verify_saved new no-label/no-candidate single-episode validation helpers and explicit CLI (no auto run).
Own unit tests + independent review; do not edit parent pipeline.

## 所有ファイル
親: __init__.py,contracts.py,storage.py,pipeline.py,__main__.py,native.py,path/build/launch scripts,root docs,tests/no_search/conftest.py.
1: config.py,cases.py,preflight.py,configs/*.json,scripts/prepare_run.py,tests/no_search/test_config_cases.py,implementation_notes/01*.
2: collection.py,io.py,tests/no_search/test_collection_io.py,implementation_notes/02*.
3: datasets.py,ml.py,features.py,position_loss.py,tests/no_search/test_dataset_loss_checkpoint.py,implementation_notes/03*.
4: evaluate_no_search.py,evaluation.py,metrics.py,rollout.py,verify_saved.py,tests/no_search/test_evaluation.py,implementation_notes/04*.
API変更が必要なら親へ連絡。共有ファイルを勝手に編集しない。全員同じ能力、統合は親。
