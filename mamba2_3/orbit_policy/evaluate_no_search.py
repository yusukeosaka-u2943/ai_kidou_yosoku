"""Explicit future evaluation job: fixed policy, own state, no optimal-S search.

This module is inert on import. Only evaluate() opens native sessions. Results
and sufficient-statistic aggregates stream case by case with bounded futures.
"""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from copy import deepcopy
from pathlib import Path
import time
import traceback

import numpy as np
from . import SCHEMA
from .contracts import ensure_output_path,native_identity
from .evaluation import METHODS,compare_trajectories
from .io import fingerprint,load_episode,read_json,save_episode,sha256,write_json
from .metrics import StreamingMetrics,improvements
from .native import open_session
from .rollout import policy_rollout


def stable_config(config):
    c=deepcopy(config);c.get("native",{}).pop("verified_resource_hashes",None)
    return c


def validate_initial_episode(config,case,record):
    if not record or record.get("status")!="complete":raise ValueError("initial baseline collection is incomplete")
    path=ensure_output_path(record["path"])
    if sha256(path)!=record["sha256"]:raise ValueError("initial baseline checksum differs")
    episode=load_episode(path)
    if (not config.get("collection_resource_identity") or
            episode.get("collection_resource_identity")!=config["collection_resource_identity"]):
        raise ValueError("baseline resources differ from the locked evaluation conditions")
    if (not episode["complete"] or episode["collection_kind"]!="initial_S1" or
        episode["generation"]!=0 or episode["case"]!=case or
        episode.get("duration_sec")!=config["duration_sec"] or
        len(episode["states"])!=config["duration_sec"]+1 or
        not np.all(episode["applied_S"]==1.)):
        raise ValueError("baseline case, split, duration or applied-S mismatch")
    return episode


def saved_case_result(path,identity=None):
    path=ensure_output_path(path);result=read_json(path)
    if result.get("schema")!=SCHEMA:raise ValueError("old evaluation schema")
    expected=result.get("checksum")
    if expected!=fingerprint({k:v for k,v in result.items() if k!="checksum"}):raise ValueError("evaluation result content changed")
    if identity is not None and result.get("identity")!=identity:raise ValueError("evaluation condition/model changed; preserve output")
    for relative,digest in result["artifacts"].items():
        artifact=ensure_output_path(path.parent/relative)
        if not artifact.is_relative_to(path.parent):raise ValueError("evaluation artifact path escape")
        if sha256(artifact)!=digest:raise ValueError("evaluation artifact changed: "+relative)
    return result


def _evaluate_case(config,case,catalog,predictor,policy_identity,generation,output):
    # The existing generic case writer lock also protects evaluation artifacts.
    # It only recovers a demonstrably dead same-host POSIX owner, never a live job.
    from .collection import _case_lock
    with _case_lock(ensure_output_path(output/case["id"])):
        return _evaluate_locked(config,case,catalog,predictor,policy_identity,generation,output)


def _evaluate_locked(config,case,catalog,predictor,policy_identity,generation,output):
    record=catalog.lookup(case["id"],0)
    directory=ensure_output_path(output/case["id"])
    identity=fingerprint(dict(schema=SCHEMA,config=stable_config(config),case=case,generation=generation,
        baseline_sha256=None if record is None else record.get("sha256"),policy_identity=policy_identity,
        algorithm={n:sha256(Path(__file__).with_name(n)) for n in
                   ("evaluate_no_search.py","evaluation.py","metrics.py","rollout.py")}))
    result_path=directory/"case_result.json"
    if result_path.exists():
        cached=saved_case_result(result_path,identity)
        if cached["status"]=="complete":return cached
    trajectories={name:None for name in METHODS};failures=[];reference=None
    started=time.perf_counter()
    try:
        initial=validate_initial_episode(config,case,record)
        reference=initial["reference"];trajectories["uncorrected_dtm"]=initial
        directory.mkdir(parents=True,exist_ok=True)
        saved_path=directory/"mamba2.npz";saved_manifest=directory/"mamba2.manifest.json"
        if saved_path.exists() and saved_manifest.exists():
            meta=read_json(saved_manifest)
            if meta.get("identity")!=identity or meta.get("sha256")!=sha256(saved_path):raise ValueError("saved rollout provenance changed")
            episode=load_episode(saved_path)
            if episode["complete"]:trajectories["mamba2"]=episode
        if trajectories["mamba2"] is None:
            with open_session(config,case,ensure_output_path(Path(config["output_dir"])/"work")) as sim:
                if native_identity(sim)!=initial["native_identity"]:raise ValueError("evaluation and baseline native conditions differ")
                episode=policy_rollout(config,case,reference,sim,policy=predictor,model_identity=policy_identity,
                    generation=generation,checkpoint_path=directory/"mamba2.checkpoint.json")
            save_episode(saved_path,episode)
            write_json(saved_manifest,dict(schema=SCHEMA,identity=identity,sha256=sha256(saved_path)))
            trajectories["mamba2"]=episode
            if not episode["complete"]:failures.extend(episode.get("failures",[]))
    except Exception as exc:
        failures.append(dict(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
    scores=compare_trajectories(config,reference,trajectories,directory)
    artifacts={p.name:sha256(p) for p in directory.iterdir() if p.is_file() and p.name in
        ("metrics.json","uncorrected_dtm.csv","mamba2.csv","mamba2.npz","mamba2.manifest.json")}
    complete=not failures and all(score["complete"] for score in scores.values())
    result=dict(schema=SCHEMA,identity=identity,case_id=case["id"],split=case["split"],generation=generation,
        evaluation_kind="closed_loop",duration_sec=config["duration_sec"],update_interval_TCG_sec=1,
        status="complete" if complete else "failed",scores=scores,failures=failures,artifacts=artifacts,
        wall_seconds=time.perf_counter()-started)
    result["checksum"]=fingerprint(result);write_json(result_path,result)
    return result


def _bounded_results(config,cases,function):
    workers=int(config["execution"]["case_workers"])
    if workers<1:raise ValueError("case_workers must be positive")
    if workers==1:
        for case in cases:yield function(case)
        return
    iterator=iter(cases)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending=set()
        for _ in range(workers):
            try:case=next(iterator)
            except StopIteration:break
            pending.add(executor.submit(function,case))
        while pending:
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                try:case=next(iterator)
                except StopIteration:continue
                pending.add(executor.submit(function,case))


def evaluate(config,case_store,catalog,summary,generation):
    """Future user-invoked job; never called by tests/import/inspection."""
    from .ml import PolicyPredictor
    if config["model"]["kinds"]!=["mamba2"] or config["evaluation"]["methods"]!=list(METHODS):
        raise ValueError("standard operation is Mamba-2 and uncorrected DTM only")
    if summary.get("schema")!=SCHEMA or summary["generation"]!=generation:raise ValueError("training generation/schema mismatch")
    path=ensure_output_path(summary["policy_result"]["mamba2"])
    scaler=ensure_output_path(summary["policy_result"]["scaler_path"])
    policy_identity=dict(kind="mamba2",generation=generation,checkpoint=str(path),sha256=sha256(path),scaler_sha256=sha256(scaler))
    predictor=PolicyPredictor(path,scaler_path=scaler)
    output=ensure_output_path(Path(config["output_dir"])/"evaluation"/f"{generation:03d}")
    output.mkdir(parents=True,exist_ok=True)
    include=config["evaluation"]["include_training"]
    splits=("train","validation","test") if include else ("validation","test")
    accumulators={split:{method:StreamingMetrics() for method in METHODS} for split in splits}
    cases=(case for case in case_store if case["split"] in splits)
    started=time.perf_counter();completed=failed=0
    for result in _bounded_results(config,cases,lambda case:_evaluate_case(config,case,catalog,predictor,policy_identity,generation,output)):
        completed+=result["status"]=="complete";failed+=result["status"]!="complete"
        for method in METHODS:accumulators[result["split"]][method].add(result["scores"][method],result["case_id"])
        write_json(output/"progress.json",dict(schema=SCHEMA,complete=completed,failed=failed,
            expected_cases=sum(case_store.counts[s] for s in splits),wall_seconds=time.perf_counter()-started))
        if (completed+failed)%100==0:print(f"closed-loop {config['duration_sec']}s generation={generation}: complete={completed}, failed={failed}",flush=True)
    pooled={}
    for split in splits:
        pooled[split]={method:accumulators[split][method].finish(case_store.counts[split]) for method in METHODS}
        baseline=pooled[split]["uncorrected_dtm"]
        for score in pooled[split].values():score.update(improvements(baseline,score))
    report=dict(schema=SCHEMA,evaluation_kind="closed_loop",duration_sec=config["duration_sec"],generation=generation,
        model_selection_metric="separate local one-second validation Huber; test never selects weights",
        complete_cases=completed,failed_cases=failed,wall_seconds=time.perf_counter()-started,pooled_by_split=pooled,
        case_results="one case_result.json per case, streamed; no all-case trajectory list")
    write_json(output/"summary.json",report)
    write_json(output/"pooled_by_split.json",pooled)
    write_json(Path(config["output_dir"])/"evaluation_index.json",dict(schema=SCHEMA,generation=generation,output_dir=str(output)))
    return report
