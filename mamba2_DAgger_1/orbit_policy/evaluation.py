"""Explicit teacher-free validation/evaluation; stream one case at a time."""
from pathlib import Path
from contextlib import contextmanager
import os
import re
import time
import uuid

import numpy as np

from . import SCHEMA
from .contracts import ensure_output_path
from .io import RecordWriter, load_episode, save_episode, sha256, validate_episode, write_json, find_episode
from .metrics import MetricAccumulator, improvements, metric_values, scale_statistics
from .rollout import policy_rollout

METHODS = ("uncorrected_dtm", "mamba2")


@contextmanager
def _metric_stream(path):
    """Rebuild one canonical stream atomically; restart never appends duplicates."""
    path=ensure_output_path(path)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp.gz')
    try:
        with RecordWriter(temporary) as stream:
            yield stream
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def _case_path(root, case):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case["id"]) or case["split"] not in ("train", "validation", "test"):
        raise ValueError("unsafe case identifier or split")
    return ensure_output_path(Path(root) / case["split"] / case["id"])


def _baseline(config, case, catalog):
    ref = catalog.lookup(case["id"], generation=0)
    if ref is None or ref.get("status") != "complete":
        raise ValueError("missing complete generation0 S=1 baseline/reference")
    path = Path(ref["path"])
    if ref.get("sha256") != sha256(path):
        raise ValueError("baseline archive hash differs from the catalog")
    episode = catalog.load(ref)
    if (not episode["complete"] or episode["case"] != case or episode["split"] != case["split"]
            or episode["generation"] != 0 or episode["collection_kind"] != "initial_s1"
            or episode.get("data_role", "collection") != "collection"
            or episode["duration_sec"] != config["duration_sec"]):
        raise ValueError("baseline case/reference metadata differs")
    expected = config.get("collection_resource_identity")
    if expected is not None and episode["native_identity"] != expected:
        raise ValueError("evaluation resources differ from the collected baseline")
    if case["split"] != "train" and any(key.startswith("teacher_") for key in episode):
        raise ValueError("validation/test baseline contains forbidden teacher data")
    # Evaluation consumes only actual baseline states and reference, including
    # on training cases; no teacher array is inspected or passed to a policy.
    return episode, str(path.resolve())


def score_episode(config, episode):
    validate_episode(episode)
    duration = config["duration_sec"]
    if episode["duration_sec"] != duration:
        raise ValueError("episode duration differs from evaluation configuration")
    complete = bool(episode["complete"]) and episode.get("status", "complete") == "complete"
    out = metric_values(episode["states"], episode["reference"], episode["times"])
    out.update(case_id=episode["case_id"], split=episode["split"], status=episode.get("status", "complete"),
               complete=complete, expected_points=duration, coverage_fraction=out["n_points"] / duration,
               available_prefix_metric_only=not complete, failures=episode.get("failures", []),
               performance=episode.get("performance", {}), S=scale_statistics(episode["applied_S"]),
               decision_count=len(episode["decision_times"]), position_sample_interval_sec=1, control_interval_sec=50)
    return out


def compare_trajectories(config, reference, trajectories, outdir):
    """Persist supplied trajectories' metrics; never add a search comparison."""
    if set(trajectories) - set(METHODS):
        raise ValueError("standard comparisons allow only uncorrected_dtm and mamba2")
    values = np.asarray(reference, dtype=float)
    scores = {}
    for method, episode in trajectories.items():
        if episode is None:
            scores[method] = {"status": "missing", "complete": False, "n_points": 0,
                              "rmse_3d_m": None, "max_3d_m": None, "available_prefix_metric_only": True}
            continue
        if not np.array_equal(episode["reference"], values[:len(episode["times"])]):
            raise ValueError("supplied reference differs from the trajectory")
        scores[method] = score_episode(config, episode)
    if "uncorrected_dtm" in scores:
        for score in scores.values():
            score.update(improvements(scores["uncorrected_dtm"], score))
    write_json(ensure_output_path(Path(outdir) / "metrics.json"), scores)
    return scores


def _failed(case, error):
    return {"case_id": case["id"], "split": case["split"], "status": "failed", "complete": False,
            "n_points": 0, "sum_squared_3d_m2": 0., "sum_squared_xyz_m2": [0., 0., 0.],
            "sum_squared_rtn_m2": [0., 0., 0.], "rmse_3d_m": None, "max_3d_m": None,
            "available_prefix_metric_only": True, "failures": [{"error": str(error), "error_type": type(error).__name__}]}


def validate_policy(config, case_store, catalog, policy, output=None, opener=None):
    """Current-policy validation only: no teacher, search, gradient, or update.

    The caller provides RawPolicy, whose inference is eval/no_grad. Default
    validation retains only aggregates and failure records; no trajectory trace
    is persisted. No test cases are iterated or used for selection.
    """
    from .native import open_session
    started = time.perf_counter()
    expected = int(config["random"]["split_counts"]["validation"])
    counts = case_store.counts
    if counts.get("validation") != expected:
        raise ValueError("persisted validation case count differs from the frozen split")
    opener = open_session if opener is None else opener
    accumulator, failures, seen = MetricAccumulator(), [], 0
    root = Path(catalog.run_root)
    invocation = uuid.uuid4().hex
    save_traces = bool(config.get("evaluation", {}).get("save_validation_traces", False))
    for case in case_store.iter_split("validation"):
        if case["split"] != "validation":
            raise ValueError("validation iterator leaked a different split")
        seen += 1
        if seen > expected:
            raise ValueError("validation iterator exceeds the frozen case count")
        try:
            baseline, _ = _baseline(config, case, catalog)
            work = _case_path(root / "_work" / "validation" / invocation, case)
            with opener(config, case, work, model="DTM2020") as sim:
                episode = policy_rollout(config, case, baseline["reference"], sim, policy=policy,
                    artifact_store=catalog.artifacts,reference_descriptor=baseline.get("reference_descriptor"))
            score = score_episode(config, episode)
            if save_traces:
                trace = _case_path(root / "validation_traces" / invocation, case) / "episode.npz"
                if episode["complete"]:save_episode(trace,episode,store=catalog.artifacts,reference_descriptor=baseline["reference_descriptor"])
            if not score["complete"]:
                failures.append({"case_id": case["id"], "failures": score["failures"]})
        except (ValueError, RuntimeError, OSError, TimeoutError, FloatingPointError) as exc:
            score = _failed(case, exc)
            failures.append({"case_id": case["id"], "failures": score["failures"]})
        accumulator.update(score)
    if seen != expected:
        failures.append({"error": "validation iterator did not cover the frozen split", "expected": expected, "seen": seen})
    pooled = accumulator.result(expected)
    valid = not failures and pooled["complete_cases"] == expected and pooled["rmse_3d_m"] is not None
    report = {"schema": SCHEMA, "validation_position_rmse_m": pooled["rmse_3d_m"] if valid else None,
              "failures": failures, "status": "complete" if valid else "failed", "metrics": pooled,
              "expected_cases": expected, "evaluated_cases": seen, "teacher_used": False, "test_used": False,
              "position_sample_interval_sec": 1, "control_interval_sec": 50,
              "traces_saved": save_traces, "wall_seconds": time.perf_counter() - started}
    if output is not None:
        output = Path(output)
        write_json(output if output.suffix == ".json" else output / "validation_metrics.json", report)
    return report


def evaluate(config, case_store, catalog, summary, generation):
    """Standard generation comparison on the same persisted cases and refs.

    Baseline trajectories are reused from collection; policy trajectories evolve
    their own states. Only two standard methods are supported. Per-case metrics
    and policy traces are persisted, while aggregates stay bounded in memory.
    """
    from .ml import PolicyPredictor
    from .native import open_session
    if tuple(config["evaluation"]["methods"]) != METHODS:
        raise ValueError("standard evaluation cannot automatically add an optimal-S search")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("generation must be a nonnegative integer")
    started = time.perf_counter()
    policy = PolicyPredictor(summary["mamba2"], summary["scaler_path"], device=config.get("model", {}).get("device"))
    identity = policy.fingerprint
    root = ensure_output_path(Path(catalog.run_root) / "evaluation" / f"{generation:03d}")
    root.mkdir(parents=True, exist_ok=True)
    splits = ("train", "validation", "test") if config["evaluation"].get("include_training", True) else ("validation", "test")
    accumulators = {split: {method: MetricAccumulator() for method in METHODS} for split in splits}
    counts, failed, examples = case_store.counts, 0, []
    with _metric_stream(root / "case_metrics.jsonl.gz") as stream:
        for split in splits:
            seen = 0
            for case in case_store.iter_split(split):
                if case["split"] != split:
                    raise ValueError("case iterator leaked another split")
                seen += 1
                if seen > counts[split]:
                    raise ValueError("case iterator exceeds persisted split count")
                directory = _case_path(root, case)
                scores = {}
                try:
                    baseline, baseline_path = _baseline(config, case, catalog)
                    scores["uncorrected_dtm"] = score_episode(config, baseline)
                    scores["uncorrected_dtm"]["source_episode_path"] = baseline_path
                    scores["uncorrected_dtm"]["source_episode_artifact_id"]=catalog.lookup(case["id"],0)["artifact_id"]
                    from .blocks import block_directory
                    trace_dir=block_directory(catalog.run_root,case)/'evaluation'/f'{generation:03d}'/case['id']
                    trace=trace_dir/'mamba2.npz'
                    existing=find_episode(catalog.artifacts,case,generation,duration_sec=config['duration_sec'],
                        data_role='evaluation',policy_identity=identity)
                    # Final content-addressed files are immutable; cached metrics
                    # reuse original trajectory/time rather than rewriting it.
                    if existing is not None:
                        episode=load_episode(catalog.artifacts.resolve(existing['artifact_id']),store=catalog.artifacts)
                        if (not episode['complete'] or episode.get('policy_identity')!=identity
                                or episode['case']!=case or episode.get('data_role')!='evaluation'):
                            raise ValueError('completed evaluation artifact identity differs')
                    else:
                        with open_session(config,case,_case_path(Path(catalog.run_root)/'_work'/'evaluation'/f'{generation:03d}',case),model='DTM2020') as sim:
                            episode=policy_rollout(config,case,baseline['reference'],sim,policy=policy,
                                generation=generation,policy_identity=identity,checkpoint_path=trace_dir/'checkpoint',
                                artifact_store=catalog.artifacts,reference_descriptor=baseline['reference_descriptor'])
                        if episode['complete']:
                            saved=save_episode(trace,episode,store=catalog.artifacts,reference_descriptor=baseline['reference_descriptor'])
                            existing=catalog.artifacts.get_record(saved['artifact_id'])
                    scores['mamba2']=score_episode(config,episode)
                    if existing is not None:
                        scores['mamba2']['source_episode_artifact_id']=existing['artifact_id']
                        scores['mamba2']['source_episode_path']=str(catalog.artifacts.resolve(existing['artifact_id']))
                except (ValueError, RuntimeError, OSError, TimeoutError, FloatingPointError) as exc:
                    for method in METHODS:
                        scores.setdefault(method, _failed(case, exc))
                for method in METHODS:
                    score = scores[method]
                    score.update(improvements(scores["uncorrected_dtm"], score))
                    accumulators[split][method].update(score)
                if not all(scores[m]["complete"] for m in METHODS):
                    failed += 1
                    if len(examples) < 20:
                        examples.append({"case_id": case["id"], "split": split})
                write_json(directory / "metrics.json", scores)
                stream({"schema": SCHEMA, "case_id": case["id"], "split": split, "generation": generation, "methods": scores})
            if seen != counts[split]:
                raise ValueError("case iterator did not cover persisted split")
    pooled = {split: {method: acc.result(counts[split]) for method, acc in methods.items()}
              for split, methods in accumulators.items()}
    for methods in pooled.values():
        for score in methods.values():
            score.update(improvements(methods["uncorrected_dtm"], score))
            for part in ("startup", "full_history"):
                score[part].update(improvements(methods["uncorrected_dtm"][part], score[part]))
    report = {"schema": SCHEMA, "generation": generation, "methods": list(METHODS), "splits": pooled,
              "policy_identity": identity, "case_store_identity": case_store.identity,
              "failed_cases": failed, "failure_examples": examples, "teacher_used": False,
              "include_training": "train" in splits, "wall_seconds": time.perf_counter() - started,
              "status": "failed" if failed else "complete"}
    write_json(root / "aggregate_metrics.json", report)
    return report
