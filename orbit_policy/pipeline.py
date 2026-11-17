"""Versioned case planning, real propagation, imitation, DAgger and evaluation."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
import math
import time
import traceback
import threading

import numpy as np

from . import SCHEMA
from .cases import load_or_create_manifest, validate_manifest
from .environment import inspect_environment
from .features import FEATURE_NAMES, FEATURE_UNITS, history_window, HISTORY_STARTUP
from .io import (RecordWriter, atomic_npz, capture_rng, fingerprint, iter_records,
                 load_episode, read_json, restore_rng, save_episode, sha256, write_json)
from .native import open_session
from .rollout import policy_rollout
from .teacher import TeacherGenerationError, generate_episode

_PLOT_LOCK = threading.Lock()


def root(config):
    return Path(config["output_dir"])


def _source_hashes():
    base = Path(__file__).parent
    return {str(p.relative_to(base)): sha256(p) for p in base.rglob("*.py")
            if not any(part in ("runs", "__pycache__", "native_build") or part.startswith(".test_tmp") for part in p.relative_to(base).parts)}


def _native_identity(sim):
    manifest = sim.manifests[-1]
    if manifest.get("backend") == "analytic_mock_TEST_ONLY":
        return fingerprint(manifest)
    return fingerprint({k: manifest.get(k) for k in (
        "exe_sha256", "input_sha256", "resources", "initial_state_si", "epoch_utc", "transport_provenance")})


def _teacher_algorithm():
    base = Path(__file__).parent
    return {name: sha256(base / name) for name in ("teacher.py", "search.py", "features.py")}


def collection_config(config):
    """Delta/h affect training, not reference or initial teacher propagation."""
    result=deepcopy(config)
    result.pop("position_loss",None)
    result.pop("config_path",None)
    return result


def _same_config(config):
    saved = root(config) / "config.resolved.json"
    if saved.exists() and read_json(saved) != config:
        raise ValueError("output belongs to another configuration; select a new output_dir")


def plan(config):
    from .preflight import inspect_data
    directory = root(config)
    config_file = directory / "config.resolved.json"
    if not config_file.exists() and directory.exists() and any(directory.iterdir()):
        raise FileExistsError("refusing to reuse a nonempty directory without this experiment's configuration")
    directory.mkdir(parents=True, exist_ok=True)
    _same_config(config)
    manifest = load_or_create_manifest(config, directory / "cases.json")
    write_json(config_file, config)
    inspect_environment(directory / "environment.json")
    report = inspect_data(config, manifest)
    write_json(directory / "data_coverage.json", report)
    write_json(directory / "feature_schema.json", dict(
        schema=SCHEMA, feature_names=FEATURE_NAMES, feature_units=FEATURE_UNITS,
        sequence_shape=[config["history_points"], 19], history_order="oldest to newest",
        position_velocity_frame="GCRF projected onto one common current NRL RTN basis",
        error_sign="predicted minus current NRL reference", time="elapsed TCG seconds",
        density=f"log10(raw DTM density / {config['rho_ref']} kg/m^3); S separate",
        first_decision=f"t={config['warmup_sec']} applies S directly on the next one-second interval",
        history_startup=HISTORY_STARTUP,
        missing_history="repeat earliest observed state on the left; actual observations only in scaler statistics",
        action="finite signed absolute S; no multiplication by previous S; no positive transform",
        reference="NRLMSIS 2.1 simulation observed at each current second; not measured truth",
        source_sha256=_source_hashes()))
    print(f"Plan: {len(manifest['cases'])} fixed cases; data ready={report.get('all_cases_ready')}", flush=True)
    return manifest, report


def _manifest(config):
    _same_config(config)
    manifest = read_json(root(config) / "cases.json")
    validate_manifest(config, manifest)
    return manifest


def _ready(config):
    from .preflight import require_ready
    report = read_json(root(config) / "data_coverage.json")
    require_ready(report)


def _parallel(config, cases, function):
    # Create shared ancestors once; simultaneous recursive mkdir can report
    # transient access errors in Windows filesystem permission mediators.
    for name in ("work", "cases", "generations", "evaluation"):
        (root(config) / name).mkdir(parents=True, exist_ok=True)
    for case in cases:
        (root(config) / "cases" / case["id"]).mkdir(parents=True, exist_ok=True)
    count = min(config["execution"]["case_workers"], len(cases))
    if count <= 1:
        return [function(case) for case in cases]
    result = {}
    with ThreadPoolExecutor(max_workers=count) as executor:
        tasks = {executor.submit(function, case): case["id"] for case in cases}
        for task in as_completed(tasks):
            result[tasks[task]] = task.result()
    return [result[case["id"]] for case in cases]


def reference_trajectory(config, case):
    directory = root(config) / "cases" / case["id"]
    directory.mkdir(parents=True, exist_ok=True)
    path, provenance = directory / "reference.npz", directory / "reference_manifest.json"
    checkpoint = directory / "reference_checkpoint.json"
    duration = config["duration_sec"]
    with open_session(config, case, root(config) / "work", "nrlmsis2.1") as sim:
        native_id = _native_identity(sim)
        identity = fingerprint(dict(schema=SCHEMA, config=collection_config(config), case=case, native_id=native_id))
        if path.exists():
            saved = read_json(provenance)
            if saved["identity"] != identity or saved["sha256"] != sha256(path):
                raise ValueError("NRL reference provenance changed")
            with np.load(path, allow_pickle=False) as data:
                return data["states"].copy()
        from .reuse_nrl import adopt_reference
        accepted = adopt_reference(config, case, sim, identity, directory)
        if accepted is not None:
            return accepted
        if sim.total_seconds < duration:
            raise ValueError("UTC input envelope does not cover requested TCG duration")
        if checkpoint.exists():
            saved = read_json(checkpoint)
            if saved["identity"] != identity or saved["checksum"] != fingerprint(saved["payload"]):
                raise ValueError("NRL checkpoint provenance/content mismatch")
            states = [np.asarray(row, dtype=float) for row in saved["payload"]["states"]]
            t = saved["payload"]["t_TCG"]
            if len(states) != t + 1 or not np.array_equal(states[0], sim.initial_state):
                raise ValueError("invalid reference restart state")
            restore_rng(saved["payload"]["rng_state"])
        else:
            states, t = [sim.initial_state.copy()], 0
        before = time.perf_counter()
        for now in range(t, duration):
            states.append(sim.propagate(now, now + 1, states[-1].copy(), 1.0))
            if (now + 1) % config["execution"]["checkpoint_every_sec"] == 0 or now + 1 == duration:
                payload = dict(states=states, t_TCG=now + 1, rng_state=capture_rng())
                write_json(checkpoint, dict(identity=identity, payload=payload, checksum=fingerprint(payload)))
        states = np.asarray(states)
        atomic_npz(path, states=states, times=np.arange(duration + 1), schema=np.array(SCHEMA))
        write_json(provenance, dict(identity=identity, native_id=native_id, sha256=sha256(path),
            manifests=sim.manifests, source_sha256=_source_hashes(),
            performance=dict(wall_seconds=time.perf_counter()-before, native_calls=sim.calls,
                             request_seconds=sim.request_seconds)))
        return states


def _generation_case(config, case, generation=0, behavior=None, behavior_identity=None):
    directory = root(config) / "generations" / f"{generation:03d}" / case["id"]
    directory.mkdir(parents=True, exist_ok=True)
    episode_path, metadata_path = directory / "episode.npz", directory / "manifest.json"
    candidate_path, checkpoint_path = directory / "candidates.jsonl.gz", directory / "checkpoint.json"
    local = deepcopy(config)
    local["behavior_policy_id"] = behavior_identity
    try:
        reference = reference_trajectory(config, case)
        with open_session(config, case, root(config) / "work") as sim:
            identity = fingerprint(dict(schema=SCHEMA, config=collection_config(local), case=case, generation=generation,
                reference_sha256=sha256(root(config) / "cases" / case["id"] / "reference.npz"),
                native_id=_native_identity(sim), algorithm=_teacher_algorithm()))
            if episode_path.exists():
                metadata = read_json(metadata_path)
                if metadata["identity"] != identity or metadata["episode_sha256"] != sha256(episode_path) or metadata["candidates_sha256"] != sha256(candidate_path):
                    raise ValueError("saved teacher episode changed or belongs to another run")
                return dict(case_id=case["id"], generation=generation, status="complete", cached=True)
            if generation == 0:
                from .reuse_nrl import adopt_teacher
                if adopt_teacher(config, case, sim, identity, directory, _teacher_algorithm()):
                    return dict(case_id=case["id"], generation=0, status="complete", cached=True,
                                reused_finite_nrl_teacher=True)
            saved, resume = None, None
            if checkpoint_path.exists():
                saved = read_json(checkpoint_path)
                if saved["identity"] != identity or saved["checksum"] != fingerprint(saved["payload"]):
                    raise ValueError("teacher checkpoint model/native/content mismatch")
                resume = saved["payload"]
                restore_rng(saved["rng_state"])
            cutoff = 0 if resume is None else resume["t_TCG"]
            before = time.perf_counter()
            retain_count = 0 if resume is None else resume["records_count"]
            with RecordWriter(candidate_path, retain_before_t=cutoff, retain_count=retain_count) as writer:
                def save(payload):
                    write_json(checkpoint_path, dict(schema=SCHEMA, identity=identity, payload=payload,
                        checksum=fingerprint(payload), rng_state=capture_rng(), record_count=writer.count,
                        model_identity=behavior_identity, source_sha256=_source_hashes()))
                try:
                    episode, _ = generate_episode(local, case, reference, sim, generation=generation,
                        behavior=behavior, checkpoint=save, record_callback=writer,
                        collect_records=False, resume=resume)
                except TeacherGenerationError as exc:
                    save(exc.resume_state)
                    raise
            episode.pop("resume_state", None)
            episode["performance"] = dict(wall_seconds=time.perf_counter()-before,
                native_calls=sim.calls, request_seconds=sim.request_seconds,
                sampled_requests=getattr(sim, "sampled_calls", 0),
                sampled_endpoints=getattr(sim, "sampled_points", 0),
                native_call_unit="one protocol request; a sampled request contains multiple one-second endpoints")
            save_episode(episode_path, episode)
            metadata = dict(schema=SCHEMA, identity=identity, case_id=case["id"], split=case["split"],
                generation=generation, complete=episode["complete"],
                episode_sha256=sha256(episode_path), candidates_sha256=sha256(candidate_path),
                source_sha256=_source_hashes(), performance=episode["performance"],
                continuation_id=episode["continuation_id"], teacher_rows=len(episode["actions"]),
                local_position_loss_context=dict(states="episode.npz:states[t] GCRF m,m/s",
                    times="decision_times TCG seconds", target="reference[t+1,:3] m",
                    case=case, history="features[max(0,t-59):t+1], repeat initial on left"))
            write_json(metadata_path, metadata)
        print(f"Teacher complete: {case['id']} generation={generation}", flush=True)
        return dict(case_id=case["id"], generation=generation, status="complete", cached=False)
    except Exception as exc:
        failure = dict(schema=SCHEMA, case_id=case["id"], split=case["split"], generation=generation,
                       status="failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        write_json(directory / "failure.json", failure)
        return failure


def generate(config):
    if not config["space_weather"]["confirmed"]:
        raise ValueError("confirm space-weather feature definition before collection")
    manifest = _manifest(config)
    _ready(config)
    (root(config) / "generations" / "000").mkdir(parents=True, exist_ok=True)
    rows = _parallel(config, manifest["cases"], lambda case: _generation_case(config, case))
    write_json(root(config) / "generation_status.json", rows)
    if any(row["status"] != "complete" for row in rows):
        raise RuntimeError("teacher generation has failed cases; see generation_status.json; no cases removed or resampled")
    return rows


def _episodes(config, maximum_generation=0):
    cases = _manifest(config)["cases"]
    episodes, candidate_paths = [], []
    for generation in range(maximum_generation + 1):
        for case in cases:
            if generation and case["split"] != "train":
                continue
            directory = root(config) / "generations" / f"{generation:03d}" / case["id"]
            meta = read_json(directory / "manifest.json")
            if meta["episode_sha256"] != sha256(directory / "episode.npz") or meta["candidates_sha256"] != sha256(directory / "candidates.jsonl.gz"):
                raise ValueError("teacher data changed after completion")
            episode = load_episode(directory / "episode.npz")
            if not episode["complete"] or episode["split"] != case["split"] or episode["case_id"] != case["id"]:
                raise ValueError("partial or cross-case/split teacher data")
            episodes.append(episode)
            candidate_paths.append(directory / "candidates.jsonl.gz")
    return episodes, candidate_paths


def train(config, generation=0):
    from .ml import train_policies
    episodes, paths = _episodes(config, generation)
    directory = root(config) / "models" / f"{generation:03d}"
    summary_path = directory / "training_summary.json"
    data_identity = fingerprint([dict(case=e["case_id"], split=e["split"], generation=e["generation"],
                                      features=fingerprint(e["features"]), actions=fingerprint(e["actions"])) for e in episodes])
    if summary_path.exists():
        summary = read_json(summary_path)
        if summary["dataset_identity"] != data_identity or summary["config_fingerprint"] != fingerprint(config):
            raise ValueError("saved training generation belongs to different data/config")
        for path, digest in summary["checkpoint_sha256"].items():
            if sha256(path) != digest:
                raise ValueError("trained checkpoint/scaler changed")
        return summary
    previous = None
    if generation:
        previous = read_json(root(config) / "models" / f"{generation-1:03d}" / "training_summary.json")["policy_result"]
    result = train_policies(episodes, config, directory, previous)
    checkpoints = [result[kind] for kind in result["models"]] + [result["scaler_path"]]
    summary = dict(schema=SCHEMA, generation=generation, policy_result=result,
        dataset_identity=data_identity, config_fingerprint=fingerprint(config),
        checkpoint_sha256={str(p): sha256(p) for p in checkpoints}, source_sha256=_source_hashes())
    write_json(summary_path, summary)
    write_json(root(config) / "training_index.json", dict(generation=generation, summary_path=str(summary_path)))
    return summary


def _saved_rollout(config, case, reference, name, directory, *, policy=None, constant=None, model_identity=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npz"
    manifest_path = directory / f"{name}.manifest.json"
    with open_session(config, case, root(config) / "work") as sim:
        identity = fingerprint(dict(schema=SCHEMA, case=case, config=config, model_identity=model_identity,
                                    native=_native_identity(sim), reference=fingerprint(reference), constant=constant))
        if path.exists():
            meta = read_json(manifest_path)
            if meta["identity"] != identity or meta["sha256"] != sha256(path):
                raise ValueError("evaluation provenance mismatch")
            saved = load_episode(path)
            if saved["complete"]:
                return saved
        episode = policy_rollout(config, case, reference, sim, policy=policy, constant=constant,
            model_identity=model_identity, checkpoint_path=directory / f"{name}.checkpoint.json")
        save_episode(path, episode)
        write_json(manifest_path, dict(identity=identity, sha256=sha256(path), source_sha256=_source_hashes()))
        return episode


def _constant_fit(config, case, reference):
    from .metrics import metric_values
    from .search import scalar_search
    directory = root(config) / "cases" / case["id"] / "constant_baseline"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "best.npz"
    manifest = directory / "search.json"
    with open_session(config, case, root(config) / "work") as sim:
        identity = fingerprint(dict(config=config, case=case, native=_native_identity(sim), reference=fingerprint(reference)))
        if path.exists():
            saved = read_json(manifest)
            if saved["identity"] != identity or saved["sha256"] != sha256(path):
                raise ValueError("constant-S baseline changed")
            return load_episode(path)
        def objective(S):
            episode = policy_rollout(config, case, reference, sim, constant=S)
            if not episode["complete"]:
                raise RuntimeError(str(episode["failures"]))
            error = episode["states"][1:, :3] - reference[1:, :3]
            return float(np.mean(np.sum(error*error, axis=1))), episode, {"hindsight": True}
        S, episode, records = scalar_search(objective, config["constant_search"])
        save_episode(path, episode)
        write_json(manifest, dict(identity=identity, sha256=sha256(path), selected_S=S, search=records,
            interpretation="whole-period hindsight constant-S fit, including t=1..duration; not a deployable causal policy"))
        return episode


def _teacher_evaluation_episode(config, case):
    directory = root(config) / "generations" / "000" / case["id"]
    episode = load_episode(directory / "episode.npz")
    rows = iter_records([directory / "candidates.jsonl.gz"])
    edge, count, failed = 0, 0, 0
    for row in rows:
        count += 1
        edge += bool(row.get("selected_at_search_edge", False))
        failed += sum(bool(candidate.get("failed")) for candidate in row.get("candidates", []))
    episode["search_edge_count"] = edge
    episode["decision_count"] = count
    episode["candidate_failure_count"] = failed
    return episode


def evaluate(config, generation=None):
    from .evaluation import compare_trajectories
    from .metrics import pool_metrics
    from .ml import PolicyPredictor
    if generation is None:
        generation = read_json(root(config) / "training_index.json")["generation"]
    summary = train(config, generation)
    predictors = {name: PolicyPredictor(summary["policy_result"][name]) for name in summary["policy_result"]["models"]}
    cases = _manifest(config)["cases"]
    if not config["evaluation"]["include_training"]:
        cases = [case for case in cases if case["split"] != "train"]
    output = root(config) / "evaluation" / f"{generation:03d}"
    output.mkdir(parents=True, exist_ok=True)
    def run_case(case):
        print(f"Closed-loop evaluation: {case['id']} generation={generation}", flush=True)
        directory = output / case["id"]
        names = ["uncorrected_dtm", *predictors, "search_teacher"]
        if config["evaluation"]["constant_baseline"]:
            names.append("optimal_constant_s")
        trajectories = {name: None for name in names}
        failures = []
        try:
            reference = reference_trajectory(config, case)
        except Exception as exc:
            failures.append(dict(method="NRL_reference", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()))
            with _PLOT_LOCK:
                scores = compare_trajectories(config, None, trajectories, directory)
            result = dict(case_id=case["id"], split=case["split"], scores=scores, failures=failures, status="failed")
            write_json(directory / "case_result.json", result)
            return result
        operations = {
            "uncorrected_dtm": lambda: _saved_rollout(config, case, reference, "uncorrected_dtm",
                root(config) / "cases" / case["id"] / "baseline", constant=1.0),
            "optimal_constant_s": lambda: _constant_fit(config, case, reference),
            "search_teacher": lambda: _teacher_evaluation_episode(config, case)}
        for name in names:
            try:
                if name in operations:
                    trajectories[name] = operations[name]()
                    continue
                predictor = predictors[name]
                checkpoint = summary["policy_result"][name]
                trajectories[name] = _saved_rollout(config, case, reference, name, directory,
                    policy=predictor, model_identity=dict(checkpoint=str(checkpoint), sha256=sha256(checkpoint),
                                                        scaler_sha256=sha256(summary["policy_result"]["scaler_path"])))
            except Exception as exc:
                failures.append(dict(method=name, error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()))
        with _PLOT_LOCK:
            scores = compare_trajectories(config, reference, trajectories, directory)
        result = dict(case_id=case["id"], split=case["split"], scores=scores, failures=failures,
                      status="failed" if failures or any(e is None or not e["complete"] for e in trajectories.values()) else "complete")
        write_json(directory / "case_result.json", result)
        return result
    rows = _parallel(config, cases, run_case)
    write_json(output / "summary.json", rows)
    pooled = {}
    for split in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        pooled[split] = {}
        names = sorted(set(name for row in selected for name in row["scores"]))
        for name in names:
            pooled[split][name] = pool_metrics([row["scores"][name] for row in selected if name in row["scores"]], expected_cases=len(selected))
        if "uncorrected_dtm" in pooled[split]:
            from .metrics import improvements
            for score in pooled[split].values():
                score.update(improvements(pooled[split]["uncorrected_dtm"], score))
    write_json(output / "pooled_by_split.json", pooled)
    write_json(root(config) / "evaluation_index.json", dict(generation=generation, output_dir=str(output)))
    return rows


def dagger(config):
    from .ml import PolicyPredictor
    cases = [case for case in _manifest(config)["cases"] if case["split"] == "train"]
    for generation in range(1, config["dagger"]["rounds"] + 1):
        (root(config) / "generations" / f"{generation:03d}").mkdir(parents=True, exist_ok=True)
        previous = train(config, generation - 1)
        kind = config["dagger"]["policy_kind"]
        path = previous["policy_result"][kind]
        predictor = PolicyPredictor(path)
        identity = dict(kind=kind, checkpoint=str(path), sha256=sha256(path),
                        scaler_sha256=sha256(previous["policy_result"]["scaler_path"]), generation=generation - 1)
        rows = _parallel(config, cases, lambda case: _generation_case(config, case, generation, predictor, identity))
        write_json(root(config) / f"dagger_{generation:03d}_status.json", rows)
        if any(row["status"] != "complete" for row in rows):
            raise RuntimeError("DAgger failed cases retained; training stopped")
        train(config, generation)
    return read_json(root(config) / "training_index.json")


def run(config):
    started = time.perf_counter()
    plan(config)
    generate(config)
    train(config)
    # Train/validation determine selection. Test is evaluated only after all
    # generations are fixed; compare preserved generations on identical cases.
    if config["dagger"]["rounds"]:
        dagger(config)
    results = [evaluate(config, generation) for generation in range(config["dagger"]["rounds"]+1)]
    failed = sum(row["status"] != "complete" for rows in results for row in rows)
    write_json(root(config) / "run_status.json", dict(status="complete" if not failed else "completed_with_failures", schema=SCHEMA,
        failed_case_evaluations=failed,
        wall_seconds=time.perf_counter()-started, generation=read_json(root(config) / "training_index.json")["generation"],
        source_sha256=_source_hashes(), experiment="NRL-reference state observed every second; finite signed absolute-S tracking"))
    return read_json(root(config) / "run_status.json")
