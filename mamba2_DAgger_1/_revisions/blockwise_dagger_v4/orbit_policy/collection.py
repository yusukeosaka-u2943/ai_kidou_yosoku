"""Bounded causal collection with separate actual actions and teacher labels.

Generation zero always advances every split with S=1. Later generations contain
train cases only and hold the fixed previous-best policy action for fifty TCG
seconds. Teacher branches never become the adopted trajectory.
"""
from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
import sys
import uuid
from pathlib import Path
import re
import time

import numpy as np

from . import SCHEMA
from .features import FEATURE_NAMES, HISTORY_STARTUP, history_window, observe_features
from .io import atomic_npz, array_fingerprint, fingerprint, load_episode, read_json, save_episode, sha256, write_json


def reference_function(reference, duration):
    if callable(reference):
        return reference
    if hasattr(reference, "at"):
        return reference.at
    values = np.asarray(reference, dtype=float)
    if values.shape != (duration + 1, 6) or not np.isfinite(values).all():
        raise ValueError("reference must contain all finite one-second SI states")
    def at(t):
        if isinstance(t, bool) or not math.isfinite(t) or int(t) != t or not 0 <= t <= duration:
            raise ValueError("reference observation requires an exact available TCG second")
        return values[int(t)].copy()
    return at


def _grid(config):
    duration = config["duration_sec"]
    if isinstance(duration, bool) or not isinstance(duration, int) or duration < 50 or duration % 50:
        raise ValueError("collection duration must be a positive multiple of fifty")
    if config.get("update_interval_sec", 50) != 50 or config.get("warmup_sec", 0) != 0:
        raise ValueError("collection requires fifty-second updates and zero warmup")
    if config.get("history_points", 60) != 60 or config.get("initial_scale", 1.0) != 1.0:
        raise ValueError("collection requires history sixty and initial S=1")
    return duration


def generate_reference(config, case, sim, *, checkpoint=None, resume=None):
    """Explicit NRL reference generation with unchanged initial conditions."""
    from .native import propagate_interval
    duration = _grid(config)
    initial = np.asarray(sim.initial_state, dtype=float).copy()
    if initial.shape != (6,) or not np.isfinite(initial).all() or sim.total_seconds < duration:
        raise ValueError("invalid reference initial state or epoch coverage")
    signature = fingerprint({"schema": SCHEMA, "case": case, "duration": duration,
                             "initial": initial, "resource_identity": config.get("collection_resource_identity"),
                             "model": "nrlmsis2.1"})
    if resume is None:
        states, t = [initial], 0
    else:
        if resume.get("signature") != signature:
            raise ValueError("reference resume identity changed")
        states = [np.asarray(row, dtype=float).copy() for row in resume["reference"]]
        t = int(resume["t_TCG"])
        if t < 0 or t > duration or t % 50 or len(states) != t + 1 or not np.array_equal(states[0], initial):
            raise ValueError("reference checkpoint has inconsistent prefix")
        if np.asarray(states).shape != (t + 1, 6) or not np.isfinite(states).all():
            raise ValueError("reference checkpoint has nonfinite states")
    while t < duration:
        rows = np.asarray(propagate_interval(sim, t, t + 50, states[-1].copy(), 1.0,
                                            sample_interval_sec=1), dtype=float)
        if rows.shape != (50, 6) or not np.isfinite(rows).all():
            raise ValueError("reference interval must contain fifty finite states")
        states.extend(row.copy() for row in rows)
        t += 50
        if checkpoint is not None:
            checkpoint({"schema": SCHEMA, "case_id": case["id"], "signature": signature,
                        "t_TCG": t, "complete": t == duration, "reference": np.asarray(states),
                        "model": "nrlmsis2.1"})
    return np.asarray(states)


def _native_settings(config):
    """Physical settings only; resource stat/cache data are not plan identity.

    Verified resource content hashes are already represented by the stable
    collection_resource_identity. Their process-local stat shortcuts can change
    between opens without changing any physical input.
    """
    transient = {"verified_resource_hashes", "verified_resource_identity", "collection_resource_identity",
                 "resource_hash_cache", "resource_cache", "session_cache", "work", "work_dir"}
    return {key: deepcopy(value) for key, value in config.get("native", {}).items()
            if key not in transient and not key.startswith("_") and not key.endswith("_cache")
            and not key.startswith("cache_")}


def _session_identity(sim):
    """Per-case native input/session identity, distinct from global resources."""
    if not getattr(sim, "manifests", None):
        return None
    from .contracts import native_identity
    return native_identity(sim)


def _identity(config, case, reference, generation, policy_identity):
    common = {"schema": SCHEMA, "case": case, "duration_sec": config["duration_sec"],
              "update_interval_sec": 50, "history_points": 60, "history_startup": HISTORY_STARTUP,
              "rho_ref": config.get("rho_ref", 1e-12), "generation": generation,
              "policy_identity": policy_identity, "reference_identity": fingerprint(np.asarray(reference)),
              "native_identity": config.get("collection_resource_identity", fingerprint(_native_settings(config))),
              "native_settings": _native_settings(config),
              "space_weather": deepcopy(config.get("space_weather", {})),
              "physics": deepcopy(config.get("physics", {})),
              "integration": deepcopy(config.get("integration", {})),
              "experiment_profile": config.get("experiment_profile")}
    if case["split"] == "train":
        common["teacher_search"] = config["search"]
    return fingerprint(common), common


def generate_episode(config, case, reference, sim, *, generation=0, policy=None,
                     policy_identity=None, checkpoint=None, record_callback=None,
                     resume=None, stop_after_sec=None):
    """Collect one episode; tiny fake two-interval checks may stop and resume.

    The returned episode is also its checkpoint: only completed fifty-second
    intervals are committed, and no candidate branch state is copied into it.
    """
    from .native import propagate_interval
    duration = _grid(config)
    split = case["split"]
    if split not in ("train", "validation", "test"):
        raise ValueError("unknown case split")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("generation must be a nonnegative integer")
    if generation == 0:
        if policy is not None or policy_identity is not None:
            raise ValueError("initial collection always advances with S=1 and no policy")
    elif split != "train" or policy is None or not policy_identity:
        raise ValueError("DAgger collection requires a train case and fixed previous-best policy identity")
    if stop_after_sec is not None and (isinstance(stop_after_sec, bool) or not isinstance(stop_after_sec, int)
                                       or not 0 <= stop_after_sec <= duration or stop_after_sec % 50):
        raise ValueError("stop boundary must lie on the fifty-second grid")
    reference = np.asarray(reference, dtype=float)
    reference_at = reference_function(reference, duration)
    initial = np.asarray(sim.initial_state, dtype=float).copy()
    if initial.shape != (6,) or not np.array_equal(initial, reference_at(0)) or sim.total_seconds < duration:
        raise ValueError("DTM and NRL must share exactly the same finite initial state and full epoch")
    signature, provenance = _identity(config, case, reference, generation, policy_identity)
    train = split == "train"
    response_keys = ("position_response_S", "position_response_J_m2",
                     "position_response_count", "position_response_interval_valid")
    response_rows = {key: [] for key in response_keys}
    response_budget = int(config["search"]["candidate_budget"]) if train else 0
    if train:
        from .position_response import RESPONSE_SCHEMA, response_from_record, validate_position_response
    start_time = time.perf_counter()
    calls_base=getattr(sim,"calls",0) or 0
    requests_base=getattr(sim,"request_seconds",0.) or 0.
    prior_performance={} if resume is None else deepcopy(resume.get("performance",{}))
    if resume is None:
        t, previous = 0, 1.0
        states = [initial.copy()]
        features = [observe_features(sim, initial.copy(), reference_at(0), previous, 0, config.get("rho_ref", 1e-12))]
        audits = [deepcopy(sim.last_feature_audit)]
        applied, decisions = [], []
        labels, valid, identifiable, statuses = [], [], [], []
    else:
        if resume.get("identity") != signature or resume.get("schema") != SCHEMA:
            raise ValueError("collection resume identity/config/case/reference/policy changed")
        if not train and any(key.startswith("teacher_") or key.startswith("position_response_") or key == "response_schema" for key in resume):
            raise ValueError("validation/test checkpoints cannot contain teacher/response targets")
        t, previous = int(resume["t_TCG"]), float(resume["S_previous"])
        if not 0 <= t <= duration or t % 50:
            raise ValueError("collection resume is not at a committed control boundary")
        k = t // 50
        states = [np.asarray(row, dtype=float).copy() for row in resume["states"]]
        features = [np.asarray(row, dtype=float).copy() for row in resume["features"]]
        applied, decisions = list(resume["applied_S"]), list(resume["decision_times"])
        audits = deepcopy(resume["feature_audits"])
        if (np.asarray(states).shape != (t + 1, 6) or np.asarray(features).shape != (k + 1, len(FEATURE_NAMES))
                or len(audits) != k + 1 or len(applied) != k or decisions != list(range(0, t, 50))
                or not np.array_equal(states[0], initial) or not np.array_equal(resume["reference"], reference[:t + 1])
                or (k and previous != applied[-1])):
            raise ValueError("collection checkpoint prefixes are inconsistent")
        if not all(np.isfinite(values).all() for values in (states, features, applied, [previous])):
            raise ValueError("collection checkpoint contains nonfinite actual data")
        if generation == 0 and any(float(value) != 1.0 for value in applied):
            raise ValueError("initial checkpoint actions must all be S=1")
        if train:
            validate_position_response(resume)
            if resume["position_response_S"].shape[1] != response_budget:
                raise ValueError("response budget changed across collection resume")
            response_rows = {key: [np.array(row, copy=True) for row in resume[key]] for key in response_keys}
            labels, valid, identifiable, statuses = (list(resume[name]) for name in
                ("teacher_S", "teacher_valid", "teacher_identifiable", "teacher_status"))
            if any(len(values) != k for values in (labels, valid, identifiable, statuses)):
                raise ValueError("teacher checkpoint prefix length mismatch")
            for label, mask, known, text in zip(labels, valid, identifiable, statuses):
                status = json.loads(text)
                if bool(mask) != bool(known and math.isfinite(label)) or status.get("valid") != bool(mask):
                    raise ValueError("teacher checkpoint mask/status mismatch")
                if not mask and not math.isnan(label):
                    raise ValueError("invalid teacher labels must remain NaN, never fabricated")
        else:
            labels, valid, identifiable, statuses = [], [], [], []

    def payload():
        k = len(applied)
        episode = {"schema": SCHEMA, "id": case["id"], "case_id": case["id"], "split": split,
                   "case": deepcopy(case), "generation": generation, "complete": t == duration, "data_role": "collection",
                   "identity": signature, "t_TCG": t, "S_previous": previous,
                   "duration_sec": duration, "update_interval_sec": 50, "feature_interval_sec": 50,
                   "position_sample_interval_sec": 1, "history_startup": HISTORY_STARTUP,
                   "collection_kind": "initial_s1" if generation == 0 else "self_rollout",
                   "policy_identity": policy_identity, "native_identity": provenance["native_identity"],
                   "collection_resource_identity": provenance["native_identity"],
                   "native_identity_scope": "global_collection_resources",
                   "native_session_identity": _session_identity(sim),
                   "reference_identity": provenance["reference_identity"], "provenance": provenance,
                   "times": np.arange(t + 1, dtype=np.int64), "states": np.asarray(states),
                   "reference": reference[:t + 1].copy(), "feature_times": np.arange(0, t + 1, 50, dtype=np.int64),
                   "features": np.asarray(features), "feature_audits": deepcopy(audits),
                   "decision_times": np.asarray(decisions, dtype=np.int64), "applied_S": np.asarray(applied, dtype=float),
                   "history_valid_points": np.minimum(np.arange(k + 1) + 1, 60),
                   "history_padded_points": 60 - np.minimum(np.arange(k + 1) + 1, 60),
                   "action_semantics": "absolute signed S held for the entire next fifty TCG seconds",
                   "reference_kind": "NRLMSIS 2.1 simulation", "reference_model": "nrlmsis2.1",
                   "native_manifests": deepcopy(getattr(sim, "manifests", [])),
                   "performance": {"native_calls": (prior_performance.get("native_calls",0) or 0)+max(0,(getattr(sim,"calls",0) or 0)-calls_base),
                      "request_seconds": (prior_performance.get("request_seconds",0.) or 0.)+max(0.,(getattr(sim,"request_seconds",0.) or 0.)-requests_base),
                      "wall_seconds": (prior_performance.get("wall_seconds",prior_performance.get("collection_seconds_this_invocation",0.)) or 0.)+(time.perf_counter()-start_time),
                      "collection_seconds_this_invocation":time.perf_counter()-start_time,
                      "timing_scope":"cumulative DTM collection plus teacher trials; excludes prior NRL generation/startup"},
                   "failure": None}
        if train:
            decoded = [json.loads(text) for text in statuses]
            episode.update(response_schema=RESPONSE_SCHEMA,
                position_response_S=np.asarray(response_rows["position_response_S"], dtype=np.float64).reshape(k, response_budget),
                position_response_J_m2=np.asarray(response_rows["position_response_J_m2"], dtype=np.float64).reshape(k, response_budget),
                position_response_count=np.asarray(response_rows["position_response_count"], dtype=np.int64).reshape(k),
                position_response_interval_valid=np.asarray(response_rows["position_response_interval_valid"], dtype=bool).reshape(k, response_budget-1))
            episode.update(teacher_S=np.asarray(labels, dtype=float), teacher_valid=np.asarray(valid, dtype=bool),
                           teacher_identifiable=np.asarray(identifiable, dtype=bool),
                           teacher_status=np.asarray(statuses, dtype=str), teacher_generation_complete=t == duration,
                           teacher_search_provenance=deepcopy(config["search"]),
                           teacher_row_counts={"total": k, "valid": sum(valid),
                             "unidentifiable": sum(item["status"] == "unidentifiable" for item in decoded),
                             "failed": sum(item["status"] == "failed" for item in decoded),
                             "budget_limited": sum(item["status"] == "budget_limited" for item in decoded),
                             "candidate_failures": sum(item.get("failures", 0) for item in decoded)})
        return episode

    while t < duration and (stop_after_sec is None or t < stop_after_sec):
        current = states[-1].copy()
        row_index = t // 50
        history = history_window(np.asarray(features), row_index, 60)
        # Select the actual action solely from the real history BEFORE searching.
        used = 1.0 if generation == 0 else float(policy(history.copy()))
        if not math.isfinite(used):
            raise ValueError("fixed behavior policy produced a nonfinite absolute S")
        if train:
            from .teacher import label_interval
            label = label_interval(config, case, sim, t, current.copy(), previous, reference_at, history=history.copy())
            record = label["record"]
            response = response_from_record(record, response_budget)
            record["position_response_fingerprint"] = fingerprint({key: array_fingerprint(np.asarray(value)) for key, value in response.items()})
            for key in response_keys:
                response_rows[key].append(np.array(response[key], copy=True))
            status = {key: value for key, value in record.items() if key not in ("candidates", "initial_state_si", "evaluation_offsets_sec")}
            labels.append(float(label["teacher_S"]))
            valid.append(bool(label["teacher_valid"]))
            identifiable.append(bool(label["teacher_identifiable"]))
            statuses.append(json.dumps(status, sort_keys=True, allow_nan=False))
            if record_callback is not None:
                record_callback({**record, "schema": SCHEMA, "case_id": case["id"], "split": split,
                                 "generation": generation, "history_row_index": row_index,
                                 "history_fingerprint": fingerprint(history), "applied_S": used,
                                 "teacher_S": float(label["teacher_S"]) if label["teacher_valid"] else None})
        # This is ALWAYS a separate propagation of the actual action. Never use
        # a selected teacher candidate's payload, even when its S equals used.
        dense = np.asarray(propagate_interval(sim, t, t + 50, current.copy(), used,
                                             sample_interval_sec=1), dtype=float)
        if dense.shape != (50, 6) or not np.isfinite(dense).all():
            raise ValueError("actual held action must produce fifty finite dense states")
        states.extend(row.copy() for row in dense)
        applied.append(used)
        decisions.append(t)
        previous, t = used, t + 50
        features.append(observe_features(sim, states[-1].copy(), reference_at(t), previous, t, config.get("rho_ref", 1e-12)))
        audits.append(deepcopy(sim.last_feature_audit))
        if checkpoint is not None:
            checkpoint(payload())
    return payload()


def _verify_file_hash(path, expected):
    """Check byte integrity before any NPZ/episode deserialization."""
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("saved data require an explicit SHA-256 receipt")
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"saved data SHA-256 mismatch: {Path(path).name}")
    return actual


def _load_catalog_episode(record, *, run_root=None, require_complete=False, store=None):
    """Incomplete catalog progress is never interpreted as a cached episode."""
    if record is None or record.get("status") != "complete":
        if require_complete:
            raise ValueError("a completed catalog episode is required")
        return None
    from .contracts import ensure_output_path
    path = ensure_output_path(record["path"]) if store is None else store.resolve(record["artifact_id"],expected_hash=record["sha256"])
    if run_root is not None and store is None:
        path.relative_to(Path(run_root).resolve())
    _verify_file_hash(path, record.get("sha256"))
    episode = load_episode(path) if store is None else load_episode(path,store=store)
    if not episode.get("complete"):
        raise ValueError("complete catalog entry points to an incomplete episode")
    for key in ("case_id", "split", "generation", "identity", "native_identity"):
        if episode.get(key) != record.get(key):
            raise ValueError("catalog/episode metadata mismatch: " + key)
    return episode


def _validate_completed_episode(config, case, episode, generation, policy_identity):
    signature, _ = _identity(config, case, episode["reference"], generation, policy_identity)
    if (not episode.get("complete") or episode.get("case") != case
            or episode.get("policy_identity") != policy_identity or episode.get("generation") != generation
            or episode.get("data_role", "collection") != "collection"
            or episode.get("duration_sec") != config["duration_sec"] or episode.get("identity") != signature):
        raise ValueError("completed collection configuration/case/reference/policy identity changed")
    if episode.get("native_identity") != config["collection_resource_identity"]:
        raise ValueError("completed collection resource identity changed")
    if case["split"] == "train" and episode.get("teacher_search_provenance") != config["search"]:
        raise ValueError("completed teacher search plan changed")
    return episode


def _receipt_path(path):
    path = Path(path)
    return path.with_name(path.name + ".sha256.json")


def _write_receipt(path, *, identity, complete):
    receipt = {"schema": SCHEMA, "sha256": sha256(path), "identity": identity, "complete": bool(complete)}
    write_json(_receipt_path(path), receipt)
    return receipt


def _read_receipt(path):
    receipt = read_json(_receipt_path(path))
    if receipt.get("schema") != SCHEMA:
        raise ValueError("saved data receipt schema mismatch")
    _verify_file_hash(path, receipt.get("sha256"))
    return receipt


def _save_reference(path, payload, plan):
    metadata = {key: value for key, value in payload.items() if key != "reference"}
    metadata["plan"] = plan
    atomic_npz(path, reference=np.asarray(payload["reference"]),
               metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)))
    _write_receipt(path, identity=fingerprint(plan), complete=payload["complete"])


def _load_reference(path, plan):
    receipt = _read_receipt(path)
    if receipt.get("identity") != fingerprint(plan):
        raise ValueError("reference receipt plan changed")
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
        if metadata.get("plan") != plan or metadata.get("complete") != receipt.get("complete"):
            raise ValueError("reference checkpoint plan/completion changed")
        return {**metadata, "reference": archive["reference"].copy()}


def _load_episode_cache(path, *, store=None):
    receipt = _read_receipt(path)
    episode = load_episode(path) if store is None else load_episode(path,store=store)
    if episode.get("identity") != receipt.get("identity") or episode.get("complete") != receipt.get("complete"):
        raise ValueError("episode integrity receipt metadata mismatch")
    return episode


def _save_episode_cache(path, episode, *, store=None, reference_descriptor=None):
    if store is None:artifact=save_episode(path,episode)
    else:artifact=save_episode(path,episode,store=store,reference_descriptor=reference_descriptor)
    receipt=dict(schema=SCHEMA,sha256=artifact["sha256"],identity=episode["identity"],complete=episode["complete"],artifact=artifact)
    # An idempotent save may return a valid archived artifact without a workspace copy.
    if Path(path).is_file() and sha256(path)==artifact["sha256"]:write_json(_receipt_path(path),receipt)
    return receipt


def _case_directory(run_root, case, generation):
    """Guard the resolved destination before mkdir or any owned-file write."""
    from .contracts import ensure_output_path
    root = ensure_output_path(run_root)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case["id"]) or case["split"] not in ("train", "validation", "test"):
        raise ValueError("unsafe case path or split")
    from .blocks import case_directory
    directory = case_directory(root,case,generation)
    directory.relative_to(root)
    return directory


class CaseLockedError(RuntimeError):
    pass


@contextmanager
def _case_write_lock(directory, case_id, generation):
    """An exclusive owned target lock; existing locks are never auto-cleared."""
    from .contracts import ensure_output_path
    directory = ensure_output_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the raw child path: O_EXCL must see even a dangling existing
    # symlink as an occupied lock, rather than following it to a new target.
    path = directory / ".collection.lock"
    token = uuid.uuid4().hex
    payload = {"schema": SCHEMA, "token": token, "pid": os.getpid(),
               "case_id": case_id, "generation": generation}
    try:
        handle = path.open("x", encoding="utf-8", newline="\n")
    except FileExistsError as exc:
        raise CaseLockedError(f"case is already locked; existing lock retained: {path}") from exc
    owned_stat = os.fstat(handle.fileno())
    try:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        yield
    finally:
        original = sys.exc_info()[1]
        try:
            current_stat = path.lstat()
            current = json.loads(path.read_text(encoding="utf-8"))
            if ((current_stat.st_dev, current_stat.st_ino) != (owned_stat.st_dev, owned_stat.st_ino)
                    or current.get("token") != token):
                raise CaseLockedError("case lock ownership changed; lock retained")
            path.unlink()
        except Exception as cleanup_error:
            if original is None:
                raise
            original.add_note(f"case lock release failed; lock retained: {cleanup_error}")
        finally:
            handle.close()


def _record_failure(catalog, case, generation, committed_t, error):
    """Failure reporting cannot hide the original error or reread bad bytes."""
    try:
        catalog.set_progress(case["id"], case["split"], generation, "failed", committed_t,
                             error=f"{type(error).__name__}: {error}")
    except Exception as report_error:
        error.add_note(f"failed to record collection failure: {type(report_error).__name__}: {report_error}")


def collect_case(config, case, catalog, generation=0, policy=None, policy_identity=None, opener=None):
    """Explicit per-case stage. Existing ownership locks require human review."""
    from .native import open_session
    _grid(config)
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("generation must be a nonnegative integer")
    if generation and (case["split"] != "train" or policy is None or not policy_identity):
        raise ValueError("only fixed-policy train cases may enter a later generation")
    if generation == 0 and (policy is not None or policy_identity is not None):
        raise ValueError("generation zero requires S=1 initial collection")
    if not config.get("collection_resource_identity"):
        raise ValueError("explicit resource verification is required before collection")
    directory = _case_directory(catalog.run_root, case, generation)
    with _case_write_lock(directory, case["id"], generation):
        return _collect_locked_case(config, case, catalog, directory, generation, policy,
                                    policy_identity, open_session if opener is None else opener)


def _teacher_audit_record(record,config,reference_descriptor):
    """Full default, or explicit compact audit without claiming absent detail."""
    value=deepcopy(record)
    mode=config.get("storage",{}).get("teacher_record_mode","full")
    if mode not in ("full","audit"):raise ValueError("unknown teacher record mode")
    value.update(record_mode=mode,reference_descriptor=deepcopy(reference_descriptor),
        physical_resource_identity=config["collection_resource_identity"],
        algorithm={"name":config["search"].get("algorithm","brent_unbounded_v1"),"version":"brent-raid-mixed-v3",
                   "determinism":"deterministic; no random teacher proposals","settings":deepcopy(config["search"]),
                   "source_sha256":{name:sha256(Path(__file__).parent/name) for name in ("search.py","teacher.py")}})
    if mode=="audit":
        candidates=value.pop("candidates",[])
        value.update(candidate_details_omitted=True,candidate_details_sha256=fingerprint(candidates),
                     attempted_S=[row["S"] for row in candidates],
                     failed_candidates=[{key:row.get(key) for key in ('S','error_type','error')} for row in candidates if row.get('failed')],
                     omitted_fields=['per-candidate successful objectives/endpoints/full audits','detailed numerical payloads beyond failure summary'],
                     reproduction="same initial state/history/NRL/config/native hashes and deterministic algorithm required; no physical recomputation verified")
    else:value["candidate_details_omitted"]=False
    return value


def _completion_record(case,generation,episode,artifact,path):
    """Stable completed artifact receipt; never assumes a workspace copy exists."""
    row=dict(case_id=case['id'],split=case['split'],generation=generation,path=str(path),sha256=artifact['sha256'],
        artifact_id=artifact['artifact_id'],reference_descriptor=episode['reference_descriptor'],block_id=episode['block_id'],
        intervals=len(episode['applied_S']),rows=len(episode['features']),dense_rows=len(episode['states']),
        identity=episode['identity'],native_identity=episode['native_identity'],collection_resource_identity=episode['native_identity'],
        native_identity_scope='global_collection_resources',native_session_identity=episode.get('native_session_identity'),
        collection_kind=episode['collection_kind'])
    if case['split']=='train':row.update(teacher_row_counts=episode['teacher_row_counts'],teacher_audit=episode['teacher_audit'],
        response_schema=episode['response_schema'])
    return row


def _collect_locked_case(config, case, catalog, directory, generation, policy, policy_identity, opener):
    from contextlib import nullcontext
    from .blocks import block_for_case
    from .checkpoints import EpisodeJournal,ReferenceJournal
    from .io import RecordWriter,find_episode
    from .reference_store import ReferenceStore
    duration=_grid(config);store=catalog.artifacts;block_id=block_for_case(case)
    episode_path=directory/"episode.npz";progress_path=directory/"progress.json"
    candidate_path=directory/"candidates.jsonl.gz"
    if case["split"]!="train" and candidate_path.exists():raise ValueError("validation/test contains forbidden teacher candidate data")
    existing=catalog.lookup(case["id"],generation)
    if existing is not None and existing.get("status")=="complete":
        saved=catalog.load(existing)
        _validate_completed_episode(config,case,saved,generation,policy_identity)
        return dict(case_id=case["id"],split=case["split"],generation=generation,status="complete",resumed=True,path=existing["path"])
    from .io import find_episode
    recovered=find_episode(store,case,generation,duration_sec=duration,data_role='collection',policy_identity=policy_identity)
    if recovered is not None:
        recovered_path=store.resolve(recovered['artifact_id'],recovered['sha256'])
        recovered_episode=load_episode(recovered_path,store=store)
        _validate_completed_episode(config,case,recovered_episode,generation,policy_identity)
        catalog.register(_completion_record(case,generation,recovered_episode,recovered,recovered_path))
        return dict(case_id=case['id'],split=case['split'],generation=generation,status='complete',resumed=True,path=str(recovered_path))
    committed_t=0 if existing is None else int(existing.get("t_TCG",0))
    catalog.set_progress(case["id"],case["split"],generation,"running",committed_t)
    try:
        reference_store=ReferenceStore(store)
        existing_artifact=find_episode(store,case,generation,duration_sec=duration,data_role="collection",policy_identity=policy_identity)
        if existing_artifact is not None:
            existing_path=store.resolve(existing_artifact["artifact_id"],expected_hash=existing_artifact["sha256"])
            episode=load_episode(existing_path,store=store)
            _validate_completed_episode(config,case,episode,generation,policy_identity)
            reference_descriptor=episode["reference_descriptor"]
            artifact=existing_artifact
            resume=None
        else:
            if episode_path.exists():raise ValueError("unregistered workspace episode preserved; refusing implicit overwrite/recalculation")
            if generation:
                base_record=catalog.lookup(case["id"],0)
                if base_record is None or base_record.get("status")!="complete":raise ValueError("DAgger requires completed initial S1 reference")
                base=catalog.load(base_record)
                _validate_completed_episode(config,case,base,0,None)
                reference_descriptor=base["reference_descriptor"]
                reference=reference_store.load(reference_descriptor,case=case)
            else:
                plan={"schema":SCHEMA,"case":case,"duration_sec":duration,
                      "resource_identity":config["collection_resource_identity"],"model":"nrlmsis2.1",
                      "native_settings":_native_settings(config),"space_weather":deepcopy(config.get("space_weather",{})),
                      "physics":deepcopy(config.get("physics",{})),"integration":deepcopy(config.get("integration",{})),
                      "experiment_profile":config.get("experiment_profile")}
                reference_descriptor=reference_store.find(case,provenance=plan,block_id=block_id)
                if reference_descriptor is not None:
                    reference=reference_store.load(reference_descriptor,case=case,provenance=plan)
                else:
                    reference_journal=ReferenceJournal(directory/"_resume/reference",plan=plan)
                    reference_resume=reference_journal.resume() if reference_journal.exists else None
                    if reference_resume is not None and reference_resume["complete"]:
                        reference=reference_resume["reference"]
                    else:
                        with opener(config,case,directory/"native_work",model="nrlmsis2.1") as sim:
                            reference=generate_reference(config,case,sim,resume=reference_resume,checkpoint=reference_journal.save_prefix)
                    reference_descriptor=reference_store.put(case,reference,provenance=plan,block_id=block_id)
            reference_function(reference,duration)
            signature,_=_identity(config,case,reference,generation,policy_identity)
            journal=EpisodeJournal(directory/"_resume/episode",store=store,identity=signature,reference_descriptor=reference_descriptor)
            resume=journal.resume(reference) if journal.exists else None
            if resume is not None:committed_t=int(resume["t_TCG"])
            records=0 if resume is None else len(resume["decision_times"])
            writer=RecordWriter(candidate_path,retain_before_t=committed_t,retain_count=records) if case["split"]=="train" else nullcontext(None)
            def commit(payload):
                nonlocal committed_t
                cursor=journal.save_prefix(payload)
                committed_t=int(cursor["t_TCG"])
                write_json(progress_path,dict(schema=SCHEMA,identity=payload["identity"],case_id=case["id"],split=case["split"],
                    generation=generation,t_TCG=committed_t,intervals=committed_t//50,complete=payload["complete"],
                    checkpoint_kind="append_journal_v2",journal_cursor_sha256=sha256(journal.cursor_path),
                    reference_id=reference_descriptor["reference_id"]))
                catalog.set_progress(case["id"],case["split"],generation,"running",committed_t)
            with writer as stream:
                callback=None if stream is None else lambda record:stream(_teacher_audit_record(record,config,reference_descriptor))
                with opener(config,case,directory/"native_work",model="DTM2020") as sim:
                    episode=generate_episode(config,case,reference,sim,generation=generation,policy=policy,policy_identity=policy_identity,
                        checkpoint=commit,record_callback=callback,resume=resume)
            episode["reference_descriptor"]=reference_descriptor
            episode["block_id"]=block_id
            if case["split"]=="train":
                episode["teacher_audit"]=store.register_file(candidate_path,"teacher_audit",block_id=block_id,
                    metadata=dict(logical_key=f"{case['id']}:{generation}:teacher-audit",case_id=case["id"],generation=generation,
                                  identity=episode["identity"],complete=True,record_mode=config.get("storage",{}).get("teacher_record_mode","full"),
                                  reference_id=reference_descriptor["reference_id"]))
            receipt=_save_episode_cache(episode_path,episode,store=store,reference_descriptor=reference_descriptor)
            artifact=receipt["artifact"]
        record=_completion_record(case,generation,episode,artifact,store.resolve(artifact['artifact_id'],artifact['sha256']))
        catalog.register(record)
        catalog.set_progress(case["id"],case["split"],generation,"complete",duration)
        return dict(case_id=case["id"],split=case["split"],generation=generation,status="complete",resumed=resume is not None,path=str(episode_path))
    except Exception as exc:
        _record_failure(catalog,case,generation,committed_t,exc)
        raise

def collect_cases(config, case_iter, catalog, generation=0, policy=None, policy_identity=None):
    """Lazy generator with at most case_workers in-flight cases/futures.

    Each worker holds only its current episode. A completed result is yielded
    before another input case is consumed, so backpressure reaches the iterator.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    workers = config.get("execution", {}).get("case_workers", 1)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("case_workers must be a positive integer")
    eligible = (case for case in case_iter if not generation or case["split"] == "train")
    if workers == 1:
        for case in eligible:
            yield collect_case(config, case, catalog, generation=generation,
                               policy=policy, policy_identity=policy_identity)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="case-collection") as pool:
        pending = set()
        for _ in range(workers):
            case = next(eligible, None)
            if case is None:
                break
            pending.add(pool.submit(collect_case, config, case, catalog, generation,
                                    policy, policy_identity))
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                pending.remove(future)
                yield future.result()
                case = next(eligible, None)
                if case is not None:
                    pending.add(pool.submit(collect_case, config, case, catalog, generation,
                                            policy, policy_identity))






