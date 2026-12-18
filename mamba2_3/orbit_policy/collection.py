"""Explicit, resumable constant-S1 / fixed-policy collection, without S labels.

No native session, case draw or job is started by import. ``opener`` injection
exists for isolated artificial collector tests; production uses the real bridge.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import socket
import time
import uuid

import numpy as np

from . import SCHEMA
from .contracts import ensure_output_path, native_identity
from .features import HISTORY_STARTUP, history_window, observe_features
from .io import fingerprint, load_episode, read_json, save_episode, sha256, validate_episode, write_json


_ARRAY_KEYS = ("times", "states", "reference", "features", "applied_S", "decision_times", "reference_times")
_PATCH_KEYS = {"utc_start", "utc_end", "a_km", "rishin_e", "i_rad", "LargeOmega_rad", "small_omega_rad", "heikin_M0_rad"}


def _case_check(config, case, generation, policy, policy_identity):
    if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", case["id"]) or case["id"] in (".", ".."):
        raise ValueError("safe case id is required")
    if case.get("split") not in ("train", "validation", "test"):
        raise ValueError("invalid case split")
    if not isinstance(case.get("patch"), dict) or not _PATCH_KEYS.issubset(case["patch"]):
        raise ValueError("case must include persisted epoch and six orbital elements")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("invalid collection generation")
    if config.get("warmup_sec", 0) != 0 or config.get("history_startup", HISTORY_STARTUP) != HISTORY_STARTUP:
        raise ValueError("collection preserves zero warmup / repeat-initial history")
    if generation:
        if case["split"] != "train":
            raise ValueError("self-rollout collection accepts train cases only")
        if not callable(policy) or not isinstance(policy_identity, str) or not policy_identity:
            raise ValueError("self-rollout requires a fixed best policy identity")
    elif policy is not None or policy_identity is not None:
        raise ValueError("initial collection is exactly S=1, with no policy")
    if not isinstance(config.get("collection_resource_identity"), str) or not config["collection_resource_identity"]:
        raise ValueError("explicit collection resource provenance is required")


@lru_cache(maxsize=1)
def _source_hashes():
    return {name: sha256(Path(__file__).parent/name) for name in
            ("collection.py", "io.py", "native.py", "features.py")}


def _contract(config, case, generation, policy_identity):
    # Hash small implementation sources once per explicit invocation, not the
    # large shared physics resources for every cached case.
    sources = _source_hashes()
    return fingerprint(dict(schema=SCHEMA, case=case, generation=generation,
                            duration_sec=config["duration_sec"],
                            history_points=config["history_points"],
                            history_startup=HISTORY_STARTUP, initial_scale=1.0,
                            rho_ref=config.get("rho_ref", 1e-12),
                            space_weather=config.get("space_weather"),
                            native={key: value for key, value in config.get("native", {}).items()
                                    if key != "verified_resource_hashes"}, backend=config.get("backend"),
                            resources=config["collection_resource_identity"],
                            policy_identity=policy_identity, sources=sources))


@contextmanager
def _case_lock(directory):
    """Never overlap writers for one case; only local dead POSIX locks recover."""
    directory = ensure_output_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = ensure_output_path(directory/"collection.lock")
    token = uuid.uuid4().hex
    owner = dict(pid=os.getpid(), host=socket.gethostname(), token=token)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        old = read_json(path)
        if os.name != "posix" or old.get("host") != owner["host"]:
            raise RuntimeError("case writer lock exists; verify it is inactive before removing: " + str(path))
        try:
            os.kill(int(old["pid"]), 0)
        except ProcessLookupError:
            path.unlink()
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        else:
            raise RuntimeError("another writer still owns case: " + str(path))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(owner, handle)
            handle.flush()
            os.fsync(handle.fileno())
        yield
    finally:
        if path.exists() and read_json(path).get("token") == token:
            path.unlink()


def _state(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("propagation requires six finite SI state values")
    return value.copy()


def _session_check(sim, case, duration):
    if not np.isfinite(sim.total_seconds) or float(sim.total_seconds)+1e-8 < duration:
        raise ValueError("native case duration mismatch")
    if str(sim.epoch_utc) != str(case["patch"]["utc_start"]):
        raise ValueError("native case epoch mismatch")
    return _state(sim.initial_state)


def _checkpoint(path, episode):
    validate_episode(episode)
    write_json(path, dict(schema=SCHEMA, identity=episode["collection_identity"],
                          checksum=fingerprint(episode), episode=episode))


def _read_checkpoint(path, identity):
    saved = read_json(path)
    if saved.get("schema") != SCHEMA or saved.get("identity") != identity:
        raise ValueError("checkpoint belongs to a different collection/schema")
    if fingerprint(saved["episode"]) != saved.get("checksum"):
        raise ValueError("checkpoint payload checksum mismatch")
    episode = saved["episode"]
    for key in _ARRAY_KEYS:
        if key in episode:
            episode[key] = np.asarray(episode[key], dtype=np.int64 if key in ("times", "decision_times", "reference_times") else np.float64)
    return validate_episode(episode)


def _reference(config, case, directory, identity, opener, duration):
    path = directory/"reference_checkpoint.json"
    work = ensure_output_path(directory/"native_reference")
    with opener(config, case, work, model="nrlmsis2.1") as sim:
        initial = _session_check(sim, case, duration)
        actual_native = native_identity(sim)
        states = [initial]
        if path.is_file():
            saved = read_json(path)
            if (saved.get("schema") != SCHEMA or saved.get("identity") != identity
                    or saved.get("native_identity") != actual_native
                    or fingerprint(dict(states=saved["states"], times=saved.get("times"))) != saved.get("checksum")):
                raise ValueError("reference checkpoint identity/checksum mismatch")
            states = [_state(value) for value in saved["states"]]
            if (not states or len(states) > duration+1 or not np.array_equal(states[0], initial)
                    or saved.get("times") != list(range(len(states)))
                    or saved.get("complete") != (len(states)==duration+1)):
                raise ValueError("reference checkpoint initial state/length mismatch")
        def persist():
            write_json(path, dict(schema=SCHEMA, identity=identity, native_identity=actual_native,
                                  states=states, checksum=fingerprint(dict(states=states, times=list(range(len(states))))),
                                  times=list(range(len(states))), complete=len(states)==duration+1,
                                  native_manifests=sim.manifests))
        try:
            for t in range(len(states)-1, duration):
                states.append(_state(sim.propagate(t, t+1, states[-1].copy(), 1.0)))
                if (t+1) % config["execution"]["checkpoint_every_sec"] == 0:
                    persist()
        except BaseException:
            persist()
            raise
        persist()
        return np.asarray(states), dict(identity=actual_native, manifests=sim.manifests)


def _prior_reference(catalog, case, duration):
    record = catalog.lookup(case["id"], 0)
    if not record or record.get("status") != "complete":
        raise ValueError("self-rollout requires completed initial reference")
    if sha256(record["path"]) != record["sha256"]:
        raise ValueError("initial episode checksum mismatch")
    episode = load_episode(record["path"])
    if episode["case"] != case or episode.get("duration_sec") != duration or not episode["complete"]:
        raise ValueError("initial reference belongs to a different case/duration")
    return episode["reference"], episode


def _collect_locked(config, case, catalog, directory, generation, policy, policy_identity, opener, identity):
    started = time.perf_counter()
    duration = config["duration_sec"]
    progress = lambda t: catalog.set_progress(case["id"], case["split"], generation, "running", t)
    progress(0)
    if generation:
        reference, prior = _prior_reference(catalog, case, duration)
        if prior.get("collection_resource_identity") != config["collection_resource_identity"]:
            raise ValueError("self-rollout cannot mix physics resource versions")
        reference_meta = prior.get("reference_native", {})
    else:
        reference, reference_meta = _reference(config, case, directory, identity, opener, duration)
    with opener(config, case, ensure_output_path(directory/"native_dtm"), model="DTM2020") as sim:
        initial = _session_check(sim, case, duration)
        actual_native = native_identity(sim)
        if not np.array_equal(initial, reference[0]):
            raise ValueError("DTM/NRL initial states differ")
        if generation and actual_native != prior["native_identity"]:
            raise ValueError("DTM physics identity differs from initial collection")
        checkpoint = directory/"checkpoint.json"
        if checkpoint.exists():
            episode = _read_checkpoint(checkpoint, identity)
            n = len(episode["times"])
            if (episode["native_identity"] != actual_native or episode["case"] != case
                    or not np.array_equal(episode["reference"], reference[:n])):
                raise ValueError("resumed DTM/reference identity mismatch")
        else:
            first = observe_features(sim, initial, reference[0], 1.0, 0, config.get("rho_ref", 1e-12))
            episode = dict(schema=SCHEMA, case=case, id=case["id"], case_id=case["id"],
                           split=case["split"], generation=generation, complete=False,
                           duration_sec=duration, collection_kind="self_rollout" if generation else "initial_S1",
                           model_identity=policy_identity, collection_identity=identity,
                           collection_resource_identity=config["collection_resource_identity"],
                           history_startup=HISTORY_STARTUP, history_points=config["history_points"],
                           native_identity=actual_native, native_manifests=sim.manifests,
                           reference_native=reference_meta, times=np.arange(1, dtype=np.int64),
                           reference_times=np.arange(1, dtype=np.int64), states=initial[None,:],
                           reference=reference[:1].copy(), features=first[None,:],
                           applied_S=np.empty(0), decision_times=np.empty(0, dtype=np.int64))
            _checkpoint(checkpoint, episode)
        try:
            for t in range(len(episode["times"])-1, duration):
                S = float(policy(history_window(episode["features"], t, config["history_points"]))) if generation else 1.0
                if not np.isfinite(S):
                    raise ValueError("policy produced a nonfinite signed absolute S")
                # No clipping or candidate-range assumptions: apply this exact S.
                next_state = _state(sim.propagate(t, t+1, episode["states"][-1].copy(), S))
                feature = observe_features(sim, next_state, reference[t+1], S, t+1, config.get("rho_ref", 1e-12))
                episode["states"] = np.vstack((episode["states"], next_state))
                episode["features"] = np.vstack((episode["features"], feature))
                episode["applied_S"] = np.append(episode["applied_S"], S)
                episode["times"] = np.arange(t+2, dtype=np.int64)
                episode["reference_times"] = episode["times"].copy()
                episode["decision_times"] = np.arange(t+1, dtype=np.int64)
                episode["reference"] = reference[:t+2].copy()
                episode["native_manifests"] = sim.manifests
                if (t+1) % config["execution"]["checkpoint_every_sec"] == 0:
                    _checkpoint(checkpoint, episode)
                    progress(t+1)
        except BaseException:
            _checkpoint(checkpoint, episode)
            raise
        episode["complete"] = True
        episode["collection_seconds_this_attempt"] = time.perf_counter()-started
        episode["native_manifests"] = sim.manifests
        validate_episode(episode)
        path = directory/"episode.npz"
        save_episode(path, episode)
        _checkpoint(checkpoint, episode)
        record = dict(case_id=case["id"], split=case["split"], generation=generation,
                      path=str(path), sha256=sha256(path), rows=duration+1, intervals=duration,
                      identity=identity, native_identity=actual_native,
                      collection_kind=episode["collection_kind"])
        catalog.register(record)
        write_json(directory/"complete.json", dict(schema=SCHEMA, **record))
        return dict(case_id=case["id"], generation=generation, status="complete", cached=False, path=str(path))


def collect_case(config, case, catalog, generation=0, policy=None, policy_identity=None, opener=None):
    """Collect one case only when explicitly called; failures retain restart data."""
    _case_check(config, case, generation, policy, policy_identity)
    root = ensure_output_path(config["output_dir"])
    if Path(catalog.root).resolve() != root:
        raise ValueError("catalog/output root mismatch")
    identity = _contract(config, case, generation, policy_identity)
    existing = catalog.lookup(case["id"], generation)
    if existing and existing.get("status") == "complete":
        if existing.get("identity") != identity or sha256(existing["path"]) != existing["sha256"]:
            raise ValueError("completed collection changed; use a new run, never overwrite")
        saved = load_episode(existing["path"])
        if not saved["complete"] or saved.get("collection_identity") != identity:
            raise ValueError("completed episode contract mismatch")
        return dict(case_id=case["id"], generation=generation, status="complete", cached=True, path=existing["path"])
    if opener is None:
        from .native import open_session
        opener = open_session
    directory = ensure_output_path(root/"collections"/f"{generation:03d}"/case["split"]/case["id"])
    start = time.perf_counter()
    with _case_lock(directory):
        if not config["execution"].get("resume", True) and any(directory.glob("*.json")):
            raise ValueError("existing case data cannot be overwritten when resume=false")
        try:
            result = _collect_locked(config, case, catalog, directory, generation, policy,
                                     policy_identity, opener, identity)
        except Exception as error:
            t = 0
            checkpoint = directory/"checkpoint.json"
            if checkpoint.exists():
                try:
                    t = len(_read_checkpoint(checkpoint, identity)["times"])-1
                except (ValueError, KeyError):
                    pass
            detail = dict(schema=SCHEMA, case_id=case["id"], generation=generation,
                          identity=identity, t_TCG=t, error=type(error).__name__+": "+str(error),
                          elapsed_seconds=time.perf_counter()-start)
            failure_path = directory/("failure_"+time.time_ns().__str__()+".json")
            write_json(failure_path, detail)
            catalog.set_progress(case["id"], case["split"], generation, "failed", t, detail["error"])
            return dict(case_id=case["id"], generation=generation, status="failed", error=detail["error"], t_TCG=t)
    result["elapsed_seconds"] = time.perf_counter()-start
    return result


def collect_cases(config, case_iter, catalog, generation=0, policy=None, policy_identity=None):
    """Stream cases with bounded pending work, retaining all per-case statuses."""
    workers = int(config["execution"]["case_workers"])
    if workers < 1:
        raise ValueError("case_workers must be positive")
    # The supplied fixed inference adapter is responsible for safe device access.
    # At most two cases per worker are held, never the 220000-case iterator.
    iterator = iter(case_iter)
    summary = dict(schema=SCHEMA, generation=generation, complete=0, failed=0, cached=0, errors=[])
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending, exhausted = set(), False
        while pending or not exhausted:
            while not exhausted and len(pending) < 2*workers:
                try:
                    case = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                _case_check(config, case, generation, policy, policy_identity)
                pending.add(pool.submit(collect_case, config, case, catalog, generation,
                                        policy, policy_identity))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                summary[result["status"]] += 1
                summary["cached"] += int(result.get("cached", False))
                if result["status"] == "failed" and len(summary["errors"]) < 20:
                    summary["errors"].append(result)
                yield result
            summary["elapsed_seconds"] = time.perf_counter()-start
            write_json(ensure_output_path(Path(config["output_dir"])/f"collection_generation_{generation:03d}.json"), summary)
