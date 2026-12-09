"""Teacher-free closed-loop inference on fifty-second held absolute controls."""
from copy import deepcopy
from pathlib import Path
import math
import time

import numpy as np

from . import SCHEMA
from .contracts import native_identity
from .features import HISTORY_STARTUP, history_window, observe_features
from .io import fingerprint, load_episode, save_episode, sha256
from .native import propagate_interval


def _grid(config):
    duration = config["duration_sec"]
    if isinstance(duration, bool) or not isinstance(duration, int) or duration < 50 or duration % 50:
        raise ValueError("duration must be a positive multiple of fifty TCG seconds")
    if (config.get("warmup_sec", 0) != 0 or config.get("history_points", 60) != 60
            or config.get("update_interval_sec", 50) != 50 or config.get("feature_interval_sec", 50) != 50
            or config.get("position_sample_interval_sec", 1) != 1
            or config.get("history_startup", HISTORY_STARTUP) != HISTORY_STARTUP):
        raise ValueError("rollout requires causal60x19 history, fifty-second control, and dense1Hz states")
    if config.get("execution", {}).get("max_abs_scale") is not None:
        raise ValueError("signed absolute S cannot have a fixed allowable bound")
    return duration


def policy_rollout(config, case, reference, sim, policy=None, constant=None,
                   checkpoint_path=None, generation=0, policy_identity=None, stop_after_sec=None,
                   artifact_store=None, reference_descriptor=None):
    """Decide at0,50,...,N-50 and observe at0,50,...,N; never decide atN.

    Each committed checkpoint is a complete50-second prefix. A failed native
    interval or endpoint observation leaves that prefix intact. Restart supplies
    the saved actual state, never an NRL state. Policy inference must be frozen
    and deterministic on an explicit raw history, as provided by RawPolicy.
    """
    duration = _grid(config)
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("generation must be a nonnegative integer")
    if (policy is None) == (constant is None):
        raise ValueError("supply exactly one policy or constant absolute S")
    if constant is not None and not math.isfinite(float(constant)):
        raise ValueError("constant absolute S must be finite")
    if policy is not None and checkpoint_path is not None and not policy_identity:
        raise ValueError("a resumable policy requires a fixed policy identity")
    if stop_after_sec is not None and (isinstance(stop_after_sec, bool) or not isinstance(stop_after_sec, int)
                                      or not 0 <= stop_after_sec <= duration or stop_after_sec % 50):
        raise ValueError("stop_after_sec must be a committed fifty-second boundary")
    reference = np.asarray(reference, dtype=float)
    initial = np.asarray(sim.initial_state, dtype=float)
    if reference.shape != (duration + 1, 6) or not np.isfinite(reference).all():
        raise ValueError("complete finite dense NRL reference required")
    if initial.shape != (6,) or not np.array_equal(initial, reference[0]) or sim.total_seconds < duration:
        raise ValueError("DTM and NRL require the same initial state and full case epoch")
    stable_config = deepcopy(config)
    stable_config.get("native", {}).pop("verified_resource_hashes", None)
    stable_config.pop("storage",None)
    provenance = {"schema": SCHEMA, "config": stable_config, "case": case, "generation": generation,
                  "native_identity": native_identity(sim), "reference_identity": fingerprint(reference),
                  "policy_identity": policy_identity, "constant": constant, "source_sha256": sha256(__file__)}
    identity = fingerprint(provenance)
    started = time.perf_counter()
    calls_base=getattr(sim,"calls",0) or 0
    requests_base=getattr(sim,"request_seconds",0.) or 0.
    prior_performance={}
    checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
    journal=None
    if checkpoint_path is not None:
        from .checkpoints import EpisodeJournal
        from .reference_store import ReferenceStore
        from .artifacts import discover_store
        if artifact_store is None:artifact_store=discover_store(checkpoint_path,create=True)
        if reference_descriptor is None:
            reference_descriptor=ReferenceStore(artifact_store).put(case,reference,
                provenance={'native_identity':config.get('collection_resource_identity',native_identity(sim)),
                    'model':'nrlmsis2.1','duration_sec':duration,'resource_scope':'standalone explicit evaluation reference'})
        journal=EpisodeJournal(checkpoint_path.parent/'_resume'/checkpoint_path.stem,store=artifact_store,
            identity=identity,reference_descriptor=reference_descriptor)
    if journal is not None and journal.exists:
        saved=journal.resume(reference=reference)
        if saved.get("identity") != identity or saved.get("data_role") != "evaluation":
            raise ValueError("rollout checkpoint/config/case/policy/reference content differs")
        prior_performance=deepcopy(saved.get("performance",{}))
        t = len(saved["times"]) - 1
        states = [row.copy() for row in saved["states"]]
        features = [row.copy() for row in saved["features"]]
        applied = list(saved["applied_S"])
        audits = deepcopy(saved["feature_audits"])
        previous = float(applied[-1]) if applied else float(config.get("initial_scale", 1.0))
        if len(audits) != len(features) or saved.get("case") != case:
            raise ValueError("invalid rollout checkpoint feature/case provenance")
    else:
        t, previous = 0, float(config.get("initial_scale", 1.0))
        states = [initial.copy()]
        features = [observe_features(sim, initial.copy(), reference[0], previous, 0, config.get("rho_ref", 1e-12))]
        audits = [deepcopy(sim.last_feature_audit)]
        applied = []
    work_attempted = t < duration
    failure = None

    def payload():
        k = len(applied)
        return {"schema": SCHEMA, "id": case["id"], "case_id": case["id"], "split": case["split"],
                "case": deepcopy(case), "generation": generation, "data_role": "evaluation",
                "identity": identity, "native_identity": provenance["native_identity"],
                "reference_identity": provenance["reference_identity"], "provenance": provenance,
                "policy_identity": policy_identity, "collection_kind": "initial_s1" if constant == 1.0 and generation == 0 else "self_rollout",
                "duration_sec": duration, "update_interval_sec": 50, "feature_interval_sec": 50,
                "position_sample_interval_sec": 1, "history_startup": HISTORY_STARTUP,
                "times": np.arange(t + 1, dtype=np.int64), "states": np.asarray(states),
                "reference": reference[:t + 1].copy(), "feature_times": np.arange(0, t + 1, 50, dtype=np.int64),
                "features": np.asarray(features), "decision_times": np.arange(0, t, 50, dtype=np.int64),
                "applied_S": np.asarray(applied, dtype=float), "history_valid_points": np.minimum(np.arange(k + 1) + 1, 60),
                "history_padded_points": 60 - np.minimum(np.arange(k + 1) + 1, 60), "feature_audits": deepcopy(audits),
                "complete": t == duration, "status": "failed" if failure else ("complete" if t == duration else "partial"),
                "failure": failure, "failures": [] if failure is None else [failure],
                "action_semantics": "absolute signed S held for the next fifty TCG seconds",
                "reference_model": "nrlmsis2.1", "reference_kind": "NRLMSIS 2.1 simulation",
                "policy_inference": "frozen deterministic raw60x19 explicit history; no teacher",
                "performance": {"wall_seconds": (prior_performance.get("wall_seconds",0.) or 0.)+(time.perf_counter()-started if work_attempted else 0.),
                    "native_calls": (prior_performance.get("native_calls",0) or 0)+max(0,(getattr(sim,"calls",0) or 0)-calls_base),
                    "request_seconds": (prior_performance.get("request_seconds",0.) or 0.)+max(0.,(getattr(sim,"request_seconds",0.) or 0.)-requests_base),
                    "invocation_wall_seconds":time.perf_counter()-started,
                    "restored_without_propagation":not work_attempted,
                    "timing_scope":"cumulative rollout processing, including checkpoint IO; invocation restore timing separate"}}

    def commit():
        if journal is not None:journal.save_prefix(payload())

    while t < duration and (stop_after_sec is None or t < stop_after_sec):
        try:
            history = history_window(np.asarray(features), t // 50, points=60)
            scale = float(constant) if constant is not None else float(policy(history.copy()))
            if not math.isfinite(scale):
                raise ValueError("nonfinite signed absolute policy output")
            dense = np.asarray(propagate_interval(sim, t, t + 50, states[-1].copy(), scale,
                                                 sample_interval_sec=1), dtype=float)
            if dense.shape != (50, 6) or not np.isfinite(dense).all():
                raise ValueError("held control must produce fifty finite dense endpoints")
            endpoint = dense[-1].copy()
            next_feature = observe_features(sim, endpoint, reference[t + 50], scale, t + 50,
                                            config.get("rho_ref", 1e-12))
            next_audit = deepcopy(sim.last_feature_audit)
        except (ValueError, RuntimeError, OSError, TimeoutError, FloatingPointError) as exc:
            failure = {"t_TCG": t, "error": str(exc), "error_type": type(exc).__name__}
            commit()
            break
        states.extend(row.copy() for row in dense)
        applied.append(scale)
        features.append(next_feature)
        audits.append(next_audit)
        previous, t = scale, t + 50
        commit()
    if stop_after_sec is not None and t < duration and failure is None:
        commit()
    return payload()
