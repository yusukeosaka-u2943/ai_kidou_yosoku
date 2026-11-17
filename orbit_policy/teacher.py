"""Causal episode collection, absolute-S labels, and resumable generation.

Teacher lookahead states never become the adopted real trajectory state. Only
the first candidate second is adopted, or the behavior policy's actual second
when collecting DAgger histories. Future reference is confined to labels.
"""
from copy import deepcopy
import math

import numpy as np

from . import SCHEMA
from .features import FEATURE_NAMES, observe_features, history_window, history_reference, HISTORY_STARTUP
from .io import fingerprint
from .search import CandidateSearchError, continuation_identity, teacher_step


class TeacherGenerationError(RuntimeError):
    def __init__(self, error, resume_state, record):
        super().__init__(str(error))
        self.resume_state, self.record = resume_state, record


def reference_function(reference, duration):
    """No interpolation: only the supplied exact one-second reference rows."""
    if callable(reference):
        return reference
    if hasattr(reference, "at"):
        return reference.at
    values = np.asarray(reference, dtype=float)
    if values.shape != (duration + 1, 6) or not np.isfinite(values).all():
        raise ValueError("reference must have finite [duration+1,6] SI states")

    def at(t):
        if not math.isfinite(t) or not math.isclose(t, round(t), abs_tol=1e-9) or not 0 <= t <= duration:
            raise ValueError("reference observation requires an exact available TCG second")
        return values[int(round(t))].copy()
    return at


def _raw_density(sim, t, state):
    audit = getattr(sim, "last_audit", {})
    raw = audit.get("raw_density")
    audit_t = audit.get("t", audit.get("t_TCG", t))
    if raw is None or not math.isclose(float(audit_t), float(t), rel_tol=0, abs_tol=1e-8):
        raw = sim.density(t, state)
    raw = float(raw)
    if not math.isfinite(raw) or raw <= 0:
        raise ValueError("raw DTM density must be positive and finite, independently of signed S")
    return raw


def generate_reference(config, case, sim, *, checkpoint=None):
    """Generate the NRLMSIS reference with unchanged initial state/physics."""
    duration = int(config["duration_sec"])
    if sim.total_seconds < duration:
        raise ValueError("reference native epoch range is shorter than configured TCG duration")
    current = np.asarray(sim.initial_state, dtype=float).copy()
    states = [current.copy()]
    for t in range(duration):
        current = np.asarray(sim.propagate(t, t + 1, current.copy(), 1.0), dtype=float)
        if current.shape != (6,) or not np.isfinite(current).all():
            raise ValueError(f"nonfinite NRL reference at t={t+1}")
        states.append(current.copy())
        if checkpoint is not None:
            checkpoint({"schema": SCHEMA, "case_id": case["id"], "t_TCG": t + 1,
                        "states": np.asarray(states), "reference_kind": "NRLMSIS 2.1 simulation"})
    return np.asarray(states)


def generate_episode(config, case, reference, sim, *, generation=0, continuation=None,
                     checkpoint=None, record_callback=None, resume=None, behavior=None,
                     collect_records=True, stop_after_sec=None):
    """Return (episode, candidate_records), optionally streaming all records.

    `checkpoint(payload)` is invoked every execution.checkpoint_every_sec seconds
    and at the endpoint. The exact payload can be passed as `resume` later.
    `behavior(raw_history[L,19])->absolute S` collects DAgger states while still
    relabelling those states with a fresh Fortran candidate search.
    """
    duration, warmup, points = (int(config[name]) for name in ("duration_sec", "warmup_sec", "history_points"))
    if duration <= warmup or warmup < 0 or points < 1:
        raise ValueError("positive duration/history and nonnegative optional warmup required")
    if generation and case["split"] != "train":
        raise ValueError("DAgger additional training histories may only come from train cases")
    if behavior is not None and case["split"] != "train":
        raise ValueError("behavior-policy data collection is restricted to train cases")
    if sim.total_seconds < duration:
        raise ValueError("native initialized epoch does not cover complete configured duration")
    reference_at = reference_function(reference, duration)
    initial = np.asarray(sim.initial_state, dtype=float)
    if initial.shape != (6,) or not np.isfinite(initial).all() or not np.array_equal(initial, reference_at(0)):
        raise ValueError("NRL reference and DTM prediction must start from the exact same state")
    search_config = {**config["search"], "rho_ref": config.get("rho_ref", 1e-12)}
    identity = continuation_identity(search_config)
    signature = fingerprint({"schema": SCHEMA, "case": case, "duration": duration, "warmup": warmup,
                             "points": points, "history_startup": HISTORY_STARTUP, "rho_ref": config.get("rho_ref", 1e-12),
                             "search": search_config, "generation": generation,
                             "behavior_id": config.get("behavior_policy_id"),
                             "initial_state": initial, "native": config.get("native"),
                             "reference_fingerprint": fingerprint(np.asarray(reference)) if not callable(reference) and not hasattr(reference, "at") else "exact-observation-provider"})
    checkpoint_every = int(config.get("execution", {}).get("checkpoint_every_sec", 60))
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every_sec must be positive")
    records = []
    records_count = 0
    if resume is None:
        t, current, previous = 0, initial.copy(), float(config.get("initial_scale", 1.0))
        features = [observe_features(sim, current, reference_at(0), previous, 0, config.get("rho_ref", 1e-12))]
        feature_audits = [deepcopy(sim.last_feature_audit)]
        states, references, applied, decisions, labels, behavior_actions = [current.copy()], [reference_at(0)], [], [], [], []
    else:
        if resume.get("schema") != SCHEMA or resume.get("teacher_signature") != signature:
            raise ValueError("teacher resume config/case/schema/continuation/reference mismatch")
        if resume.get("case_id") != case["id"] or resume.get("split") != case["split"] or resume.get("generation") != generation:
            raise ValueError("teacher resume crossed a case/split/generation boundary")
        t = int(resume["t_TCG"])
        states = [np.asarray(row, dtype=float).copy() for row in resume["states"]]
        references = [np.asarray(row, dtype=float).copy() for row in resume["reference"]]
        features = [np.asarray(row, dtype=float).copy() for row in resume["features"]]
        feature_audits = deepcopy(resume["feature_audits"])
        if len(feature_audits) != t+1:
            raise ValueError("missing per-row feature/weather audit")
        applied, decisions = list(resume["applied_S"]), list(resume["decision_times"])
        labels, behavior_actions = list(resume["actions"]), list(resume.get("behavior_actions", []))
        previous = float(resume["S_previous"])
        current = np.asarray(resume["state_si"], dtype=float).copy()
        records_count = int(resume.get("records_count", len(decisions)))
        if (not 0 <= t <= duration or len(states) != t + 1 or len(features) != t + 1 or len(references) != t + 1
                or len(applied) != t or not np.array_equal(current, states[-1])
                or len(decisions) != max(0, t - warmup) or len(labels) != len(decisions)
                or len(behavior_actions) != len(decisions)):
            raise ValueError("teacher resume prefixes/progress are inconsistent")
        if decisions != list(range(warmup, t)):
            raise ValueError("teacher resume decision timestamps are not contiguous")
        for values in (states, references, features, applied, labels, behavior_actions, [previous]):
            if not np.isfinite(np.asarray(values, dtype=float)).all():
                raise ValueError("teacher resume contains nonfinite data")
        if t and previous != applied[-1]:
            raise ValueError("teacher resume previous S differs from last applied interval")
        for index, row in enumerate(references):
            if not np.array_equal(row, reference_at(index)):
                raise ValueError("teacher resume reference prefix changed")

    def payload():
        return {"schema": SCHEMA, "teacher_signature": signature, "case_id": case["id"], "id": case["id"],
                "split": case["split"], "generation": generation, "case": deepcopy(case), "continuation_id": identity,
                "t_TCG": t, "next_decision_TCG": max(t, warmup), "state_si": current.copy(),
                "S_previous": previous, "history": history_window(features, t, points),
                "history_reference": history_reference(t, points),
                "states": np.asarray(states), "reference": np.asarray(references), "features": np.asarray(features), "feature_audits": feature_audits,
                "applied_S": np.asarray(applied), "decision_times": np.asarray(decisions, dtype=int),
                "actions": np.asarray(labels), "behavior_actions": np.asarray(behavior_actions),
                "records_count": records_count, "model_id": config.get("behavior_policy_id"),
                "random_state": {"search_rng": "none: deterministic finite grids", "case_seeds": config.get("random", {})},
                "policy_internal_state": None,
                "policy_inference": "stateless full-history windows; no shared recurrent cache"}

    while t < duration and (stop_after_sec is None or t < int(stop_after_sec)):
        decision_record = None
        if t < warmup:
            used = 1.0
            endpoint = np.asarray(sim.propagate(t, t + 1, current.copy(), used), dtype=float)
        else:
            raw_history = history_window(features, t, points)
            if raw_history.shape != (points, len(FEATURE_NAMES)):
                raise ValueError("history is incomplete or crossed an episode boundary")
            try:
                label, teacher_endpoint, decision_record = teacher_step(
                    sim, t, current.copy(), previous, reference_at, search_config,
                    history=raw_history.copy(), continuation=continuation, end_time=duration)
            except CandidateSearchError as exc:
                failed_record = {"schema": SCHEMA, "case_id": case["id"], "split": case["split"],
                                 "generation": generation, "t_TCG": t, "intindex": t,
                                 "continuation_id": identity, "failed": True, "candidates": exc.records,
                                 "error": str(exc), "initial_state_si": current.tolist(),
                                 "search_settings": deepcopy(search_config),
                                 "history_reference": {"case_id": case["id"], "generation": generation,
                                                       **history_reference(t, points),
                                                       "fingerprint": fingerprint(raw_history)}}
                if record_callback is not None:
                    record_callback(failed_record)
                raise TeacherGenerationError(exc, payload(), failed_record) from exc
            used = float(label if behavior is None else behavior(raw_history.copy()))
            if not math.isfinite(used):
                raise ValueError("nonfinite behavior-policy absolute S")
            endpoint = teacher_endpoint if used == label else np.asarray(sim.propagate(t, t+1, current.copy(), used), dtype=float)
            decisions.append(t)
            labels.append(label)
            behavior_actions.append(used)
            decision_record.update(schema=SCHEMA, case_id=case["id"], split=case["split"], generation=generation,
                                   intindex=t, label_S=label, behavior_S=used, behavior_policy_id=config.get("behavior_policy_id"),
                                   adopted_one_second_state_si=np.asarray(endpoint).tolist(),
                                   history_reference={"case_id": case["id"], "generation": generation,
                                                      **history_reference(t, points),
                                                      "fingerprint": fingerprint(raw_history)},
                                   tracking_condition="NRL reference state observed every second")
            if collect_records:
                records.append(decision_record)
            if record_callback is not None:
                record_callback(decision_record)
            records_count += 1
        if endpoint.shape != (6,) or not np.isfinite(endpoint).all():
            raise ValueError("adopted one-second state must be finite")
        current = endpoint.copy()
        applied.append(float(used))
        previous = float(used)
        t += 1
        ref_current = np.asarray(reference_at(t), dtype=float)
        states.append(current.copy())
        references.append(ref_current.copy())
        features.append(observe_features(sim, current, ref_current, previous, t, config.get("rho_ref", 1e-12)))
        feature_audits.append(deepcopy(sim.last_feature_audit))
        if checkpoint is not None and (t % checkpoint_every == 0 or t == duration):
            checkpoint(payload())
    episode = {"schema": SCHEMA, "id": case["id"], "case_id": case["id"], "split": case["split"],
               "generation": generation, "case": deepcopy(case), "continuation_id": identity, "teacher_signature": signature, "feature_audits": feature_audits,
               "times": np.arange(t + 1, dtype=int), "features": np.asarray(features),
               "states": np.asarray(states), "reference": np.asarray(references), "applied_S": np.asarray(applied),
               "decision_times": np.asarray(decisions, dtype=int), "actions": np.asarray(labels),
               "behavior_actions": np.asarray(behavior_actions), "complete": t == duration,
               "records_count": records_count, "resume_state": payload(),
               "reference_kind": "NRLMSIS 2.1 simulation", "action_semantics": "direct absolute signed S for next one second",
               "tracking_condition": "NRL reference state observed every second",
               "history_startup": HISTORY_STARTUP,
               "native_manifests": deepcopy(getattr(sim, "manifests", [])),
               "native_calls": getattr(sim, "calls", None), "request_seconds": getattr(sim, "request_seconds", None)}
    return episode, records
