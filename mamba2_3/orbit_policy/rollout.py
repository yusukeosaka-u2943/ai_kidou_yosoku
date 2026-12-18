"""Closed-loop absolute-S inference with complete simulation restart state."""
from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from . import SCHEMA
from .features import observe_features, history_window, history_reference, HISTORY_STARTUP
from .contracts import ensure_output_path, native_identity
from .io import capture_rng, fingerprint, read_json, restore_rng, write_json, sha256


def _raw(sim, t, state):
    audit = getattr(sim, "last_audit", {})
    value = audit.get("raw_density")
    audit_t = audit.get("t", audit.get("t_TCG", -1))
    if value is None or not np.isclose(audit_t, t, rtol=0, atol=1e-8):
        value = sim.density(t, state)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("raw DTM density must be finite and positive")
    return float(value)


def policy_rollout(config, case, reference, sim, *, policy=None, constant=None,
                   model_identity=None, checkpoint_path=None, stop_after_sec=None, generation=0):
    """Use only reference[t] while deciding S on [t,t+1).

    Constant-S baselines apply their one coefficient over the full period;
    policies decide from t=0 by default, encoding missing history causally.
    Every call supplies a complete explicit history; recurrent mixer state is
    reset for each window; this function never performs an S search.
    """
    duration, warmup, points = (int(config[k]) for k in ("duration_sec", "warmup_sec", "history_points"))
    if warmup!=0:raise ValueError("no warm-up may be added")
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (duration + 1, 6) or not np.isfinite(reference).all():
        raise ValueError("complete finite NRL reference required")
    if not np.array_equal(sim.initial_state, reference[0]):
        raise ValueError("initial states differ")
    if (policy is None)==(constant is None):
        raise ValueError("exactly one policy or constant S is required")
    if constant is not None and not np.isfinite(constant):
        raise ValueError("constant S must be finite")
    manifests = getattr(sim, "manifests", [])
    native = manifests[-1] if manifests else {}
    native_signature = {key: native.get(key) for key in (
        "exe_sha256", "input_sha256", "resources", "transport_provenance", "initial_state_si", "epoch_utc")}
    stable=deepcopy(config)
    stable.get("native",{}).pop("verified_resource_hashes",None)
    identity = fingerprint({"schema": SCHEMA, "config": stable, "case": case, "native": native_signature,
                            "rollout_source_sha256": sha256(__file__),
                            "reference": fingerprint(reference), "model_identity": model_identity,
                            "constant": constant})
    checkpoint_path = None if checkpoint_path is None else ensure_output_path(checkpoint_path)
    started = time.perf_counter()
    if checkpoint_path is not None and checkpoint_path.exists():
        saved = read_json(checkpoint_path)
        if saved.get("schema") != SCHEMA or saved.get("identity") != identity:
            raise ValueError("rollout checkpoint/model/scaler/reference mismatch")
        if saved.get("checksum") != fingerprint({key: value for key, value in saved.items() if key != "checksum"}):
            raise ValueError("rollout checkpoint content checksum mismatch")
        t = int(saved["t_TCG"])
        states = [np.asarray(v, dtype=float) for v in saved["states"]]
        features = [np.asarray(v, dtype=float) for v in saved["features"]]
        applied = list(saved["applied_S"])
        previous = float(saved["S_previous"])
        intervention = list(saved.get("interventions", []))
        if len(states) != t + 1 or len(features) != t + 1 or len(applied) != t or (t and previous != applied[-1]):
            raise ValueError("inconsistent rollout restart prefix")
        if t > duration or not all(np.isfinite(np.asarray(x)).all() for x in (states, features, applied)):
            raise ValueError("invalid rollout restart data")
        restore_rng(saved["rng_state"])
    else:
        t = 0
        states = [sim.initial_state.copy()]
        previous = float(config["initial_scale"])
        features = [observe_features(sim, states[0], reference[0], previous, 0, config["rho_ref"])]
        applied, intervention = [], []
    state = states[-1].copy()

    def save_checkpoint(status):
        if checkpoint_path is not None:
            saved = dict(schema=SCHEMA, identity=identity, t_TCG=t,
                state_si=state, S_previous=previous, history=history_window(features, t, points),
                history_reference=history_reference(t, points),
                states=states, features=features, applied_S=applied,
                case_id=case["id"], split=case["split"], model_identity=model_identity,
                rng_state=capture_rng(), policy_internal_state=None,
                policy_inference="stateless explicit full-history window", progress_status=status,
                interventions=intervention)
            saved["checksum"] = fingerprint(saved)
            write_json(checkpoint_path, saved)

    failure = None
    try:
        while t < duration and (stop_after_sec is None or t < int(stop_after_sec)):
            if constant is not None:
                scale = float(constant)
            elif t < warmup:
                scale = 1.0
            else:
                history = history_window(features, t, points)
                if history.shape != (points, 19):
                    raise ValueError("policy history must use the configured causal startup encoding")
                scale = float(policy(history.copy()))
            if not np.isfinite(scale):
                raise ValueError("nonfinite absolute policy output")
            bound = config["execution"].get("max_abs_scale")
            if bound is not None and abs(scale) > bound:
                intervention.append(dict(t_TCG=t, requested_S=scale, reason="configured finite safety stop", applied=False))
                raise RuntimeError("policy S exceeds the configured absolute safety stop; no clipping performed")
            next_state = np.asarray(sim.propagate(t, t + 1, state.copy(), scale), dtype=float)
            if next_state.shape != (6,) or not np.isfinite(next_state).all():
                raise ValueError("nonfinite propagated state")
            next_feature = observe_features(sim, next_state, reference[t+1], scale, t+1, config["rho_ref"])
            state = next_state
            applied.append(scale)
            previous = scale
            t += 1
            states.append(state.copy())
            features.append(next_feature)
            if t % config["execution"]["checkpoint_every_sec"] == 0 or t == duration:
                save_checkpoint("complete" if t == duration else "running")
    except (ValueError, RuntimeError, OSError, TimeoutError, FloatingPointError) as exc:
        failure = dict(t_TCG=t, error=str(exc), error_type=type(exc).__name__)
        save_checkpoint("failed")
    if stop_after_sec is not None and t < duration and failure is None:
        save_checkpoint("paused_for_test")
    return dict(schema=SCHEMA, id=case["id"], case_id=case["id"], split=case["split"],
                case=deepcopy(case),generation=generation,duration_sec=duration,
                collection_kind="self_rollout",history_startup=HISTORY_STARTUP,native_identity=native_identity(sim),
                times=np.arange(len(states),dtype=np.int64),decision_times=np.arange(len(applied),dtype=np.int64),
                reference_times=np.arange(len(states),dtype=np.int64),
                states=np.asarray(states), reference=reference[:len(states)],
                features=np.asarray(features), applied_S=np.asarray(applied), complete=t == duration,
                status="failed" if failure else ("complete" if t == duration else "partial"),
                failures=[] if failure is None else [failure], interventions=intervention,
                performance=dict(wall_seconds=time.perf_counter()-started,
                                 native_calls=getattr(sim, "calls", 0),
                                 request_seconds=getattr(sim, "request_seconds", 0)),
                native_manifests=deepcopy(getattr(sim, "manifests", [])), model_identity=model_identity)
