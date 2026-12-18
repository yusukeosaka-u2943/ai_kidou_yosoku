"""Search absolute signed S using one-step actions and explicit continuation.

Adapted from the unfinished s_policy search, with exact one-second application,
all-state diagnostics, first/terminal separation, finite budgets and versions.
"""
from copy import deepcopy
import math

import numpy as np


class CandidateSearchError(RuntimeError):
    def __init__(self, records):
        super().__init__("all absolute-S candidates failed")
        self.records = records


class CandidateFailure(RuntimeError):
    def __init__(self, error, diagnostics):
        super().__init__(str(error))
        self.diagnostics = diagnostics


def _finite_diagnostics(value):
    """Failure logs remain strict JSON even after numeric overflow/NaN."""
    if isinstance(value, np.ndarray):
        return _finite_diagnostics(value.tolist())
    if isinstance(value, np.generic):
        return _finite_diagnostics(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_diagnostics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_diagnostics(item) for item in value]
    return value


def continuation_identity(config):
    mode = config.get("continuation", "hold_previous")
    if mode == "hold":
        mode = "hold_candidate"  # legacy spelling remains explicit in metadata.
    if mode not in ("hold_previous", "hold_candidate", "fixed", "policy"):
        raise ValueError("unknown teacher continuation mode")
    version = str(config.get("continuation_version", "v1"))
    if not version:
        raise ValueError("continuation_version must be nonempty")
    identity = {"mode": mode, "version": version}
    if mode == "fixed":
        fixed = float(config.get("fixed_S", 1.0))
        if not math.isfinite(fixed):
            raise ValueError("fixed continuation S must be finite")
        identity["fixed_S"] = fixed
    if mode == "policy":
        policy_id = config.get("continuation_policy_id") or config.get("continuation_id")
        if not policy_id:
            raise ValueError("policy continuation requires a checkpoint/version identity")
        identity["policy_id"] = str(policy_id)
    return identity


def scalar_search(evaluate, config, *, current_S=1.0, proposal_values=()):
    """Coarse-to-fine finite search. No sign rejection, clipping or tie plateau."""
    lower, upper = map(float, config["bounds"])
    if not all(math.isfinite(v) for v in (lower, upper, current_S)) or not lower < upper:
        raise ValueError("finite increasing search bounds and finite current S required")
    count, levels, points = config.get("coarse_points", 9), config.get("refine_levels", 1), config.get("refine_points", 5)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (count, levels, points)) or count < 3 or levels < 0 or points < 3:
        raise ValueError("invalid finite-search grid")
    budget = config.get("candidate_budget", count + 3 + levels * points + len(proposal_values))
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("candidate_budget must be a positive integer")
    cache, skipped = {}, []

    def trial(value):
        value = float(value)
        if not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError("candidate proposals must be finite and inside search bounds")
        if value in cache:
            return
        if len(cache) >= budget:
            skipped.append(value)
            return
        try:
            score, payload, diagnostics = evaluate(value)
            if not math.isfinite(score) or score < 0:
                raise CandidateFailure("candidate position-MSE must be nonnegative and finite", diagnostics)
            cache[value] = {**diagnostics, "S": value, "objective": float(score), "failed": False, "payload": payload}
        except (ValueError, RuntimeError, TimeoutError, OSError, OverflowError, FloatingPointError) as exc:
            diagnostics = _finite_diagnostics(deepcopy(getattr(exc, "diagnostics", {})))
            cache[value] = {**diagnostics, "S": value, "objective": None, "failed": True,
                            "error_type": type(exc).__name__, "error": str(exc), "payload": None}

    def best():
        good = [row for row in cache.values() if not row["failed"]]
        if not good:
            raise CandidateSearchError([{k: v for k, v in row.items() if k != "payload"} for row in cache.values()])
        return min(good, key=lambda row: (row["objective"], abs(row["S"] - current_S), row["S"]))

    # Mandatory finite anchors are tried before optional proposals/refinement.
    anchors = [value for value in (lower, upper, 0.0, 1.0, float(current_S)) if lower <= value <= upper]
    mandatory = list(dict.fromkeys(anchors))
    if budget < len(mandatory):
        raise ValueError("candidate_budget cannot cover mandatory bounds/0/1/current anchors")
    for value in mandatory:
        trial(value)
    for value in proposal_values:
        trial(value)
    for value in np.linspace(lower, upper, count):
        trial(value)
    spacing = (upper - lower) / (count - 1)
    for _ in range(levels):
        center = best()["S"]
        for value in np.linspace(max(lower, center - spacing), min(upper, center + spacing), points):
            trial(value)
        spacing *= 2 / (points - 1)
    selected = best()
    records = [{k: v for k, v in row.items() if k != "payload"} for row in cache.values()]
    return selected["S"], selected["payload"], {
        "selected_S": selected["S"], "selected_objective": selected["objective"],
        "selected_at_search_edge": selected["S"] in (lower, upper), "bounds": [lower, upper],
        "nominal_final_spacing": spacing, "candidate_budget": budget, "candidates": records,
        "skipped_due_budget": skipped, "propagation_failures": sum(row["failed"] for row in cache.values()),
        "optimality": "best evaluated finite candidate; not a 100-minute/global optimum"}


def teacher_step(sim, t, state, S_current, reference_at, config, *, history=None,
                 continuation=None, end_time=None, proposal_values=()):
    """Select S for [t,t+1); continuation starts only after that one second."""
    original = np.asarray(state, dtype=float)
    if original.shape != (6,) or not np.isfinite(original).all() or not math.isfinite(S_current):
        raise ValueError("finite six-component state and finite current S required")
    original = original.copy()
    if not math.isfinite(t) or not math.isclose(t, round(t), abs_tol=1e-9):
        raise ValueError("teacher decisions occur at integer TCG seconds")
    horizon = config.get("horizon_sec", 30)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("teacher horizon must be a positive integer")
    maximum = float(sim.total_seconds if end_time is None else min(end_time, sim.total_seconds))
    effective = min(float(horizon), maximum - float(t))
    if effective < 1 or not math.isclose(effective, round(effective), abs_tol=1e-8):
        raise ValueError("teacher requires at least one full TCG second before the endpoint")
    steps = int(round(effective))
    identity = continuation_identity(config)
    mode = identity["mode"]
    propagation = config.get("propagation", "one_second")
    if propagation not in ("one_second", "dense_constant"):
        raise ValueError("unknown teacher propagation method")
    if propagation == "dense_constant" and (mode == "policy" or not getattr(sim, "supports_sampled", False)):
        raise ValueError("dense_constant requires a sampled native build and constant continuation; policy continuation stays one_second")
    if mode == "policy" and continuation is None:
        raise ValueError("policy continuation requires an explicit stateless callback")
    if config.get("change_penalty", 0.0) != 0:
        raise ValueError("initial orbit-tracking teachers do not use S-change penalties")
    if config.get("sample_interval_sec", 1) != 1:
        raise ValueError("all future one-second positions must contribute to the objective")
    initial_history = None if history is None else np.asarray(history, dtype=float).copy()
    if initial_history is not None and (initial_history.ndim != 2 or initial_history.shape[1] != 19 or not np.isfinite(initial_history).all()):
        raise ValueError("history must be a finite raw [length,19] array")
    if mode == "policy" and (initial_history is None or len(initial_history) == 0):
        raise ValueError("policy continuation requires isolated branch history")

    def evaluate(candidate):
        current, applied = original.copy(), float(candidate)
        branch_history = None if initial_history is None else initial_history.copy()
        states, references, audits, scales, times = [], [], [], [], []
        first, first_audit = None, None

        def diagnostics():
            return {"future_times_TCG_sec": times, "future_states_si": states,
                    "future_reference_states_si": references, "continuation_S": scales,
                    "first_endpoint_si": None if first is None else first.tolist(),
                    "first_audit": first_audit, "completed_steps": len(states),
                    "requested_horizon_sec": horizon, "effective_horizon_sec": steps,
                    "continuation": mode, "continuation_id": identity,
                    "propagation_method": propagation,
                    "source": "Fortran propagation" if "mock" not in sim.__class__.__name__.lower() else "test mock"}

        try:
            for step in range(steps):
                now = float(t + step)
                if step:
                    if mode == "hold_previous":
                        applied = float(S_current)
                    elif mode == "fixed":
                        applied = identity["fixed_S"]
                    elif mode == "policy":
                        applied = float(continuation(now, current.copy(), applied, branch_history.copy()))
                    if not math.isfinite(applied):
                        raise ValueError("nonfinite continuation policy S")
                if step == 1 and propagation == "dense_constant":
                    # The candidate action has already ended at t+1. Only the
                    # unchanged continuation S spans the remaining interval.
                    sampled = np.asarray(sim.propagate_sampled(now, float(t + steps), current.copy(), applied), dtype=float)
                    if sampled.shape != (steps - 1, 6) or not np.isfinite(sampled).all():
                        raise ValueError("invalid constant-S sampled trajectory")
                    for offset, endpoint in enumerate(sampled, start=2):
                        reference = np.asarray(reference_at(float(t + offset)), dtype=float)
                        if reference.shape != (6,) or not np.isfinite(reference).all():
                            raise ValueError("reference must provide a finite six-component same-time state")
                        times.append(float(t + offset))
                        states.append(endpoint.tolist())
                        references.append(reference.tolist())
                        scales.append(float(applied))
                    current = sampled[-1].copy()
                    audits.append(deepcopy(getattr(sim, "last_audit", {})))
                    break
                current = np.asarray(sim.propagate(now, now + 1, current.copy(), applied), dtype=float)
                if current.shape != (6,) or not np.isfinite(current).all():
                    raise ValueError("nonfinite candidate state")
                audit = deepcopy(getattr(sim, "last_audit", {}))
                if first is None:
                    first, first_audit = current.copy(), audit
                reference = np.asarray(reference_at(now + 1), dtype=float)
                if reference.shape != (6,) or not np.isfinite(reference).all():
                    raise ValueError("reference must provide a finite six-component same-time state")
                times.append(now + 1)
                states.append(current.tolist())
                references.append(reference.tolist())
                audits.append(audit)
                scales.append(float(applied))
                if mode == "policy" and step < steps - 1:
                    from .features import observe_features
                    raw = audit.get("raw_density")
                    if raw is None:
                        raw = sim.density(now + 1, current)
                    feature = observe_features(sim, current, reference, applied, now + 1,
                                            float(config.get("rho_ref", 1e-12)))
                    branch_history = np.concatenate((branch_history[1:], feature[None, :]))
        except (ValueError, RuntimeError, TimeoutError, OSError, OverflowError, FloatingPointError) as exc:
            raise CandidateFailure(exc, diagnostics()) from exc
        future, ref = np.asarray(states), np.asarray(references)
        position_errors, velocity_errors = future[:, :3] - ref[:, :3], future[:, 3:] - ref[:, 3:]
        position_mse = float(np.mean(np.sum(position_errors ** 2, axis=1)))
        info = diagnostics()
        info.update(position_mse_m2=position_mse, orbit_mse=position_mse, horizon_sec=steps,
                    position_errors_xyz_m=position_errors.tolist(), velocity_errors_xyz_mps=velocity_errors.tolist(),
                    position_errors_m=np.linalg.norm(position_errors, axis=1).tolist(),
                    evaluation_offsets_sec=list(range(1, steps + 1)), terminal_endpoint_si=current.tolist(),
                    fortran_audit=audits[-1], first_interval_TCG_sec=[float(t), float(t + 1)],
                    objective_definition="mean over EVERY future 1-second endpoint of squared GCRF 3D position norm",
                    applied_S=float(candidate))
        return position_mse, first, info

    selected_S, endpoint, record = scalar_search(evaluate, config, current_S=S_current, proposal_values=proposal_values)
    selected = next(row for row in record["candidates"] if row["S"] == selected_S)
    record.update(t_TCG=float(t), initial_state_si=original.tolist(), S_current=float(S_current),
                  selected_first_endpoint_si=endpoint.tolist(), selected_endpoint_si=endpoint.tolist(),
                  selected_terminal_endpoint_si=selected["terminal_endpoint_si"],
                  selected_first_audit=deepcopy(selected["first_audit"]), requested_horizon_sec=horizon,
                  effective_horizon_sec=steps, continuation=mode, continuation_id=identity,
                  propagation_method=propagation,
                  objective="mean squared 3D position error over all future one-second endpoints",
                  terminal_convention="shorten to available complete seconds; never pad or jump to lookahead terminal",
                  future_reference_used=True, action="absolute_signed_S")
    sim.last_audit = deepcopy(selected["first_audit"])
    return float(selected_S), endpoint.copy(), record
