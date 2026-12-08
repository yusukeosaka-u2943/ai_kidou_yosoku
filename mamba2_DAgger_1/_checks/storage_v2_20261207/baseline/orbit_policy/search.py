"""Finite adaptive search of unrestricted, signed, absolute S.

Every returned optimum is only the best of the attempted finite candidates.
There is no fixed allowable interval and no clipping or positivity transform.
"""
from copy import deepcopy
import math

import numpy as np


class CandidateSearchError(RuntimeError):
    def __init__(self, records):
        super().__init__("all attempted absolute-S candidates failed")
        self.records = records


class CandidateFailure(RuntimeError):
    def __init__(self, error, diagnostics=None):
        super().__init__(str(error))
        self.diagnostics = diagnostics or {}


def _finite_diagnostics(value):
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


def scalar_search(evaluate, config, *, current_S=1.0, proposal_values=()):
    """Expand both signs geometrically, then refine a discovered local bracket.

    The finite budget includes failed evaluations. Exploration limits describe
    work performed, never admissible values of S. Flat attempted objectives do
    not identify a target, even when a numerical best candidate exists.
    """
    if "bounds" in config:
        raise ValueError("fixed allowable S bounds are forbidden")
    budget = config.get("candidate_budget", 41)
    expansions = config.get("max_expansions", 8)
    for value, name, minimum in ((budget, "candidate_budget", 5), (expansions, "max_expansions", 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    step = float(config.get("initial_step", 1.0))
    factor = float(config.get("expansion_factor", 2.0))
    tolerance = float(config.get("scale_tol", 1e-3))
    if not all(math.isfinite(x) for x in (current_S, step, factor, tolerance)) or step <= 0 or factor <= 1 or tolerance <= 0:
        raise ValueError("finite current S and positive search scales required")
    flat_rtol, flat_atol = float(config.get("flat_rtol", 1e-10)), float(config.get("flat_atol", 0.0))
    cost_rtol, cost_atol = float(config.get("cost_rtol", 1e-6)), float(config.get("cost_atol", 0.0))
    if any(not math.isfinite(x) or x < 0 for x in (flat_rtol, flat_atol, cost_rtol, cost_atol)):
        raise ValueError("search objective tolerances must be finite and nonnegative")
    min_local = config.get("min_local_evaluations", 3)
    if isinstance(min_local, bool) or not isinstance(min_local, int) or min_local < 1:
        raise ValueError("min_local_evaluations must be positive")
    cache, expansion_records = {}, []
    local_evaluations = 0

    def trial(value):
        value = float(value)
        if not math.isfinite(value):
            return False
        if value in cache:
            return True
        if len(cache) >= budget:
            return False
        try:
            score, payload, diagnostics = evaluate(value)
            score = float(score)
            if not math.isfinite(score) or score < 0:
                raise CandidateFailure("position MSE must be finite and nonnegative", diagnostics)
            cache[value] = {**_finite_diagnostics(diagnostics), "S": value, "objective": score,
                            "failed": False, "payload": payload}
        except (ValueError, RuntimeError, TimeoutError, OSError, OverflowError, FloatingPointError) as exc:
            cache[value] = {**_finite_diagnostics(deepcopy(getattr(exc, "diagnostics", {}))),
                            "S": value, "objective": None, "failed": True, "payload": None,
                            "error_type": type(exc).__name__, "error": str(exc)}
        return True

    def successful():
        return [row for row in cache.values() if not row["failed"]]

    def best():
        good = successful()
        return min(good, key=lambda row: (row["objective"], abs(row["S"] - current_S), row["S"])) if good else None

    def bracket():
        selected = best()
        if selected is None:
            return None
        xs = sorted(row["S"] for row in successful())
        index = xs.index(selected["S"])
        if 0 < index < len(xs) - 1:
            return [xs[index - 1], selected["S"], xs[index + 1]]
        return None

    # Unrestricted finite anchors include a physical baseline and both signs.
    for value in (0.0, 1.0, current_S, -step, step):
        trial(value)
    for value in proposal_values:
        trial(value)
    found = None
    stop_reason = "expansion_limit"
    radius = step
    for level in range(expansions):
        if level:
            radius *= factor
        left_ok, right_ok = trial(-radius), trial(radius)
        expansion_records.append({"level": level, "radius": radius if math.isfinite(radius) else None,
                                  "left_evaluated": left_ok, "right_evaluated": right_ok})
        found = bracket()
        # Require an entire signed radius pair, even when an anchor brackets best.
        if found is not None and left_ok and right_ok:
            stop_reason = "local_refinement"
            break
        if len(cache) >= budget:
            stop_reason = "candidate_budget"
            break
        if not math.isfinite(radius * factor):
            stop_reason = "floating_point_expansion_limit"
            break
    initial_bracket = deepcopy(found)
    converged = False
    if found is not None:
        left, _, right = found
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        x1, x2 = right - ratio * (right - left), left + ratio * (right - left)
        while len(cache) < budget:
            if local_evaluations >= min_local and right - left <= tolerance * max(1.0, abs(best()["S"])):
                converged, stop_reason = True, "scale_tolerance"
                break
            before = len(cache)
            if not trial(x1) or not trial(x2):
                stop_reason = "candidate_budget"
                break
            local_evaluations += len(cache) - before
            f1 = cache[x1]["objective"] if not cache[x1]["failed"] else math.inf
            f2 = cache[x2]["objective"] if not cache[x2]["failed"] else math.inf
            if f1 <= f2:
                right, x2 = x2, x1
                x1 = right - ratio * (right - left)
            else:
                left, x1 = x1, x2
                x2 = left + ratio * (right - left)
        if not converged and len(cache) >= budget:
            stop_reason = "candidate_budget"
        found = [left, best()["S"], right]
    good, selected = successful(), best()
    records = [{key: value for key, value in row.items() if key != "payload"} for row in cache.values()]
    extent = [min(cache), max(cache)] if cache else None
    spread = max((row["objective"] for row in good), default=0.0) - min((row["objective"] for row in good), default=0.0)
    magnitude = max((abs(row["objective"]) for row in good), default=0.0)
    identifiable = len(good) >= 3 and spread > flat_atol + flat_rtol * magnitude
    if selected is None:
        status = "failed"
    elif not identifiable:
        status = "unidentifiable"
    elif converged:
        status = "converged"
    elif stop_reason == "candidate_budget":
        status = "budget_limited"
    else:
        status = "budget_limited"
    record = {"status": status, "valid": identifiable and selected is not None,
              "identifiable": identifiable, "flat": selected is not None and not identifiable,
              "converged": converged and identifiable, "stop_reason": stop_reason,
              "selected_S": None if selected is None else selected["S"],
              "selected_objective": None if selected is None else selected["objective"],
              "selected_at_search_edge": selected is not None and selected["S"] in extent,
              "search_extent": extent, "initial_bracket": initial_bracket, "final_bracket": found,
              "expansions": expansion_records, "candidate_budget": budget, "attempts": len(cache),
              "failures": sum(row["failed"] for row in records), "candidates": records,
              "objective_spread_m2": spread, "flat_tolerance_m2": flat_atol + flat_rtol * magnitude,
              "scale_tol": tolerance, "cost_rtol": cost_rtol, "cost_atol": cost_atol,
              "cost_tolerance_role": "diagnostic; scale tolerance controls local stopping",
              "local_evaluations": local_evaluations, "min_local_evaluations": min_local,
              "optimality": "numerical best among finite attempted candidates; no global-optimum claim",
              "action": "absolute_signed_S", "admissible_domain": "all finite real signed S"}
    return (float("nan") if selected is None or not identifiable else selected["S"],
            None if selected is None else selected["payload"], record)


def teacher_step(sim, t, state, S_current, reference_at, config, *, history=None,
                 end_time=None, proposal_values=()):
    """Search a held S over exactly [t,t+50], restoring the same start each trial.

    The returned endpoint is diagnostic only. Collection must propagate its
    independent S1/policy action from the original state after this function.
    """
    from .native import propagate_interval
    from .io import fingerprint
    original = np.asarray(state, dtype=float).copy()
    if original.shape != (6,) or not np.isfinite(original).all() or not math.isfinite(S_current):
        raise ValueError("teacher needs a finite six-component state and previous S")
    if t < 0 or int(t) != t or int(t) % 50 or config.get("horizon_sec", 50) != 50:
        raise ValueError("teacher decisions require the 50-second control grid and horizon")
    maximum = sim.total_seconds if end_time is None else min(end_time, sim.total_seconds)
    if t + 50 > maximum or config.get("sample_interval_sec", 1) != 1:
        raise ValueError("teacher needs all fifty one-second endpoints")
    saved = {name: deepcopy(getattr(sim, name)) for name in ("last_audit", "last_feature_audit") if hasattr(sim, name)}
    refs = np.asarray([reference_at(t + offset) for offset in range(1, 51)], dtype=float)
    if refs.shape != (50, 6) or not np.isfinite(refs).all():
        raise ValueError("teacher reference must supply fifty finite aligned states")

    def evaluate(candidate):
        # Native requests explicitly restore supplied time/state on every branch.
        states = np.asarray(propagate_interval(sim, t, t + 50, original.copy(), candidate,
                                              sample_interval_sec=1), dtype=float)
        if states.shape != (50, 6) or not np.isfinite(states).all():
            raise ValueError("candidate must provide fifty finite dense states")
        errors = states[:, :3] - refs[:, :3]
        score = float(np.mean(np.sum(errors * errors, axis=1)))
        return score, states[-1].copy(), {"position_mse_m2": score,
                "completed_steps": 50, "terminal_state_fingerprint": fingerprint(states[-1]),
                "terminal_position_error_m": float(np.linalg.norm(errors[-1]))}
    try:
        scale, endpoint, record = scalar_search(evaluate, config, current_S=S_current,
                                                proposal_values=proposal_values)
    finally:
        for name, value in saved.items():
            setattr(sim, name, value)
    record.update(t_TCG=int(t), initial_state_si=original.tolist(), interval_TCG_sec=[int(t), int(t + 50)],
                  objective="mean squared GCRF 3D position error at all fifty 1-second endpoints [m^2]",
                  future_reference_used=True, candidate_endpoint_is_diagnostic_only=True,
                  evaluation_offsets_sec=list(range(1, 51)))
    return scale, endpoint, record


