"""Finite signed bracket expansion followed by safeguarded Brent minimization.

The bracket limits numerical work, never the policy's admissible S. Every result
is only the best finite candidate attempted; no global optimality is claimed.
"""
from copy import deepcopy
import math
import numpy as np

ALGORITHM = "brent_unbounded_v1"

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
    """Signed geometric bracketing + bounded-work Brent, with cached trials.

    Failed trials consume the same finite budget as successful ones. Brent uses
    inverse-parabolic steps only when safeguarded by its currently observed
    bracket; otherwise it takes a golden-section step. No fixed S bounds exist.
    """
    if "bounds" in config:
        raise ValueError("fixed allowable S bounds are forbidden")
    if config.get("algorithm", ALGORITHM) != ALGORITHM:
        raise ValueError("v3 requires brent_unbounded_v1; no silent old optimizer")
    budget, expansions = config.get("candidate_budget", 41), config.get("max_expansions", 8)
    for value, name, minimum in ((budget, "candidate_budget", 5), (expansions, "max_expansions", 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    step = float(config.get("initial_step", 1.0))
    factor = float(config.get("expansion_factor", 2.0))
    tolerance = float(config.get("scale_tol", 1e-3))
    if not all(math.isfinite(x) for x in (current_S, step, factor, tolerance)) or step <= 0 or factor <= 1 or tolerance <= 0:
        raise ValueError("finite current S and positive search scales required")
    flat_rtol, flat_atol = float(config.get("flat_rtol", 1e-10)), float(config.get("flat_atol", 0.))
    cost_rtol, cost_atol = float(config.get("cost_rtol", 1e-6)), float(config.get("cost_atol", 0.))
    if any(not math.isfinite(x) or x < 0 for x in (flat_rtol, flat_atol, cost_rtol, cost_atol)):
        raise ValueError("search objective tolerances must be finite and nonnegative")
    min_local = config.get("min_local_evaluations", 3)
    if isinstance(min_local, bool) or not isinstance(min_local, int) or min_local < 1:
        raise ValueError("min_local_evaluations must be positive")
    proposals = tuple(float(value) for value in proposal_values)
    if not all(math.isfinite(value) for value in proposals):
        raise ValueError("nonfinite teacher proposal; refusing substitution")
    cache, expansion_records, brent_steps = {}, [], []
    local_evaluations = 0

    def trial(value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("nonfinite teacher candidate; refusing propagation")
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
        return min(good, key=lambda row: (row["objective"], abs(row["S"]-current_S), row["S"])) if good else None

    def bracket():
        selected = best()
        if selected is None:
            return None
        xs = sorted(row["S"] for row in successful())
        index = xs.index(selected["S"])
        if 0 < index < len(xs)-1:
            return [xs[index-1], selected["S"], xs[index+1]]
        return None

    # Signed probes are not hard limits: later radii may expand beyond them.
    for value in (0., 1., current_S, -step, step, *proposals):
        trial(value)
    found, stop_reason, radius = None, "expansion_limit", step
    for level in range(expansions):
        if level:
            if not math.isfinite(radius*factor):
                stop_reason = "floating_point_expansion_limit"
                break
            radius *= factor
        left_ok, right_ok = trial(-radius), trial(radius)
        expansion_records.append({"level": level, "radius": radius,
                                  "left_evaluated": left_ok, "right_evaluated": right_ok})
        found = bracket()
        if found is not None and left_ok and right_ok:
            stop_reason = "brent_refinement"
            break
        if len(cache) >= budget:
            stop_reason = "candidate_budget"
            break
    initial_bracket, converged = deepcopy(found), False
    if found is not None:
        a, x, b = found
        w = v = x
        fx = fw = fv = cache[x]["objective"]
        d = e = 0.
        golden = (3.-math.sqrt(5.))/2.
        iterations = 0
        while len(cache) < budget:
            iterations += 1
            if iterations > 4*budget:
                stop_reason = "brent_stagnation"
                break
            midpoint = a + .5*(b-a)
            tol1 = max(tolerance*max(1., abs(x)), 4.*math.ulp(x))
            tol2 = 2.*tol1
            if local_evaluations >= min_local and abs(x-midpoint) <= tol2-.5*(b-a):
                converged, stop_reason = True, "scale_tolerance"
                break
            kind = "golden"
            old_e = e
            if abs(e) > tol1 and len({x, w, v}) == 3:
                r = (x-w)*(fx-fv)
                q = (x-v)*(fx-fw)
                parabolic = (x-v)*q-(x-w)*r
                divisor = 2.*(q-r)
                if divisor > 0.:
                    parabolic = -parabolic
                divisor = abs(divisor)
                e = d
                if (math.isfinite(parabolic) and math.isfinite(divisor) and divisor > 0.
                    and abs(parabolic) < abs(.5*divisor*old_e)
                    and divisor*(a-x) < parabolic < divisor*(b-x)):
                    d = parabolic/divisor
                    u = x+d
                    if u-a < tol2 or b-u < tol2:
                        d = math.copysign(tol1, midpoint-x)
                    kind = "parabolic"
                else:
                    e = (a-x) if x >= midpoint else (b-x)
                    d = golden*e
            else:
                e = (a-x) if x >= midpoint else (b-x)
                d = golden*e
            u = x+d if abs(d) >= tol1 else x+math.copysign(tol1, d or midpoint-x or 1.)
            if not a < u < b:
                u = math.nextafter(x, midpoint if midpoint != x else b)
            if not a < u < b or u == x or not math.isfinite(u):
                stop_reason = "brent_precision_limit"
                break
            # A cached value does not consume budget twice. Do not spin on it.
            if u in cache:
                u = math.nextafter(u, b if u >= x else a)
                if not a < u < b or u in cache:
                    stop_reason = "brent_stagnation"
                    break
            if not trial(u):
                stop_reason = "candidate_budget"
                break
            local_evaluations += 1
            brent_steps.append({"kind": kind, "S": u, "bracket": [a, b],
                                "failed": cache[u]["failed"]})
            if cache[u]["failed"]:
                # Failure is not a normal objective/gradient. Retain best observed
                # success, stop refinement explicitly, never claim convergence.
                stop_reason = "brent_candidate_failure"
                break
            fu = cache[u]["objective"]
            if fu <= fx:
                if u >= x:
                    a = x
                else:
                    b = x
                v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
            else:
                if u < x:
                    a = u
                else:
                    b = u
                if fu <= fw or w == x:
                    v, fv, w, fw = w, fw, u, fu
                elif fu <= fv or v == x or v == w:
                    v, fv = u, fu
        if not converged and len(cache) >= budget:
            stop_reason = "candidate_budget"
        found = [a, x, b]
    good, selected = successful(), best()
    records = [{key: value for key, value in row.items() if key != "payload"} for row in cache.values()]
    extent = [min(cache), max(cache)] if cache else None
    spread = max((row["objective"] for row in good), default=0.)-min((row["objective"] for row in good), default=0.)
    magnitude = max((abs(row["objective"]) for row in good), default=0.)
    identifiable = len(good) >= 3 and spread > flat_atol+flat_rtol*magnitude
    status = "failed" if selected is None else "unidentifiable" if not identifiable else "converged" if converged else "budget_limited"
    record = {"algorithm": ALGORITHM, "status": status, "valid": identifiable and selected is not None,
              "identifiable": identifiable, "flat": selected is not None and not identifiable,
              "converged": converged and identifiable, "stop_reason": stop_reason,
              "selected_S": None if selected is None else selected["S"],
              "selected_objective": None if selected is None else selected["objective"],
              "selected_at_search_edge": selected is not None and selected["S"] in extent,
              "search_extent": extent, "initial_bracket": initial_bracket, "final_bracket": found,
              "expansions": expansion_records, "candidate_budget": budget, "attempts": len(cache),
              "failures": sum(row["failed"] for row in records), "candidates": records,
              "brent_steps": brent_steps, "brent_iterations": len(brent_steps),
              "objective_spread_m2": spread, "flat_tolerance_m2": flat_atol+flat_rtol*magnitude,
              "scale_tol": tolerance, "cost_rtol": cost_rtol, "cost_atol": cost_atol,
              "cost_tolerance_role": "diagnostic; scale tolerance controls local Brent stopping",
              "local_evaluations": local_evaluations, "min_local_evaluations": min_local,
              "optimality": "numerical best among finite attempted candidates; no global-optimum claim",
              "action": "absolute_signed_S", "admissible_domain": "all finite real signed S"}
    return (float("nan") if selected is None or not identifiable else selected["S"],
            None if selected is None else selected["payload"], record)

def teacher_step(sim, t, state, S_current, reference_at, config, *, history=None,
                 end_time=None, proposal_values=()):
    """Same-state fifty-second candidates. Selected endpoint is diagnostic only."""
    from .native import propagate_interval
    from .io import fingerprint
    original = np.asarray(state, dtype=float).copy()
    if original.shape != (6,) or not np.isfinite(original).all() or not math.isfinite(S_current):
        raise ValueError("teacher needs a finite six-component state and previous S")
    if t < 0 or int(t) != t or int(t) % 50 or config.get("horizon_sec", 50) != 50:
        raise ValueError("teacher decisions require the 50-second control grid and horizon")
    maximum = sim.total_seconds if end_time is None else min(end_time, sim.total_seconds)
    if t+50 > maximum or config.get("sample_interval_sec", 1) != 1:
        raise ValueError("teacher needs all fifty one-second endpoints")
    if not getattr(sim, "supports_sampled", False):
        raise ValueError("Brent teacher requires verified BLOCK protocol; no per-second IPC fallback")
    saved = {name: deepcopy(getattr(sim, name)) for name in ("last_audit", "last_feature_audit") if hasattr(sim, name)}
    refs = np.asarray([reference_at(t+offset) for offset in range(1, 51)], dtype=float)
    if refs.shape != (50, 6) or not np.isfinite(refs).all():
        raise ValueError("teacher reference must supply fifty finite aligned states")
    def evaluate(candidate):
        states = np.asarray(propagate_interval(sim, t, t+50, original.copy(), candidate,
                                              sample_interval_sec=1), dtype=float)
        if states.shape != (50, 6) or not np.isfinite(states).all():
            raise ValueError("candidate must provide fifty finite dense states")
        errors = states[:, :3]-refs[:, :3]
        score = float(np.mean(np.sum(errors*errors, axis=1)))
        return score, states[-1].copy(), {"position_mse_m2": score, "completed_steps": 50,
                "terminal_state_fingerprint": fingerprint(states[-1]),
                "terminal_position_error_m": float(np.linalg.norm(errors[-1])),
                "propagation_protocol": "constant-S-sampled-reset-v2"}
    try:
        scale, endpoint, record = scalar_search(evaluate, config, current_S=S_current, proposal_values=proposal_values)
    finally:
        for name, value in saved.items():
            setattr(sim, name, value)
    record.update(t_TCG=int(t), initial_state_si=original.tolist(), interval_TCG_sec=[int(t), int(t+50)],
                  objective="mean squared GCRF 3D position error at all fifty 1-second endpoints [m^2]",
                  future_reference_used=True, candidate_endpoint_is_diagnostic_only=True,
                  propagation_protocol="constant-S-sampled-reset-v2", evaluation_offsets_sec=list(range(1, 51)))
    return scale, endpoint, record
