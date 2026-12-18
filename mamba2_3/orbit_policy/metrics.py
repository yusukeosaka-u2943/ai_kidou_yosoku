"""Position tracking metrics; aggregate squared errors, never case RMSE means.

Errors are prediction minus NRL reference in SI GCRF.  The reference's own
instantaneous position and angular momentum define one orthonormal RTN basis
for both states.  Projected velocity is not a rotating-frame derivative.
"""
from __future__ import annotations

import math

import numpy as np

from .features import rtn_basis
from .io import fingerprint


def trajectory_errors(predicted, reference):
    predicted, reference = np.asarray(predicted, dtype=float), np.asarray(reference, dtype=float)
    if predicted.ndim != 2 or predicted.shape[1] != 6 or predicted.shape != reference.shape:
        raise ValueError("equal [time,6] SI predicted and reference states are required")
    if not np.isfinite(predicted).all() or not np.isfinite(reference).all():
        raise ValueError("trajectory states must be finite; preserve failed prefixes separately")
    error = predicted - reference
    position_rtn = np.empty((len(error), 3), dtype=float)
    velocity_rtn = np.empty_like(position_rtn)
    for index, state in enumerate(reference):
        basis = rtn_basis(state)
        position_rtn[index] = basis.T @ error[index, :3]
        velocity_rtn[index] = basis.T @ error[index, 3:]
    return {"position_xyz_m": error[:, :3], "velocity_xyz_mps": error[:, 3:],
            "position_rtn_m": position_rtn, "velocity_rtn_mps": velocity_rtn,
            "position_3d_m": np.linalg.norm(error[:, :3], axis=1)}


def _summary(errors, mask, times):
    n = int(np.count_nonzero(mask))
    xyz, rtn = errors["position_xyz_m"][mask], errors["position_rtn_m"][mask]
    squared_xyz = np.sum(xyz * xyz, axis=0)
    squared_rtn = np.sum(rtn * rtn, axis=0)
    total = float(np.sum(squared_xyz))
    selected_times = np.asarray(times)[mask]
    out = {"n_points": n, "sum_squared_3d_m2": total,
           "sum_squared_xyz_m2": squared_xyz.tolist(), "sum_squared_rtn_m2": squared_rtn.tolist(),
           "rmse_3d_m": math.sqrt(total / n) if n else None,
           "max_3d_m": float(np.max(errors["position_3d_m"][mask])) if n else None,
           "first_evaluation_TCG_sec": float(selected_times[0]) if n else None,
           "last_evaluation_TCG_sec": float(selected_times[-1]) if n else None,
           "evaluation_times_fingerprint": fingerprint(selected_times),
           "error_sign": "prediction - NRL reference", "reference_kind": "NRLMSIS 2.1 simulated reference"}
    for axis, value in zip("XYZ", squared_xyz):
        out[f"rmse_{axis}_m"] = math.sqrt(float(value) / n) if n else None
    for axis, value in zip("RTN", squared_rtn):
        out[f"rmse_{axis}_m"] = math.sqrt(float(value) / n) if n else None
    # Explicit aliases let scientific readers discover conventional names.
    out["position_rmse_3d_m"], out["position_max_3d_m"] = out["rmse_3d_m"], out["max_3d_m"]
    return out


def metric_values(predicted, reference, times=None, warmup_sec=0):
    """Report t>=1 and separately t>warmup; a t=0 sample is never scored.

    A finite prefix is accepted for reporting an interrupted/failed run. The
    caller must retain its planned length and status, so failure is not hidden.
    """
    predicted = np.asarray(predicted, dtype=float)
    errors = trajectory_errors(predicted, reference)
    times = np.arange(len(predicted), dtype=float) if times is None else np.asarray(times, dtype=float)
    if times.shape != (len(predicted),) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("evaluation times must be finite and strictly increasing")
    if np.any(times < 0) or not np.allclose(times, np.round(times), rtol=0, atol=1e-9):
        raise ValueError("tracking metrics require nonnegative integer TCG seconds")
    if not math.isfinite(warmup_sec) or warmup_sec < 0:
        raise ValueError("warmup_sec must be finite and nonnegative")
    out = _summary(errors, times >= 1, times)
    out["post_warmup"] = _summary(errors, times > warmup_sec, times)
    out["warmup_sec"] = warmup_sec
    out["definition"] = "sqrt(sum of squared 3D position norms / number of one-second endpoints); t=0 excluded"
    return out


def improvements(baseline, candidate):
    """Use matching kinds of error at exactly the same evaluation times."""
    aligned = (baseline["n_points"] == candidate["n_points"] and
               baseline.get("evaluation_times_fingerprint") == candidate.get("evaluation_times_fingerprint") and
               not baseline.get("available_prefix_metric_only", False) and
               not candidate.get("available_prefix_metric_only", False))
    result = {"improvement_comparable": aligned}
    for name in ("rmse_3d_m", "max_3d_m"):
        a, b = baseline.get(name), candidate.get(name)
        key = name.replace("_m", "_improvement_percent")
        result[key] = (a - b) / a * 100 if aligned and a is not None and b is not None and a > 0 else None
    if not aligned:
        result["improvement_note"] = "Different evaluation epochs/coverage; no full-run improvement claimed"
    elif baseline.get("rmse_3d_m") == 0:
        result["improvement_note"] = "Baseline error is zero; relative improvement is undefined"
    return result


def scale_statistics(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("applied S must be a vector of interval coefficients")
    n, finite = len(values), np.isfinite(values)
    negative, zero, positive = [int(np.count_nonzero(finite & predicate)) for predicate in (values < 0, values == 0, values > 0)]
    return {"interval_count": n, "negative_count": negative, "zero_count": zero,
            "positive_count": positive, "nonfinite_count": int(np.count_nonzero(~finite)),
            "negative_fraction": negative / n if n else None, "zero_fraction": zero / n if n else None,
            "positive_fraction": positive / n if n else None,
            "minimum_S": float(np.min(values[finite])) if finite.any() else None,
            "maximum_S": float(np.max(values[finite])) if finite.any() else None}


class StreamingMetrics:
    """Constant-memory sufficient statistics, with explicit missing-case counts."""
    def __init__(self):
        self.reported=0;self.complete=0;self.n=0;self.total=0.
        self.xyz=np.zeros(3);self.rtn=np.zeros(3);self.maximum=None
        self.time_hash_sum=0
        self.scale_counts={k:0 for k in ("interval_count","negative_count","zero_count","positive_count","nonfinite_count")}
        self.scale_min=None;self.scale_max=None
        self.performance={"native_calls":0,"fortran_request_seconds":0.,"sum_case_wall_seconds":0.}

    def add(self,row,case_id=""):
        self.reported+=1
        if row is None:
            self.time_hash_sum=(self.time_hash_sum+int(fingerprint([case_id,None]),16))%(1<<256);return
        self.time_hash_sum=(self.time_hash_sum+int(fingerprint([case_id,row.get("evaluation_times_fingerprint")]),16))%(1<<256)
        self.complete+=bool(row.get("complete",row.get("status","complete") in ("complete","completed")))
        self.n+=int(row.get("n_points",0));self.total+=float(row.get("sum_squared_3d_m2",0.))
        self.xyz+=np.asarray(row.get("sum_squared_xyz_m2",[0.,0.,0.]),dtype=float)
        self.rtn+=np.asarray(row.get("sum_squared_rtn_m2",[0.,0.,0.]),dtype=float)
        maximum=row.get("max_3d_m")
        if maximum is not None:self.maximum=maximum if self.maximum is None else max(self.maximum,maximum)
        scale=row.get("S",{})
        for key in self.scale_counts:self.scale_counts[key]+=int(scale.get(key,0))
        value=scale.get("minimum_S")
        if value is not None:self.scale_min=value if self.scale_min is None else min(self.scale_min,value)
        value=scale.get("maximum_S")
        if value is not None:self.scale_max=value if self.scale_max is None else max(self.scale_max,value)
        perf=row.get("performance",{})
        self.performance["native_calls"]+=perf.get("native_calls",0) or 0
        self.performance["fortran_request_seconds"]+=perf.get("fortran_request_seconds",perf.get("request_seconds",0)) or 0
        self.performance["sum_case_wall_seconds"]+=perf.get("wall_seconds",0) or 0

    def finish(self,expected_cases=None):
        expected=self.reported if expected_cases is None else int(expected_cases)
        if expected<self.reported:raise ValueError("expected case count cannot be below supplied rows")
        scales=dict(self.scale_counts,minimum_S=self.scale_min,maximum_S=self.scale_max)
        for name in ("negative","zero","positive"):
            scales[name+"_fraction"]=scales[name+"_count"]/scales["interval_count"] if scales["interval_count"] else None
        result=dict(n_points=self.n,sum_squared_3d_m2=self.total,
            sum_squared_xyz_m2=self.xyz.tolist(),sum_squared_rtn_m2=self.rtn.tolist(),
            rmse_3d_m=math.sqrt(self.total/self.n) if self.n else None,max_3d_m=self.maximum,
            expected_cases=expected,reported_cases=self.reported,complete_cases=self.complete,
            failed_or_incomplete_cases=expected-self.complete,
            failure_rate=(expected-self.complete)/expected if expected else None,
            failed_or_incomplete_case_fraction=(expected-self.complete)/expected if expected else None,
            completion_fraction=self.complete/expected if expected else None,
            available_prefix_metric_only=self.complete!=expected,
            evaluation_times_fingerprint=fingerprint(dict(case_epoch_digest_sum=f"{self.time_hash_sum:064x}",reported=self.reported)),S=scales,
            performance=dict(self.performance,wall_time_note="sum of case times, not parallel stage elapsed time"),
            aggregation="streamed squared-error sums divided by total endpoints; t=0 excluded")
        for axes,values in (("XYZ",self.xyz),("RTN",self.rtn)):
            for axis,value in zip(axes,values):result["rmse_"+axis+"_m"]=math.sqrt(float(value)/self.n) if self.n else None
        return result


def pool_metrics(rows,expected_cases=None):
    accumulator=StreamingMetrics()
    for row in rows:accumulator.add(row)
    return accumulator.finish(expected_cases)
