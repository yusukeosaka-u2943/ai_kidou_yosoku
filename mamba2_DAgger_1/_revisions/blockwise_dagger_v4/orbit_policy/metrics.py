"""Dense1Hz position errors and bounded-memory sufficient-statistic pooling."""
import hashlib
import math

import numpy as np

from .features import rtn_basis
from .io import fingerprint


def trajectory_errors(predicted, reference):
    predicted, reference = np.asarray(predicted, dtype=float), np.asarray(reference, dtype=float)
    if predicted.ndim != 2 or predicted.shape[1] != 6 or predicted.shape != reference.shape:
        raise ValueError("equal [time,6] SI predicted and reference arrays required")
    if not np.isfinite(predicted).all() or not np.isfinite(reference).all():
        raise ValueError("trajectory states must be finite; retain failed prefixes explicitly")
    # Finite states can still overflow derived error statistics; fail explicitly.
    with np.errstate(over="raise",invalid="raise"):
        error = predicted - reference
    position_rtn, velocity_rtn = np.empty((len(error), 3)), np.empty((len(error), 3))
    for index, state in enumerate(reference):
        basis = rtn_basis(state)
        position_rtn[index] = basis.T @ error[index, :3]
        velocity_rtn[index] = basis.T @ error[index, 3:]
    with np.errstate(over="raise",invalid="raise"):
        distances=np.linalg.norm(error[:, :3],axis=1)
    return {"position_xyz_m": error[:, :3], "velocity_xyz_mps": error[:, 3:],
            "position_rtn_m": position_rtn, "velocity_rtn_mps": velocity_rtn,
            "position_3d_m": distances}


def _summary(errors, mask, times):
    n = int(np.count_nonzero(mask))
    xyz, rtn = errors["position_xyz_m"][mask], errors["position_rtn_m"][mask]
    with np.errstate(over="raise",invalid="raise"):
        squared_xyz,squared_rtn=(np.sum(values*values,axis=0) for values in (xyz,rtn))
        total=float(np.sum(squared_xyz))
    selected=np.asarray(times)[mask]
    out = {"n_points": n, "sum_squared_3d_m2": total,
           "sum_squared_xyz_m2": squared_xyz.tolist(), "sum_squared_rtn_m2": squared_rtn.tolist(),
           "rmse_3d_m": math.sqrt(total / n) if n else None,
           "max_3d_m": float(np.max(errors["position_3d_m"][mask])) if n else None,
           "first_evaluation_TCG_sec": int(selected[0]) if n else None,
           "last_evaluation_TCG_sec": int(selected[-1]) if n else None,
           "evaluation_times_fingerprint": fingerprint(selected), "error_sign": "prediction - NRL reference"}
    for axes, sse in (("XYZ", squared_xyz), ("RTN", squared_rtn)):
        for axis, value in zip(axes, sse):
            out[f"rmse_{axis}_m"] = math.sqrt(float(value) / n) if n else None
    out["position_rmse_3d_m"], out["position_max_3d_m"] = out["rmse_3d_m"], out["max_3d_m"]
    return out


def metric_values(predicted, reference, times=None, warmup_sec=0, history_points=60, update_interval_sec=50):
    """Score endpoints1..N; incomplete-history actions govern endpoints1..2950.

    The first complete history is at decision2950; its first scored endpoint is
    2951. The start point0 is excluded from every position metric.
    """
    if warmup_sec != 0 or history_points != 60 or update_interval_sec != 50:
        raise ValueError("metrics require no warmup and the frozen60-row fifty-second history")
    predicted = np.asarray(predicted, dtype=float)
    errors = trajectory_errors(predicted, reference)
    times = np.arange(len(predicted), dtype=np.int64) if times is None else np.asarray(times)
    if (times.shape != (len(predicted),) or not np.isfinite(times).all() or np.any(times < 0)
            or not np.array_equal(times, np.round(times)) or (len(times) > 1 and np.any(np.diff(times) != 1))):
        raise ValueError("position metrics require consecutive integer1Hz TCG endpoints")
    scored = times >= 1
    out = _summary(errors, scored, times)
    out["startup"] = _summary(errors, scored & (times <= 2950), times)
    out["full_history"] = _summary(errors, times >= 2951, times)
    out["first_full_history_decision_TCG_sec"] = 2950
    out["definition"] = "sqrt(sum squared3D position errors / dense1Hz endpoints); t=0 excluded"
    return out


def improvements(baseline, candidate):
    aligned = (baseline.get("n_points") == candidate.get("n_points")
               and baseline.get("evaluation_times_fingerprint") == candidate.get("evaluation_times_fingerprint")
               and not baseline.get("available_prefix_metric_only", False)
               and not candidate.get("available_prefix_metric_only", False))
    result = {"improvement_comparable": aligned}
    for name in ("rmse_3d_m", "max_3d_m"):
        a, b = baseline.get(name), candidate.get(name)
        result[name.replace("_m", "_improvement_percent")] = ((a - b) / a * 100
             if aligned and a is not None and b is not None and a > 0 else None)
    if not aligned:
        result["improvement_note"] = "Different case epochs/coverage; full-run improvement unavailable"
    elif baseline.get("rmse_3d_m") == 0:
        result["improvement_note"] = "Baseline error is zero; relative improvement undefined"
    return result


def _finite_sum(values):
    try:
        result=math.fsum(values)
    except (OverflowError,ValueError):
        return None
    return result if math.isfinite(result) else None


def scale_statistics(values):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1:raise ValueError("applied S must contain one coefficient per held control interval")
    n,finite=len(values),np.isfinite(values)
    numbers=[float(x) for x in values[finite]]
    sums=_finite_sum(numbers);squares=_finite_sum(x*x for x in numbers)
    out={"interval_count":n,"nonfinite_count":int(np.count_nonzero(~finite)),
         "minimum_S":min(numbers) if numbers else None,"maximum_S":max(numbers) if numbers else None,
         "sum_S":sums,"sum_squared_S":squares,
         "sum_S_overflow":sums is None,"sum_squared_S_overflow":squares is None}
    for name,mask in (("negative",values<0),("zero",values==0),("positive",values>0)):
        count=int(np.count_nonzero(finite&mask))
        out[f"{name}_count"],out[f"{name}_fraction"]=count,count/n if n else None
    return out


class MetricAccumulator:
    """One case at a time; never retain trajectory arrays or case score lists."""
    def __init__(self, partitions=True):
        self.reported = self.complete = self.n = 0
        self.sse_xyz, self.sse_rtn = np.zeros(3), np.zeros(3)
        self.maximum = None
        self.epochs = hashlib.sha256()
        self.scale = {k: 0 for k in ("interval_count", "negative_count", "zero_count", "positive_count", "nonfinite_count", "sum_S", "sum_squared_S")}
        self.minimum_S = self.maximum_S = None
        self.performance = {"native_calls": 0, "fortran_request_seconds": 0., "sum_case_wall_seconds": 0.}
        self.parts = {name: MetricAccumulator(False) for name in ("startup", "full_history")} if partitions else {}

    def update(self, row):
        if row is not None:
            with np.errstate(over="raise",invalid="raise"):
                next_xyz=self.sse_xyz+row.get("sum_squared_xyz_m2",[0.,0.,0.])
                next_rtn=self.sse_rtn+row.get("sum_squared_rtn_m2",[0.,0.,0.])
                next_total=float(next_xyz.sum())
            if not np.isfinite(next_xyz).all() or not np.isfinite(next_rtn).all() or not math.isfinite(next_total):
                raise FloatingPointError('nonfinite pooled position error statistics')
        self.reported += 1
        if row is None:
            self.epochs.update(b"missing\n")
            return
        self.complete += int(bool(row.get("complete", False)))
        self.n += int(row.get("n_points", 0))
        self.sse_xyz,self.sse_rtn=next_xyz,next_rtn
        value = row.get("max_3d_m")
        if value is not None:
            self.maximum = value if self.maximum is None else max(self.maximum, value)
        self.epochs.update(fingerprint({"case": row.get("case_id"), "epochs": row.get("evaluation_times_fingerprint")}).encode())
        scale = row.get("S", {})
        for key in self.scale:
            value=scale.get(key,0)
            if key in ('sum_S','sum_squared_S'):
                current=self.scale[key]
                self.scale[key]=None if value is None or current is None else _finite_sum([current,value])
            else:self.scale[key]+=value
        value = scale.get("minimum_S")
        if value is not None:
            self.minimum_S = value if self.minimum_S is None else min(self.minimum_S, value)
        value = scale.get("maximum_S")
        if value is not None:
            self.maximum_S = value if self.maximum_S is None else max(self.maximum_S, value)
        perf = row.get("performance", {})
        self.performance["native_calls"] += perf.get("native_calls", 0) or 0
        self.performance["fortran_request_seconds"] += perf.get("fortran_request_seconds", perf.get("request_seconds", 0)) or 0
        self.performance["sum_case_wall_seconds"] += perf.get("wall_seconds", perf.get("collection_seconds_this_invocation", 0)) or 0
        for name, accumulator in self.parts.items():
            part = row.get(name)
            accumulator.update(None if part is None else {**part, "case_id": row.get("case_id"), "complete": row.get("complete", False)})

    def result(self, expected_cases=None):
        expected = self.reported if expected_cases is None else int(expected_cases)
        if expected < self.reported:
            raise ValueError("expected_cases below supplied rows")
        total = float(self.sse_xyz.sum())
        out = {"n_points": self.n, "sum_squared_3d_m2": total,
               "sum_squared_xyz_m2": self.sse_xyz.tolist(), "sum_squared_rtn_m2": self.sse_rtn.tolist(),
               "rmse_3d_m": math.sqrt(total / self.n) if self.n else None, "max_3d_m": self.maximum,
               "expected_cases": expected, "reported_cases": self.reported, "complete_cases": self.complete,
               "failed_or_incomplete_cases": expected - self.complete,
               "completion_fraction": self.complete / expected if expected else None,
               "available_prefix_metric_only": self.complete != expected,
               "evaluation_times_fingerprint": self.epochs.hexdigest(), "performance": dict(self.performance),
               "aggregation": "sum case squared position errors, then divide by all dense endpoints"}
        out["position_rmse_3d_m"] = out["rmse_3d_m"]
        for axes, sse in (("XYZ", self.sse_xyz), ("RTN", self.sse_rtn)):
            for axis, value in zip(axes, sse):
                out[f"rmse_{axis}_m"] = math.sqrt(float(value) / self.n) if self.n else None
        out["S"] = {**self.scale, "minimum_S": self.minimum_S, "maximum_S": self.maximum_S,
                    "sum_S_overflow":self.scale["sum_S"] is None, "sum_squared_S_overflow":self.scale["sum_squared_S"] is None}
        for name in ("negative", "zero", "positive"):
            out["S"][f"{name}_fraction"] = self.scale[f"{name}_count"] / self.scale["interval_count"] if self.scale["interval_count"] else None
        for name, accumulator in self.parts.items():
            out[name] = accumulator.result(expected)
        return out


def pool_metrics(rows, expected_cases=None):
    accumulator = MetricAccumulator()
    for row in rows:
        accumulator.update(row)
    return accumulator.result(expected_cases)
