"""Causal 50-second histories; original RTN and atmosphere feature equations."""
from collections import deque
import math

import numpy as np

from . import SCHEMA
from .io import fingerprint

FEATURE_NAMES = ([f"r_pred_{axis}" for axis in "RTN"] +
                 [f"v_pred_{axis}" for axis in "RTN"] +
                 [f"dr_{axis}" for axis in "RTN"] +
                 [f"dv_{axis}" for axis in "RTN"] +
                 ["log10_raw_density_ratio", "S_previous", "lmst_sin", "lmst_cos", "F107", "ap", "Ap"])
FEATURE_UNITS = ["m"] * 3 + ["m/s"] * 3 + ["m"] * 3 + ["m/s"] * 3 + ["dimensionless"] * 4 + ["sfu", "ap index", "Ap index"]
HISTORY_STARTUP = "repeat_initial_v1"
FEATURE_INTERVAL_SEC = 50


def _index(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def history_window(features, row_index, points=60):
    """Use row indices, never TCG seconds; pad with the actual first row."""
    row_index, points = _index(row_index, "row_index"), _index(points, "points", 1)
    values = np.asarray(features)
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES) or row_index >= len(values):
        raise ValueError("history requires an available [rows,19] feature index")
    rows = finite(values[max(0, row_index-points+1):row_index+1], "causal history")
    missing = points-len(rows)
    return (np.concatenate((np.repeat(rows[:1], missing, axis=0), rows), axis=0)
            if missing else rows.copy())


def history_reference(row_index, points=60):
    row_index, points = _index(row_index, "row_index"), _index(points, "points", 1)
    valid = min(points, row_index+1)
    return dict(first_TCG=max(0, row_index-points+1)*FEATURE_INTERVAL_SEC,
                last_TCG=row_index*FEATURE_INTERVAL_SEC, valid_points=valid,
                padded_points=points-valid, startup=HISTORY_STARTUP,
                feature_interval_sec=FEATURE_INTERVAL_SEC)


def finite(value, name):
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"nonfinite {name}")
    return value


def rtn_basis(reference):
    reference = finite(reference, "reference state")
    if reference.shape != (6,):
        raise ValueError("reference must contain six SI components")
    position, velocity = reference[:3], reference[3:]
    normal = np.cross(position, velocity)
    radius, momentum = np.linalg.norm(position), np.linalg.norm(normal)
    if radius <= 0 or momentum <= 0:
        raise ValueError("degenerate RTN reference")
    radial, normal = position / radius, normal / momentum
    return np.column_stack((radial, np.cross(normal, radial), normal))


def make_features(state, ref_current, rho_raw, S, t, rho_ref=1e-12, *, atmosphere=None):
    if atmosphere is None:
        raise ValueError("19 features require current DTM atmosphere observation")
    lmst, f107, ap, daily_ap = finite(atmosphere, "current atmosphere")
    if not 0 <= lmst < 24 or f107 <= 0 or ap < 0 or daily_ap < 0:
        raise ValueError("invalid atmosphere feature values")
    phase = 2 * math.pi * lmst / 24
    state, ref = finite(state, "predicted state"), finite(ref_current, "current reference")
    if state.shape != (6,) or ref.shape != (6,):
        raise ValueError("position and velocity require six SI components")
    finite([rho_raw, S, t, rho_ref], "feature scalars")
    if rho_raw <= 0 or rho_ref <= 0:
        raise ValueError("raw atmospheric density and density reference must be positive")
    Q = rtn_basis(ref)
    return finite(np.r_[Q.T @ state[:3], Q.T @ state[3:], Q.T @ (state[:3] - ref[:3]),
                        Q.T @ (state[3:] - ref[3:]),
                        (math.log(rho_raw) - math.log(rho_ref)) / math.log(10), S, math.sin(phase), math.cos(phase), f107, ap, daily_ap], "features")


def _initial_train_episodes(source):
    if hasattr(source, "iter_refs"):
        from .io import load_episode, sha256
        for ref in source.iter_refs(split="train", maximum_generation=0):
            if hasattr(source,'load'):
                episode=source.load(ref)
            else:
                if ref.get("sha256") and sha256(ref["path"]) != ref["sha256"]:
                    raise ValueError("initial train scaler input digest changed")
                episode=load_episode(ref["path"],store=source.artifacts) if hasattr(source,'artifacts') else load_episode(ref["path"])
            if episode.get("case_id", episode.get("id")) != ref["case_id"] or episode.get("split") != "train":
                raise ValueError("scaler episode identity differs from train catalog")
            yield episode
    else:
        yield from source


def fit_scaler(episodes, history_points=60, rho_ref=1e-12):
    """Streaming population statistics from gen0 train rows 0..K-1 only.

    Each episode is released before the next one. Repeated startup padding and
    the endpoint feature row never inflate the statistics. Later generations
    cannot change this scaler.
    """
    points = _index(history_points, "history_points", 1)
    count, case_count = 0, 0
    mean, m2 = np.zeros(19), np.zeros(19)
    import hashlib
    case_digest = hashlib.sha256()
    for episode in _initial_train_episodes(episodes):
        if episode.get("split") != "train" or int(episode.get("generation", 0)) != 0:
            continue
        if episode.get("data_role", "collection") != "collection":
            raise ValueError("evaluation traces cannot fit the training scaler")
        if episode.get("schema") != SCHEMA:
            raise ValueError("incompatible initial training episode schema")
        rows = finite(episode["features"], "initial train features")
        times = np.asarray(episode["feature_times"])
        decisions = np.asarray(episode["decision_times"])
        if (rows.ndim != 2 or rows.shape[1] != 19 or len(rows) != len(decisions)+1
                or not np.array_equal(times, np.arange(len(rows))*FEATURE_INTERVAL_SEC)
                or not np.array_equal(decisions, times[:-1])):
            raise ValueError("scaler requires the causal 50-second feature grid")
        values = rows[:-1]
        if not len(values):
            raise ValueError("initial train episode has no decisions")
        n = len(values)
        chunk_mean = values.mean(axis=0)
        delta = chunk_mean-mean
        m2 += ((values-chunk_mean)**2).sum(axis=0) + delta**2*count*n/(count+n)
        mean += delta*n/(count+n)
        count += n
        case_count += 1
        case_digest.update(fingerprint({"case_id": episode.get("case_id", episode.get("id")), "generation": 0}).encode())
    if not count:
        raise ValueError("no generation0 train decision feature rows for scaler")
    std = np.sqrt(m2/count)
    std[std == 0] = 1.
    scaler = dict(schema=SCHEMA, feature_names=FEATURE_NAMES, units=FEATURE_UNITS,
                  mean=mean.tolist(), std=std.tolist(), fitted_on="train",
                  fitted_generation=0, rho_ref=float(rho_ref), history_points=points,
                  history_startup=HISTORY_STARTUP, feature_interval_sec=FEATURE_INTERVAL_SEC,
                  count=count, case_count=case_count, case_identity=case_digest.hexdigest(),
                  statistics_rows="initial generation0 train decision feature rows; endpoint excluded; no padding")
    scaler["fingerprint"] = fingerprint(scaler)
    return scaler


def transform(value, scaler):
    if (scaler.get("schema") != SCHEMA or scaler.get("feature_names") != FEATURE_NAMES
            or scaler.get("fitted_on") != "train" or scaler.get("fitted_generation") != 0
            or scaler.get("feature_interval_sec") != FEATURE_INTERVAL_SEC):
        raise ValueError("incompatible scaler/schema")
    if fingerprint({k: v for k, v in scaler.items() if k != "fingerprint"}) != scaler.get("fingerprint"):
        raise ValueError("scaler fingerprint mismatch")
    value = finite(value, "raw features")
    mean, std = finite(scaler["mean"], "scaler mean"), finite(scaler["std"], "scaler std")
    if value.ndim < 1 or value.shape[-1] != 19 or mean.shape != (19,) or std.shape != (19,) or np.any(std <= 0):
        raise ValueError("expected 19 features and positive 19-feature scales")
    return finite((value-mean)/std, "standardized features")


class OnlineHistory:
    def __init__(self, scaler=None, points=60):
        self.scaler, self.points = scaler, _index(points, "points", 1)
        self.rows = deque(maxlen=self.points)
        self.last_t = None
        self.row_index = -1

    def append(self, value, t):
        t = _index(t, "t")
        if (self.last_t is None and t != 0) or (self.last_t is not None and t != self.last_t+FEATURE_INTERVAL_SEC):
            raise ValueError("history timestamps must start at0 and advance exactly50 TCG seconds")
        value = finite(value, "history row")
        if value.shape != (19,):
            raise ValueError("history row must contain 19 features")
        self.rows.append(value.copy())
        self.last_t = t
        self.row_index += 1

    def array(self, standardized=False):
        if not self.rows:
            raise ValueError("input history needs the current observation")
        result = history_window(np.asarray(self.rows), len(self.rows)-1, self.points)
        if standardized:
            if self.scaler is None:
                raise ValueError("standardization requires a scaler")
            return transform(result, self.scaler)
        return result

    def reference(self):
        if self.row_index < 0:
            raise ValueError("empty online history")
        return history_reference(self.row_index, self.points)

    def vector(self):
        return self.array()


def observe_features(sim, state, reference, previous_S, t, rho_ref=1e-12):
    """Query exactly this current DTM state/time; historical rows are immutable."""
    observation = sim.feature_observation(t, state.copy())
    if observation["t"] != t:
        raise ValueError("feature observation time mismatch")
    sim.last_feature_audit = dict(t_TCG=t,state_fingerprint=fingerprint(state),**observation.get("audit",{}))
    return make_features(state, reference, observation["raw_density"], previous_S, t,
                         rho_ref, atmosphere=observation["atmosphere"])

