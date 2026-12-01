"""SI features with one common reference RTN basis and signed absolute S."""
from collections import deque
import math
import hashlib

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


def history_window(features, t, points=60):
    """Causal fixed-size window, left-padded by the earliest available row.

    t=0 uses only the actual initial observation. Padding is an encoding of
    missing history, never a simulated/future observation. Stored episode rows
    and scaler statistics remain unpadded. No fixed-S propagation is required.
    """
    values = np.asarray(features)
    if (values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES)
            or isinstance(t, bool) or int(t) != t or not 0 <= t < len(values)
            or isinstance(points, bool) or int(points) != points or points < 1):
        raise ValueError("history requires an available integer index and positive window size")
    t, points = int(t), int(points)
    rows = values[max(0, t-points+1):t+1]
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite causal history")
    missing = points-len(rows)
    return (np.concatenate((np.repeat(rows[:1], missing, axis=0), rows), axis=0)
            if missing else rows.copy())


def history_reference(t, points):
    valid = min(points, t+1)
    return dict(first_TCG=max(0, t-points+1), last_TCG=t,
                valid_points=valid, padded_points=points-valid,
                startup=HISTORY_STARTUP)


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


def _used_rows(episode, history_points):
    features = finite(episode["features"], "training features")
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError("features must have shape [time,19]")
    decisions = np.asarray(episode.get("decision_times", np.arange(len(features) - 1)))
    if decisions.ndim != 1 or not np.issubdtype(decisions.dtype, np.integer):
        raise ValueError("decision_times must be integer row indices")
    mask = np.zeros(len(features), dtype=bool)
    for t in decisions:
        if t < 0 or t >= len(features) - 1:
            raise ValueError("history window crosses an episode boundary")
        mask[max(0, t - history_points + 1):t + 1] = True
    return features[mask]


def fit_scaler(episodes, history_points=60, rho_ref=1e-12):
    """One-pass train/gen0 statistics; padding and final unseen endpoints excluded."""
    count, case_count = 0, 0
    mean, m2 = np.zeros(len(FEATURE_NAMES)), np.zeros(len(FEATURE_NAMES))
    cases_digest = hashlib.sha256()
    for episode in episodes:
        if episode["split"] != "train" or episode.get("generation", 0) != 0:
            continue
        values = _used_rows(episode, history_points)
        n = len(values)
        if not n:
            continue
        chunk_mean = values.mean(axis=0)
        chunk_m2 = np.square(values - chunk_mean).sum(axis=0)
        difference = chunk_mean - mean
        total = count + n
        m2 += chunk_m2 + difference * difference * (count * n / total)
        mean += difference * (n / total)
        count = total
        case_count += 1
        cases_digest.update(fingerprint(dict(case_id=episode.get("case_id", episode.get("id")),
                                              generation=0)).encode())
    if not count:
        raise ValueError("no initial train history rows available for scaler")
    std = np.sqrt(np.maximum(m2 / count, 0.))
    std[std == 0] = 1.0
    scaler = {"schema": SCHEMA, "feature_names": FEATURE_NAMES, "units": FEATURE_UNITS,
              "mean": mean.tolist(), "std": std.tolist(), "fitted_on": "train",
              "rho_ref": float(rho_ref), "history_points": int(history_points), "count": count,
              "history_startup": HISTORY_STARTUP, "generation": 0, "case_count": case_count,
              "case_ids_fingerprint": cases_digest.hexdigest(),
              "statistics_rows": "union of eligible history-window rows counted once per episode"}
    scaler["fingerprint"] = fingerprint(scaler)
    return scaler


def transform(value, scaler):
    if (scaler.get("schema") != SCHEMA or scaler.get("feature_names") != FEATURE_NAMES or
            scaler.get("fitted_on") != "train"):
        raise ValueError("incompatible scaler/schema")
    if fingerprint({key: value for key, value in scaler.items() if key != "fingerprint"}) != scaler.get("fingerprint"):
        raise ValueError("scaler fingerprint mismatch")
    value = finite(value, "raw features")
    if value.shape[-1] != len(FEATURE_NAMES):
        raise ValueError("expected 19 features")
    return finite((value - np.asarray(scaler["mean"])) / np.asarray(scaler["std"]), "standardized features")


class OnlineHistory:
    def __init__(self, scaler=None, points=60):
        self.scaler, self.points = scaler, points
        self.rows = deque(maxlen=points)
        self.last_t = None

    def append(self, value, t):
        if self.last_t is not None and t != self.last_t + 1:
            raise ValueError("history timestamps must be contiguous TCG seconds")
        value = finite(value, "history row")
        if value.shape != (len(FEATURE_NAMES),):
            raise ValueError("history row must contain 19 features")
        self.rows.append(value.copy())
        self.last_t = t

    def array(self, standardized=False):
        if not self.rows:
            raise ValueError("input history needs at least the current observation")
        result = history_window(np.asarray(self.rows), len(self.rows)-1, self.points)
        if standardized:
            if self.scaler is None:
                raise ValueError("standardization requires a scaler")
            return transform(result, self.scaler)
        return result

    def vector(self):
        """Unlike the legacy flatten MLP, return an explicit [time,features] array."""
        return self.array()


def observe_features(sim, state, reference, previous_S, t, rho_ref=1e-12):
    """Query exactly this DTM state/time; never reuse a candidate endpoint audit."""
    observation = sim.feature_observation(t, state.copy())
    if observation["t"] != t:
        raise ValueError("feature observation time mismatch")
    sim.last_feature_audit = dict(t_TCG=t,state_fingerprint=fingerprint(state),**observation.get("audit",{}))
    return make_features(state, reference, observation["raw_density"], previous_S, t,
                         rho_ref, atmosphere=observation["atmosphere"])
