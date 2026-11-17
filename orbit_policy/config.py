"""Explicit experiment contract; no implicit sign or rate constraint on S."""
from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path

from . import SCHEMA
from .io import read_json

DEFAULTS = {
    "schema": SCHEMA,
    "backend": "fortran",
    "smoke_test": False,
    "duration_sec": 6000,
    "warmup_sec": 0,
    "history_startup": "repeat_initial_v1",
    "history_points": 60,
    "update_interval_sec": 1,
    "initial_scale": 1.0,
    "rho_ref": 1e-12,
    "output_dir": "../runs/position_fd_19_v3",
    "native": {"timeout_sec": 180},
    "space_weather": {"policy": "dtm_observed_interp_ap_interp_daily_Ap", "confirmed": True,
                      "information_regime": "historical_reanalysis"},
    "position_loss": {"position_huber_delta_m": None, "delta_provisional": True,
                      "finite_difference_h": 0.1, "h_provisional": True,
                      "stability_factors": [0.5, 1., 2.], "stability_rtol": 0.2,
                      "stability_atol": 1e-12, "check_every_batches": 100,
                      "workers": 8},
    "random": {
        "period_start": "2015-03-01T00:00:00+00:00",
        "period_end": "2026-03-01T00:00:00+00:00",
        "earth_radius_km": 6378.137,
        "orbit_seed": 20261105,
        "epoch_seed": 20261106,
        "split_seed": 20261107,
        "split_counts": [70, 15, 15],
        "elements": {
            "a_km": [6778.137, 6978.137],
            "rishin_e": [0.0, 0.015],
            "i_rad": [0.0, math.pi],
            "LargeOmega_rad": [0.0, 2 * math.pi],
            "small_omega_rad": [0.0, 2 * math.pi],
            "heikin_M0_rad": [0.0, 2 * math.pi],
        },
    },
    "search": {
        "bounds": [-2.0, 3.0],
        "coarse_points": 9,
        "refine_levels": 1,
        "refine_points": 5,
        "horizon_sec": 1,
        "continuation": "hold_previous",
        "continuation_id": "hold_previous-v1",
        "continuation_version": "v1",
        "fixed_S": 1.0,
        "change_penalty": 0.0,
        "sample_interval_sec": 1,
        "provisional": True,
    },
    "constant_search": {
        "bounds": [-2.0, 3.0], "coarse_points": 9,
        "refine_levels": 1, "refine_points": 5,
    },
    "sensitivity": {
        "case_count": 2,
        "start_times_sec": [0],
        "scales": [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0],
        "horizons_sec": [1, 10, 30, 60, 120],
    },
    "model": {
        "backend": "official", "device": "auto", "kinds": ["mamba2"],
        "d_model": 32, "layers": 2, "expand": 2,
        "headdim": 16, "d_state": 16, "d_conv": 4,
        "learning_rate": 1e-3, "weight_decay": 1e-4,
        "batch_size": 64, "epochs": 100, "patience": 10,
        "min_delta": 0.0,
        "seed": 42, "threads": 1,
        "mlp_hidden_sizes": [64, 32], "activation": "silu", "loss": "position_huber",
    },
    "execution": {"case_workers": 1, "checkpoint_every_sec": 60,
                  "max_abs_scale": None, "resume": True},
    "dagger": {"rounds": 1, "continuation": "hold_previous", "policy_kind": "mamba2",
               "adoption": "all_successful_train_decisions"},
    "evaluation": {"include_training": True, "constant_baseline": True,
                   "warmup_metric_start_sec": 1},
}


def merge(base, patch):
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(value, name, minimum=None, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (value <= minimum if strict else value < minimum):
        raise ValueError(f"{name} is outside its allowed range")


def _datetime(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("sampling period requires timezone-aware UTC datetimes")
    return parsed.astimezone(timezone.utc)


def validate(c):
    if c.get("experiment_profile"):
        from .central_drag import validate_profile
        validate_profile(c)
    if c.get("schema") != SCHEMA:
        raise ValueError("incompatible schema: signed absolute-S experiment required")
    if c["backend"] not in ("fortran", "mock"):
        raise ValueError("backend must be fortran or mock")
    if not isinstance(c["smoke_test"], bool):
        raise ValueError("smoke_test must be boolean")
    if c["backend"] == "mock" and not c["smoke_test"]:
        raise ValueError("mock backend is restricted to explicit smoke tests")
    for name in ("duration_sec", "history_points", "update_interval_sec"):
        _integer(c[name], name)
    _integer(c["warmup_sec"], "warmup_sec", 0)
    if c.get("history_startup", "repeat_initial_v1") != "repeat_initial_v1":
        raise ValueError("unsupported causal history startup encoding")
    if c["update_interval_sec"] != 1:
        raise ValueError("absolute S is updated every one TCG second")
    if c["duration_sec"] <= c["warmup_sec"]:
        raise ValueError("duration must exceed optional warmup")
    _finite(c["initial_scale"], "initial_scale")
    _finite(c["rho_ref"], "rho_ref", 0, strict=True)
    _finite(c["native"]["timeout_sec"], "native.timeout_sec", 0, strict=True)
    if c["backend"] == "fortran":
        for key in ("repo", "data_dir", "template", "executable"):
            if not c["native"].get(key):
                raise ValueError(f"native.{key} is required")
    r = c["random"]
    start, end = _datetime(r["period_start"]), _datetime(r["period_end"])
    if (end - start).total_seconds() <= c["duration_sec"] + 1:
        raise ValueError("sampling period cannot contain the complete orbit interval")
    if len(r["split_counts"]) != 3:
        raise ValueError("split_counts must be train/validation/test counts")
    for value in r["split_counts"]:
        _integer(value, "random.split_counts")
    for key in ("orbit_seed", "epoch_seed", "split_seed"):
        _integer(r[key], f"random.{key}", 0)
    if set(r["elements"]) != set(DEFAULTS["random"]["elements"]):
        raise ValueError("six named Kepler element bounds are required")
    for key, bounds in r["elements"].items():
        if len(bounds) != 2:
            raise ValueError(f"invalid bounds for {key}")
        for value in bounds:
            _finite(value, key)
        if bounds[0] > bounds[1]:
            raise ValueError(f"reversed bounds for {key}")
    if not 0 <= r["elements"]["rishin_e"][0] <= r["elements"]["rishin_e"][1] < 1:
        raise ValueError("elliptic eccentricity required")
    if r["elements"]["a_km"][0] <= 0:
        raise ValueError("positive semi-major axis required")
    if not c["smoke_test"]:
        if (c["duration_sec"], c["history_points"]) != (6000, 60):
            raise ValueError("production requires 6000 seconds and maximum history 60")
        if r["split_counts"] != [70, 15, 15]:
            raise ValueError("production requires 100 cases split 70/15/15")
        if (start, end) != (_datetime(DEFAULTS["random"]["period_start"]),
                            _datetime(DEFAULTS["random"]["period_end"])):
            raise ValueError("production period is 2015-03-01 through 2026-03-01 exclusive")
        if r["elements"] != DEFAULTS["random"]["elements"] or r["earth_radius_km"] != 6378.137:
            raise ValueError("production orbit ranges must match the agreed 400-600 km experiment")
    for key in ("search", "constant_search"):
        s = c[key]
        if len(s["bounds"]) != 2:
            raise ValueError(f"{key}.bounds must contain two values")
        lo, hi = s["bounds"]
        _finite(lo, f"{key}.lower")
        _finite(hi, f"{key}.upper")
        if not lo < 0 < 1 <= hi:
            raise ValueError("search must include negative S, zero, one and positive S")
        _integer(s["coarse_points"], f"{key}.coarse_points", 3)
        _integer(s["refine_levels"], f"{key}.refine_levels", 0)
        _integer(s["refine_points"], f"{key}.refine_points", 3)
    s = c["search"]
    if s.get("propagation", "one_second") not in ("one_second", "dense_constant"):
        raise ValueError("search.propagation must be one_second or dense_constant")
    if s.get("propagation") == "dense_constant":
        if not c["native"].get("sampled_propagation", False) or s["continuation"] == "policy":
            raise ValueError("dense_constant requires sampled_propagation and constant continuation")
    _integer(s["horizon_sec"], "search.horizon_sec")
    if s["sample_interval_sec"] != 1:
        raise ValueError("teacher costs use every one-second endpoint")
    if s["continuation"] not in ("hold_previous", "hold_candidate", "fixed", "policy"):
        raise ValueError("invalid explicit continuation rule")
    _finite(s["fixed_S"], "search.fixed_S")
    if not isinstance(s["continuation_id"], str) or not s["continuation_id"]:
        raise ValueError("continuation_id must identify the continuation version")
    if s["change_penalty"] != 0:
        raise ValueError("the initial direct-S comparison must use change_penalty=0")
    m = c["model"]
    if m.get("kinds") != ["mamba2"]:
        raise ValueError("this package trains only model.kinds=[mamba2]")
    if m["backend"] not in ("official", "reference"):
        raise ValueError("model.backend must be official or reference")
    for key in ("d_model", "layers", "expand", "headdim", "d_state", "d_conv",
                "batch_size", "epochs", "patience", "threads"):
        _integer(m[key], f"model.{key}")
    if (m["d_model"] * m["expand"]) % m["headdim"]:
        raise ValueError("Mamba-2 inner dimension must be divisible by headdim")
    for key in ("learning_rate",):
        _finite(m[key], f"model.{key}", 0, strict=True)
    for key in ("weight_decay", "min_delta"):
        _finite(m[key], f"model.{key}", 0)
    _integer(m["seed"], "model.seed", 0)
    if not isinstance(m["device"], str) or not m["device"]:
        raise ValueError("model.device must name a torch device or auto")
    _integer(c["execution"]["case_workers"], "execution.case_workers")
    _integer(c["execution"]["checkpoint_every_sec"], "execution.checkpoint_every_sec")
    maximum = c["execution"]["max_abs_scale"]
    if maximum is not None:
        _finite(maximum, "execution.max_abs_scale", 0, strict=True)
    _integer(c["dagger"]["rounds"], "dagger.rounds", 0)
    if c["dagger"]["policy_kind"] not in m["kinds"]:
        raise ValueError("additional collection must use an enabled model")
    if c["dagger"]["continuation"] != s["continuation"]:
        raise ValueError("DAgger relabel continuation must match the initial teacher; use a new version for changes")
    if c["model"]["loss"] != "position_huber":
        raise ValueError("only position-distance Huber loss is supported")
    w = c["space_weather"]
    if w["policy"] != "dtm_observed_interp_ap_interp_daily_Ap" or w["information_regime"] != "historical_reanalysis":
        raise ValueError("unconfirmed space-weather definition; choose and document the policy")
    loss = c["position_loss"]
    if loss["position_huber_delta_m"] is not None:
        _finite(loss["position_huber_delta_m"], "position_huber_delta_m", 0, strict=True)
    for key in ("finite_difference_h", "stability_rtol", "stability_atol"):
        _finite(loss[key], key, 0, strict=True)
    for key in ("workers", "check_every_batches"):
        _integer(loss[key], key)
    if sorted(loss["stability_factors"]) != [0.5, 1., 2.]:
        raise ValueError("stability test must compare h/2, h and 2h")
    return c


def require_training_choices(c):
    p = c["position_loss"]
    if p["position_huber_delta_m"] is None:
        raise ValueError("set position_huber_delta_m after validation error statistics")
    if not c["space_weather"]["confirmed"]:
        raise ValueError("space-weather policy requires confirmation")
    if not c["smoke_test"] and (p["delta_provisional"] or p["h_provisional"]):
        raise ValueError("production requires finalized delta and finite-difference h")


def load_config(path):
    path = Path(path).resolve()
    patch = read_json(path)
    allowed = set(DEFAULTS) | {"experiment_profile", "config_path", "case_manifest_path",
                               "reuse_completed_teachers_from", "behavior_policy_id"}
    if set(patch)-allowed:
        raise ValueError("unknown/retired experiment settings: " + str(sorted(set(patch)-allowed)))
    c = merge(deepcopy(DEFAULTS), patch)
    c["config_path"] = str(path)
    c["output_dir"] = str((path.parent / c["output_dir"]).resolve())
    for key in ("repo", "data_dir", "template", "executable", "brief_executable"):
        if c["native"].get(key):
            c["native"][key] = str((path.parent / c["native"][key]).resolve())
    if c.get("case_manifest_path"):
        c["case_manifest_path"] = str((path.parent / c["case_manifest_path"]).resolve())
    if c.get("reuse_completed_teachers_from"):
        c["reuse_completed_teachers_from"] = str((path.parent / c["reuse_completed_teachers_from"]).resolve())
    return validate(c)

