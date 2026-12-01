"""Pure configuration validation for the isolated 120 s, no-search experiment.

Loading a configuration never creates a directory, samples a case, or opens a
native session. Only the explicit later ``plan`` command can create cases.
"""
from copy import deepcopy
from datetime import datetime, timezone
import math
import re
from pathlib import Path

from . import SCHEMA
from .central_drag import FORCE_FLAGS, verify_force_flags
from .contracts import PROJECT_ROOT, ensure_output_path
from .io import read_json

PROFILE = "central_gravity_drag_120s_no_search_v5"
SPLITS = ("train", "validation", "test")
DEFAULTS = {
    "schema": SCHEMA, "experiment_profile": PROFILE,
    "backend": "fortran", "smoke_test": False,
    "duration_sec": 120, "warmup_sec": 0,
    "history_startup": "repeat_initial_v1", "history_points": 60,
    "update_interval_sec": 1, "initial_scale": 1.0, "rho_ref": 1e-12,
    "output_dir": "../runs/production_120s_no_search_v5",
    "native": {
        "repo": "../source", "data_dir": "../../mamba2_2/runtime_data",
        "template": "../input/template_central_drag.inp",
        "executable": "../build_120s_no_search/build/my_program",
        "brief_executable": "../build_120s_no_search/build/brief",
        "build_manifest": "../build_120s_no_search/build_manifest.json",
        "timeout_sec": 180, "sampled_propagation": False,
        "required_force_flags": FORCE_FLAGS.copy(),
    },
    "space_weather": {"policy": "dtm_observed_interp_ap_interp_daily_Ap", "confirmed": True,
                      "information_regime": "historical_reanalysis"},
    "position_loss": {"position_huber_delta_m": 1.0, "delta_provisional": False,
                      "finite_difference_h": 3.0, "h_provisional": False,
                      "selection": "validation_h_sweep_2026-11-14",
                      "stability_factors": [0.5, 1.0, 2.0], "stability_rtol": 0.2,
                      "stability_atol": 1e-12, "check_every_batches": 100, "workers": 8},
    "random": {
        "period_start": "2015-03-01T00:00:00+00:00",
        "period_end": "2026-03-01T00:00:00+00:00",
        "earth_radius_km": 6378.137,
        "orbit_seed": 20261105, "epoch_seed": 20261106, "split_seed": 20261107,
        "split_counts": {"train": 200000, "validation": 10000, "test": 10000},
        "case_id_prefix": "case120_",
        "elements": {
            "a_km": [6778.137, 6978.137], "rishin_e": [0.0, 0.015],
            "i_rad": [0.0, math.pi], "LargeOmega_rad": [0.0, 2 * math.pi],
            "small_omega_rad": [0.0, 2 * math.pi], "heikin_M0_rad": [0.0, 2 * math.pi],
        },
    },
    "case_store": {"batch_size": 1000},
    "collection_resource_identity": None,
    "model": {
        "kinds": ["mamba2"], "backend": "official", "device": "cuda",
        "d_model": 32, "layers": 2, "expand": 2,
        "headdim": 16, "d_state": 16, "d_conv": 4,
        "learning_rate": 1e-3, "weight_decay": 1e-4,
        "batch_size": 64, "epochs": 100, "patience": 10, "min_delta": 0.0,
        "seed": 42, "threads": 1, "activation": "silu", "loss": "position_huber",
    },
    "execution": {"case_workers": 64, "checkpoint_every_sec": 60,
                  "max_abs_scale": None, "resume": True},
    "dagger": {"rounds": 1, "policy_kind": "mamba2",
               "adoption": "all_successful_train_decisions"},
    "evaluation": {"include_training": True, "warmup_metric_start_sec": 1,
                   "methods": ["uncorrected_dtm", "mamba2"]},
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


def _known_settings(patch, defaults, prefix=""):
    for key, value in patch.items():
        if key not in defaults:
            raise ValueError(f"unknown/retired experiment setting: {prefix}{key}")
        if isinstance(value, dict) and isinstance(defaults[key], dict):
            _known_settings(value, defaults[key], f"{prefix}{key}.")


def validate(c):
    if c.get("schema") != SCHEMA or c.get("experiment_profile") != PROFILE:
        raise ValueError("incompatible schema/profile: new 120s no-search configuration required")
    for retired in ("search", "constant_search", "sensitivity", "case_manifest_path", "reuse_completed_teachers_from"):
        if retired in c:
            raise ValueError(f"retired search/teacher setting: {retired}")
    if c["backend"] not in ("fortran", "mock") or not isinstance(c["smoke_test"], bool):
        raise ValueError("backend must be fortran/mock with a boolean smoke_test flag")
    if c["backend"] == "mock" and not c["smoke_test"]:
        raise ValueError("mock backend is restricted to explicit artificial unit fixtures")
    for key in ("duration_sec", "history_points", "update_interval_sec"):
        _integer(c[key], key)
    if c["warmup_sec"] != 0 or c["history_startup"] != "repeat_initial_v1":
        raise ValueError("warmup=0 and source repeat_initial_v1 history are required")
    if c["history_points"] != 60 or c["update_interval_sec"] != 1:
        raise ValueError("history is 60 points, S is updated every one TCG second")
    if c["initial_scale"] != 1.0:
        raise ValueError("initial collection requires applied S=1, never a teacher label")
    _finite(c["rho_ref"], "rho_ref", 0, True)
    _finite(c["native"]["timeout_sec"], "native.timeout_sec", 0, True)
    if c["native"].get("required_force_flags") != FORCE_FLAGS:
        raise ValueError("unchanged central gravity/drag force guard is required")
    for key in ("repo", "template", "executable", "brief_executable", "build_manifest"):
        if not c["native"].get(key):
            raise ValueError(f"native.{key} is required")
    # Validate the copied input, not the reference project's files. No native call.
    if c["backend"] == "fortran":
        verify_force_flags(Path(c["native"]["template"]).read_text(encoding="utf-8-sig"))
    ensure_output_path(c["output_dir"])
    for key in ("repo", "template", "executable", "brief_executable", "build_manifest"):
        ensure_output_path(c["native"][key])
    data = Path(c["native"]["data_dir"]).resolve()
    allowed_data = (PROJECT_ROOT.parent / "mamba2_2" / "runtime_data").resolve()
    if data != allowed_data and not data.is_relative_to(PROJECT_ROOT):
        raise ValueError("data_dir must be own data or the read-only sibling mamba2_2/runtime_data")
    r = c["random"]
    if not isinstance(r["case_id_prefix"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", r["case_id_prefix"]):
        raise ValueError("case_id_prefix requires letters/digits/underscore/hyphen")
    start, end = _datetime(r["period_start"]), _datetime(r["period_end"])
    if (end - start).total_seconds() <= c["duration_sec"] + 1:
        raise ValueError("sampling period cannot contain the complete case UTC envelope")
    if not isinstance(r["split_counts"], dict) or set(r["split_counts"]) != set(SPLITS):
        raise ValueError("split_counts must explicitly name train, validation and test")
    for split in SPLITS:
        _integer(r["split_counts"][split], f"random.split_counts.{split}")
    for key in ("orbit_seed", "epoch_seed", "split_seed"):
        _integer(r[key], f"random.{key}", 0)
    if set(r["elements"]) != set(DEFAULTS["random"]["elements"]):
        raise ValueError("six named independent Kepler element ranges are required")
    for key, bounds in r["elements"].items():
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f"invalid bounds for {key}")
        for value in bounds:
            _finite(value, key)
        if bounds[0] > bounds[1]:
            raise ValueError(f"reversed bounds for {key}")
    if not 0 <= r["elements"]["rishin_e"][0] <= r["elements"]["rishin_e"][1] < 1:
        raise ValueError("elliptic eccentricity is required")
    if r["elements"]["a_km"][0] <= 0:
        raise ValueError("positive semi-major axis required")
    if not c["smoke_test"]:
        if c["duration_sec"] != 120 or r["split_counts"] != DEFAULTS["random"]["split_counts"]:
            raise ValueError("production is 120 seconds with explicit 200000/10000/10000 cases")
        if (start, end) != (_datetime(DEFAULTS["random"]["period_start"]), _datetime(DEFAULTS["random"]["period_end"])):
            raise ValueError("production calendar is [2015-03-01, 2026-03-01) UTC")
        if r["elements"] != DEFAULTS["random"]["elements"] or r["earth_radius_km"] != 6378.137:
            raise ValueError("production orbit ranges and Earth radius must match the reference")
    m = c["model"]
    if m["kinds"] != ["mamba2"] or c["dagger"]["policy_kind"] != "mamba2":
        raise ValueError("this operational configuration runs Mamba-2 only")
    if m["backend"] not in ("official", "reference") or m["loss"] != "position_huber":
        raise ValueError("Mamba backend official/reference with position_huber loss is required")
    for key in ("d_model", "layers", "expand", "headdim", "d_state", "d_conv", "batch_size", "epochs", "patience", "threads"):
        _integer(m[key], f"model.{key}")
    architecture = ("d_model", "layers", "expand", "headdim", "d_state", "d_conv")
    if any(m[k] != DEFAULTS["model"][k] for k in architecture):
        raise ValueError("source Mamba-2 architecture must be preserved")
    if (m["d_model"] * m["expand"]) % m["headdim"]:
        raise ValueError("Mamba inner dimension must be divisible by headdim")
    _finite(m["learning_rate"], "model.learning_rate", 0, True)
    for key in ("weight_decay", "min_delta"):
        _finite(m[key], f"model.{key}", 0)
    _integer(m["seed"], "model.seed", 0)
    if not isinstance(m["device"], str) or not m["device"]:
        raise ValueError("model.device must name a torch device or auto")
    for key in ("case_workers", "checkpoint_every_sec"):
        _integer(c["execution"][key], f"execution.{key}")
    if c["execution"]["max_abs_scale"] is not None:
        raise ValueError("signed absolute S is unbounded: no output clipping is permitted")
    if not isinstance(c["execution"]["resume"], bool):
        raise ValueError("execution.resume must be boolean")
    _integer(c["case_store"]["batch_size"], "case_store.batch_size")
    _integer(c["dagger"]["rounds"], "dagger.rounds", 0)
    if c["dagger"]["adoption"] != "all_successful_train_decisions":
        raise ValueError("self-rollout additional collection is train-only")
    if c["evaluation"]["methods"] != ["uncorrected_dtm", "mamba2"] or c["evaluation"]["warmup_metric_start_sec"] != 1:
        raise ValueError("evaluation uses uncorrected DTM/Mamba from t=1, without teacher search")
    w = c["space_weather"]
    if w["policy"] != "dtm_observed_interp_ap_interp_daily_Ap" or w["information_regime"] != "historical_reanalysis":
        raise ValueError("source space-weather/reanalysis definitions must be preserved")
    loss = c["position_loss"]
    for key in ("position_huber_delta_m", "finite_difference_h", "stability_rtol", "stability_atol"):
        _finite(loss[key], key, 0, True)
    for key in ("workers", "check_every_batches"):
        _integer(loss[key], key)
    if loss["stability_factors"] != [0.5, 1.0, 2.0]:
        raise ValueError("stability test compares h/2, h, 2h")
    # User explicitly keeps the source h=3 m-independent scalar step and delta=1 m.
    if loss["finite_difference_h"] != 3.0 or loss["position_huber_delta_m"] != 1.0:
        raise ValueError("source finite_difference_h=3.0 and position_huber_delta_m=1.0 must be retained")
    return c


def require_training_choices(c):
    if not c["space_weather"]["confirmed"]:
        raise ValueError("space-weather policy requires confirmation")
    p = c["position_loss"]
    if p["delta_provisional"] or p["h_provisional"]:
        raise ValueError("finalized source delta and finite-difference h are required")


def load_config(path):
    path = Path(path).resolve()
    patch = read_json(path)
    _known_settings(patch, DEFAULTS)
    c = merge(deepcopy(DEFAULTS), patch)
    c["config_path"] = str(path)
    c["output_dir"] = str((path.parent / c["output_dir"]).resolve())
    for key in ("repo", "data_dir", "template", "executable", "brief_executable", "build_manifest"):
        c["native"][key] = str((path.parent / c["native"][key]).resolve())
    return validate(c)
