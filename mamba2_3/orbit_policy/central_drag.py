"""Preserved central-gravity/drag force switches for the 120-second profile."""
from pathlib import Path
import re

PROFILE = "central_gravity_drag_120s_no_search_v5"
FORCE_FLAGS = {name: False for name in (
    "use_chikyuu_jyuuryoku", "use_doutekihosei_CnmSnm", "Sun_G_onoff", "Moon_G_onoff",
    "Mercury_G_onoff", "Venus_G_onoff", "Mars_G_onoff", "Jupiter_G_onoff", "Saturn_G_onoff",
    "use_taiyoufukusya", "use_chikyuu_albedo", "use_chikyuu_netsuhousya", "use_ippansoutairon")}
FORCE_FLAGS.update(use_kuukiteikou=True, use_dtm_density_scale=True)


def verify_force_flags(text, expected=FORCE_FLAGS):
    actual = {}
    for name, value in expected.items():
        matches = re.findall(r"^\s*" + re.escape(name) + r"\s*=\s*\.(true|false)\.", text, re.I | re.M)
        if len(matches) != 1 or (matches[0].lower() == "true") != value:
            raise ValueError(f"central/drag experiment requires {name}={value}")
        actual[name] = value
    return actual


def validate_profile(config):
    if config.get("experiment_profile") != "central_gravity_drag_120s_no_search_v5":
        raise ValueError("wrong no-search experiment profile")
    if config["warmup_sec"] != 0 or config["update_interval_sec"] != 1:
        raise ValueError("all 120 origins use the source causal-history convention")
    if config["native"].get("required_force_flags") != FORCE_FLAGS:
        raise ValueError("physical force switches must be preserved")
    verify_force_flags(Path(config["native"]["template"]).read_text(encoding="utf-8-sig"))
