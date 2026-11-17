"""One-second orbit-error teachers with central gravity and aerodynamic drag."""
from pathlib import Path
import re

PROFILE = "central_drag_position_fd_19_v3"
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
    if config.get("experiment_profile") != PROFILE:
        raise ValueError("unknown experiment_profile")
    if (config["search"]["horizon_sec"] != 1 or config["warmup_sec"] != 0
            or config["update_interval_sec"] != 1):
        raise ValueError("central/drag teachers must decide at t=0 and every second with horizon=1")
    if config.get("reuse_completed_teachers_from"):
        raise ValueError("changed physics/horizon requires newly generated teachers")
    if config["native"].get("required_force_flags") != FORCE_FLAGS:
        raise ValueError("central/drag runtime force guard is required")
    verify_force_flags(Path(config["native"]["template"]).read_text(encoding="utf-8-sig"))
