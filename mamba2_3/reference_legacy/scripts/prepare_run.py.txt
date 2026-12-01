"""Seed a new Linux run with the preserved cases, then audit actual resources."""
import argparse
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from orbit_policy.config import load_config
from orbit_policy.cases import validate_manifest
from orbit_policy.io import read_json, write_json
from orbit_policy.pipeline import plan
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("kind", choices=("smoke", "production"))
p.add_argument("--config",type=Path)
a = p.parse_args()
config = load_config(a.config if a.config else root / "configs" / ("smoke.json" if a.kind == "smoke" else "production_64.json"))
saved = read_json(root / "cases" / ("smoke_start0.json" if a.kind == "smoke" else "production_100.json"))
validate_manifest(config, saved)
directory = Path(config["output_dir"])
resolved, cases = directory / "config.resolved.json", directory / "cases.json"
if resolved.exists():
    if read_json(resolved) != config or not cases.is_file() or read_json(cases) != saved:
        raise ValueError("existing run differs; choose a new output directory")
else:
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("refusing nonempty run directory")
    write_json(resolved, config)
    write_json(cases, saved)
plan(config)
