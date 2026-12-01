#!/usr/bin/env python3
"""Read-only config check only; never create cases, build, or start jobs."""
import argparse
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", choices=["production"], default="production")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from orbit_policy.config import load_config
    config = load_config(args.config or root/"configs/production_120s_no_search.json")
    counts = config["random"]["split_counts"]
    print(f"Configuration valid: {config['schema']}")
    print(f"Cases (not drawn): train={counts['train']}, validation={counts['validation']}, test={counts['test']}; total={sum(counts.values())}")
    print(f"Duration: {config['duration_sec']} TCG s; states={config['duration_sec']+1}; intervals={config['duration_sec']}; S interval=1 s")
    print(f"Output: {config['output_dir']}")
    print("No case draw, native execution, data collection, training, or evaluation was started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
