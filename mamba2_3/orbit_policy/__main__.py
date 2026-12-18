"""Separate, explicitly gated stages for the 120-second no-search experiment."""
import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "plan", "collect", "train", "dagger", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--generation", type=int)
    parser.add_argument("--execute", action="store_true", help="explicitly start this stage, only when ready for real jobs")
    parser.add_argument("--no-pythonc", action="store_true", help="disable automatic re-exec via pythonc sleep-inhibit")
    args = parser.parse_args(raw_argv)

    from .config import load_config
    c = load_config(args.config)
    if args.command == "inspect":
        print(json.dumps(dict(
            schema=c["schema"],
            duration_sec=c["duration_sec"],
            split_counts=c["random"]["split_counts"],
            total_cases=sum(c["random"]["split_counts"].values()),
            sequence_shape=[c["history_points"], 19],
            model_kinds=c["model"]["kinds"],
            finite_difference_h=c["position_loss"]["finite_difference_h"],
            position_huber_delta_m=c["position_loss"]["position_huber_delta_m"],
            output_dir=c["output_dir"],
            note="inspection only; no cases drawn or jobs started",
        ), indent=2))
        return

    if not args.execute:
        parser.error("this stage starts real work; --execute is required")

    if argv is None:
        from .pythonc_guard import ensure_pythonc_for_execution
        ensure_pythonc_for_execution(["-m", "orbit_policy", *raw_argv], disabled=args.no_pythonc)

    from . import pipeline
    if args.command == "train":
        pipeline.train(c, 0 if args.generation is None else args.generation)
    elif args.command == "dagger":
        pipeline.dagger(c, 1 if args.generation is None else args.generation)
    elif args.command == "evaluate":
        pipeline.evaluate(c, args.generation)
    else:
        getattr(pipeline, args.command)(c)


if __name__ == "__main__":
    main()
