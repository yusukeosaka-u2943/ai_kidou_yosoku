"""Run versioned absolute-S experiments without changing legacy experiments."""
import argparse
import os
from pathlib import Path

from .config import load_config


def main():
    # Set before any CUDA context is created; keep an explicit user setting.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("environment", "plan", "sensitivity", "generate", "resume", "train", "evaluate", "dagger", "estimate", "run"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--allow-production", action="store_true", help="Explicitly start expensive 100-case propagation after plan/estimate")
    parser.add_argument("--generation", type=int)
    parser.add_argument("--smoke-results", type=Path, help="Completed small real-Fortran run for runtime/storage extrapolation")
    args = parser.parse_args()
    config = load_config(args.config)
    from . import pipeline
    if not config["smoke_test"] and args.command in ("run", "generate", "resume", "train", "dagger", "evaluate", "sensitivity") and not args.allow_production:
        raise RuntimeError("production propagation requires --allow-production after inspecting plan, sensitivity and runtime/storage estimate")
    if args.command == "environment":
        from .environment import inspect_environment
        from .io import write_json
        result = inspect_environment()
        print(result)
    elif args.command == "sensitivity":
        from .sensitivity import run
        manifest = pipeline._manifest(config)
        pipeline._ready(config)
        run(config, manifest, pipeline.root(config) / "sensitivity")
    elif args.command == "estimate":
        from .estimate import estimate
        if args.smoke_results is None:
            raise ValueError("--smoke-results must point to a measured real-Fortran small run")
        estimate(config, args.smoke_results)
    elif args.command in ("train", "evaluate"):
        if args.command == "train":
            pipeline.train(config, 0 if args.generation is None else args.generation)
        else:
            pipeline.evaluate(config, args.generation)
    elif args.command == "resume":
        pipeline.run(config)
    else:
        getattr(pipeline, args.command)(config)
    print(f"Saved: {config['output_dir']}")


if __name__ == "__main__":
    main()
