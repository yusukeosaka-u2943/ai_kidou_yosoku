"""Create a new platform-specific config without overwriting saved experiments."""
import argparse
from pathlib import Path

from .io import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("smoke", "production"), required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--brief-executable", type=Path)
    parser.add_argument("--model-backend", choices=("reference", "official"))
    parser.add_argument("--fast-teacher", action="store_true", help="Use strict optimized build and constant-S dense sampling")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.run_dir.exists():
        raise FileExistsError("choose new config and run directory names; existing experiments are preserved")
    source = "smoke.json" if args.kind == "smoke" else "production_64.json"
    config = read_json(Path(__file__).parents[1] / "configs" / source)
    config["warmup_sec"] = 0
    config["history_startup"] = "repeat_initial_v1"
    config.setdefault("sensitivity", {})["start_times_sec"] = [0]
    config["output_dir"] = str(args.run_dir.resolve())
    config["native"].update({name.replace("_", "_"): str(getattr(args, name).resolve())
                        for name in ("repo", "data_dir", "template", "executable")})
    config["native"]["timeout_sec"] = 180
    if args.brief_executable:
        config["native"]["brief_executable"] = str(args.brief_executable.resolve())
    if args.model_backend:
        config["model"]["backend"] = args.model_backend
        config["model"]["device"] = "cuda" if args.model_backend == "official" else "cpu"
    if args.fast_teacher:
        manifest = read_json(args.executable.resolve().parents[1] / "build_manifest.json")
        from .io import sha256
        if manifest.get("dense_protocol") != "constant-S-sampled-v1" or manifest.get("executable_sha256") != sha256(args.executable):
            raise ValueError("--fast-teacher requires a verified new strict sampled build")
        config["native"]["sampled_propagation"] = True
        config["search"]["propagation"] = "dense_constant"
    import os
    for name in ("repo","data_dir","template","executable","brief_executable"):
        if config["native"].get(name):
            config["native"][name] = os.path.relpath(config["native"][name],args.output.resolve().parent)
    config["output_dir"] = os.path.relpath(args.run_dir.resolve(),args.output.resolve().parent)
    write_json(args.output, config)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
