"""Explicit future-only build into this derivative; --help never builds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--no-pythonc", action="store_true", help="disable automatic re-exec via pythonc sleep-inhibit")
    args = parser.parse_args(raw_argv)
    if not args.execute:
        parser.error("building requires --execute")
    if args.jobs < 1:
        parser.error("jobs must be positive")

    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    if argv is None:
        from orbit_policy.pythonc_guard import ensure_pythonc_for_execution
        ensure_pythonc_for_execution([str(Path(__file__).resolve()), *raw_argv], disabled=args.no_pythonc)

    from orbit_policy.contracts import ensure_output_path
    from orbit_policy.io import sha256
    directory = ensure_output_path(project / "build_120s_no_search")
    if not directory.exists():
        subprocess.run([
            sys.executable, "-B", "-m", "history_mlp.native.build_linux",
            "--repo", str(ensure_output_path(project / "source")),
            "--spice-root", str(project.parent / "mamba2_2/external/naif/toolkit"),
            "--output", str(directory), "--build-type", "Release", "--jobs", str(args.jobs),
        ], cwd=project, check=True)
    manifest = json.loads((directory / "build_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("feature_protocol") != "dtm-current-state-19-v3":
        raise ValueError("wrong feature protocol")
    if manifest.get("builder_sha256") != sha256(project / "history_mlp/native/build_native.py"):
        raise ValueError("builder changed; preserve existing build and choose a fresh derivative")
    for rel, digest in manifest["original_sha256"].items():
        if sha256(project / "source" / rel) != digest:
            raise ValueError("source changed: " + rel)
    for name, digest in manifest["generated_sha256"].items():
        if sha256(directory / "src" / name) != digest:
            raise ValueError("generated source changed: " + name)
    for name in ("history_mlp_control.f90", "history_mlp_server.f90"):
        if sha256(directory / "src" / name) != sha256(project / "history_mlp/native" / name):
            raise ValueError("native driver changed")
    for name, key in (("my_program", "executable_sha256"), ("brief", "brief_sha256")):
        if sha256(directory / "build" / name) != manifest[key]:
            raise ValueError("executable changed")
    print("Derivative native build verified:", directory)


if __name__ == "__main__":
    main()
