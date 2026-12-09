"""Explicit future-only build into this derivative; --help never builds."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def validate_toolkit(directory):
    """Read-only check matching the Linux builder's NAIF prerequisites."""
    directory = Path(directory).resolve()
    platform_file = directory / "src/spicelib/zzplatfm.f"
    if not platform_file.is_file():
        raise FileNotFoundError(f"NAIF platform source is missing: {platform_file}")
    if not re.search(r"ATTCPY\s*\(IDXOS\)\s*=\s*'LINUX'",
                     platform_file.read_text(errors="replace"), re.I):
        raise ValueError(f"NAIF source does not declare LINUX: {platform_file}")
    for relative in ("src/spicelib", "src/support", "src/brief"):
        if not any((directory / relative).glob("*.f")):
            raise FileNotFoundError(f"NAIF Fortran sources are missing: {directory / relative}")
    if not (directory / "src/brief/brief.pgm").is_file():
        raise FileNotFoundError(f"NAIF brief main is missing: {directory / 'src/brief/brief.pgm'}")
    return directory


def resolve_toolkit(project, explicit=None, environ=None):
    """Explicit/env overrides are strict; automatic candidates are read-only."""
    env = os.environ if environ is None else environ
    selected = explicit if explicit is not None else env.get("ORBIT_SPICE_ROOT")
    if selected:
        return validate_toolkit(selected)
    project = Path(project).resolve()
    from orbit_policy.contracts import SOURCE_PROJECT_ROOT
    candidates = (project / "external/naif/toolkit",
                  SOURCE_PROJECT_ROOT / "external/naif/toolkit",
                  SOURCE_PROJECT_ROOT.parent / "mamba2_2/external/naif/toolkit",
                  SOURCE_PROJECT_ROOT.parent / "mamba2_1/external/naif/toolkit")
    reasons = []
    for candidate in candidates:
        try:
            return validate_toolkit(candidate)
        except (OSError, ValueError) as error:
            reasons.append(str(error))
    raise FileNotFoundError("No complete Linux NAIF Toolkit found. Set --spice-root or ORBIT_SPICE_ROOT.\n"
                            + "\n".join(reasons))


def verify_build(directory, project):
    from orbit_policy.io import sha256
    if not (directory / "build_manifest.json").is_file():
        raise ValueError(f"Existing incomplete build is preserved: {directory}; inspect it before retrying")
    manifest=json.loads((directory/"build_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("feature_protocol")!="dtm-current-state-19-v3":raise ValueError("wrong feature protocol")
    if (manifest.get("dense_protocol")!="constant-S-sampled-reset-v2"
            or manifest.get("branch_reset")!="fresh-dop853-per-second-v1"
            or manifest.get("sample_interval_sec")!=1 or manifest.get("control_interval_sec")!=50):
        raise ValueError("old/missing BLOCK reset protocol; preserve this build and choose a new build output")
    if manifest.get("linux_builder_sha256")!=sha256(project/"history_mlp/native/build_linux.py"):
        raise ValueError("Linux builder changed; preserve existing build and select a fresh output")
    if manifest.get("builder_sha256")!=sha256(project/"history_mlp/native/build_native.py"):
        raise ValueError("builder changed; preserve existing build and choose a fresh derivative")
    for rel,digest in manifest["original_sha256"].items():
        if sha256(project/"source"/rel)!=digest:raise ValueError("source changed: "+rel)
    for name,digest in manifest["generated_sha256"].items():
        if sha256(directory/"src"/name)!=digest:raise ValueError("generated source changed: "+name)
    for name in ("history_mlp_control.f90","history_mlp_server.f90"):
        if sha256(directory/"src"/name)!=sha256(project/"history_mlp/native"/name):raise ValueError("native driver changed")
    for name,key in (("my_program","executable_sha256"),("brief","brief_sha256")):
        if not (directory/"build"/name).is_file() or key not in manifest:
            raise ValueError(f"Existing incomplete build is preserved: {directory}; missing {name}")
        if sha256(directory/"build"/name)!=manifest[key]:raise ValueError("executable changed")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--spice-root",type=Path,help="read-only Linux NAIF Toolkit source directory")
    parser.add_argument("--check-toolkit",action="store_true",help="check the selected Toolkit without creating or building anything")
    args=parser.parse_args(argv)
    if args.jobs<1:parser.error("jobs must be positive")
    project=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(project))
    if args.check_toolkit:
        print("Linux NAIF Toolkit verified:",resolve_toolkit(project,args.spice_root))
        return
    if not args.execute:parser.error("building requires --execute")
    sys.path.insert(0,str(project))
    from orbit_policy.contracts import ensure_output_path,RAID_NAMESPACE
    from orbit_policy.runtime_paths import configure_runtime_paths
    configure_runtime_paths("native_build")
    directory=ensure_output_path(RAID_NAMESPACE/"build/native50")
    if not directory.exists():
        spice_root=resolve_toolkit(project,args.spice_root)
        print("Using read-only Linux NAIF Toolkit:",spice_root,flush=True)
        subprocess.run([sys.executable,"-B","-m","history_mlp.native.build_linux",
            "--repo",str(ensure_output_path(project/"source")),
            "--spice-root",str(spice_root),
            "--output",str(directory),"--build-type","Release","--jobs",str(args.jobs)],cwd=project,check=True)
    verify_build(directory,project)
    print("Derivative native build verified:",directory)

if __name__=="__main__":main()
