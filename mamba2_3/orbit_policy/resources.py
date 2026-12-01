"""Explicit-stage read-only provenance; never invoked by import/config inspection."""
from copy import deepcopy
from pathlib import Path
from . import SCHEMA
from .contracts import ensure_output_path
from .io import fingerprint, read_json, sha256, write_json


def prepare_resources(config):
    c=deepcopy(config)
    if c["backend"]!="fortran":
        c["collection_resource_identity"]=fingerprint({"schema":SCHEMA,"backend":c["backend"]})
        return c
    n=c["native"]; data=Path(n["data_dir"]).resolve()
    root=Path(__file__).resolve().parents[1]
    resources={}
    for path in sorted(data.rglob("*")):
        if path.is_file():
            stat=path.stat()
            resources[str(path.relative_to(data))]={"sha256":sha256(path),
                "stat":[stat.st_size,stat.st_mtime_ns,stat.st_ino,stat.st_dev]}
    if not resources:raise FileNotFoundError("read-only runtime data are missing")
    files={}
    for key in ("template","executable","brief_executable","build_manifest"):
        path=ensure_output_path(n[key]);files[key]=sha256(path)
    transport={rel:sha256(root/rel) for rel in (
        "history_mlp/simulator.py","history_mlp/native_pool.py",
        "history_mlp/native/history_mlp_control.f90","history_mlp/native/history_mlp_server.f90",
        "orbit_policy/space_weather.py")}
    identity=fingerprint({"schema":SCHEMA,"files":files,"transport":transport,
        "resources":{k:v["sha256"] for k,v in resources.items()}})
    lock=ensure_output_path(Path(c["output_dir"])/"native_resources.json")
    if lock.exists():
        if read_json(lock).get("identity")!=identity:
            raise ValueError("native/data provenance changed; preserve this run and use a new output")
    else:write_json(lock,{"schema":SCHEMA,"identity":identity,"files":files,"transport":transport,
                          "resources":{k:v["sha256"] for k,v in resources.items()}})
    c["collection_resource_identity"]=identity
    n["verified_resource_hashes"]=resources
    return c
