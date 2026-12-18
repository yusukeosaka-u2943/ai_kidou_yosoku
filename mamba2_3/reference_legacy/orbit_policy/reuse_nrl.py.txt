"""Audited reuse of finite, completed teachers after one specific NRL correction.

Artifacts retain their original bytes and generation provenance. New cache
identities describe acceptance by the corrected run, not regeneration. Only
the known undefined DN(1)*0 term may differ between native source inventories.
"""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import os
import threading

import numpy as np

from . import SCHEMA
from .cases import validate_manifest
from .io import fingerprint, load_episode, read_json, sha256, write_json

FIX_ID = "nrlmsis21-defined-mass-density-v1"
NRL_SOURCE = "Effect_Air/nrlmsis2.1/msis_calc.F90"
OLD_SOURCE_SHA256 = "198e65d3e8aa44137086d8ace55ef69bf2351e8095920d972a46a764b6481051"
FIXED_SOURCE_SHA256 = "d2f1d89e0c878e832a50999b2929d5e464cf44c3733f8f37287299f32b5643e9"
_LOCK = threading.Lock()


def native_id(manifest):
    return fingerprint({k: manifest.get(k) for k in (
        "exe_sha256", "input_sha256", "resources", "initial_state_si", "epoch_utc", "transport_provenance")})


def comparable_config(config):
    value = deepcopy(config)
    for key in ("config_path", "output_dir", "reuse_completed_teachers_from", "behavior_policy_id"):
        value.pop(key, None)
    for key in ("executable", "brief_executable", "build_manifest"):
        value["native"].pop(key, None)
    return value


def _build(config):
    exe = Path(config["native"]["executable"])
    path = Path(config["native"].get("build_manifest", exe.resolve().parents[1] / "build_manifest.json"))
    value = read_json(path)
    if sha256(exe) != value.get("executable_sha256"):
        raise ValueError("NRL reuse: native executable differs from its audited build")
    return value


def check_build_pair(old, new):
    def inventory(build):
        values = {}
        try:
            prefix = Path(build["generated_source"]).relative_to(Path(build["original_repository"])).as_posix() + "/"
        except (KeyError, ValueError):
            prefix = None
        # The Windows generator also inventories its private bridge copies.
        # Canonicalize their build-directory prefix, retaining every checksum.
        for name, digest in build["original_sha256"].items():
            if prefix and name.startswith(prefix):
                name = "@generated/" + name[len(prefix):]
            values[name] = digest
        return values
    a, b = inventory(old), inventory(new)
    if (a.get(NRL_SOURCE) != OLD_SOURCE_SHA256 or b.get(NRL_SOURCE) != FIXED_SOURCE_SHA256
            or {k: v for k, v in a.items() if k != NRL_SOURCE}
               != {k: v for k, v in b.items() if k != NRL_SOURCE}):
        raise ValueError("NRL reuse permits only the exact audited mass-density source correction")
    if not any(row.get("id") == FIX_ID and row.get("corrected_source_sha256") == FIXED_SOURCE_SHA256
               for row in new.get("numerical_corrections", [])):
        raise ValueError("corrected native build lacks the NRL correction receipt")
    for key in ("compiler_version", "platform", "build_type", "dense_protocol", "rtol", "atol"):
        if old.get(key) != new.get(key):
            raise ValueError(f"NRL reuse: native {key} changed")
    for name in ("kidoukeisan_tougou.f90", "sub_rt_to_air_rho-v_for_tougou.f90",
                 "history_mlp_server.f90", "history_mlp_control.f90"):
        if old["generated_sha256"].get(name) != new["generated_sha256"].get(name):
            raise ValueError(f"NRL reuse: native driver changed: {name}")


@lru_cache(maxsize=8)
def _context(config_json):
    import json
    config = json.loads(config_json)
    source = Path(config["reuse_completed_teachers_from"])
    if source.resolve() == Path(config["output_dir"]).resolve():
        raise ValueError("NRL reuse requires a separate output directory")
    old = read_json(source / "config.resolved.json")
    if comparable_config(old) != comparable_config(config):
        raise ValueError("NRL reuse: experiment settings changed beyond native/output paths")
    manifest = read_json(source / "cases.json")
    validate_manifest(old, manifest)
    validate_manifest(config, manifest)
    check_build_pair(_build(old), _build(config))
    return source, old, {c["id"]: c for c in manifest["cases"]}


def context(config, case):
    if not config.get("reuse_completed_teachers_from"):
        return None
    import json
    with _LOCK:
        source, old, cases = _context(json.dumps(config, sort_keys=True))
    if cases.get(case["id"]) != case:
        raise ValueError("NRL reuse: case conditions or split changed")
    return source, old


def _compatible_runtime(old, new):
    for key in ("input_sha256", "resources", "initial_state_si", "epoch_utc"):
        if old.get(key) != new.get(key):
            raise ValueError(f"NRL reuse: runtime {key} differs")
    a, b = deepcopy(old.get("transport_provenance", {})), deepcopy(new.get("transport_provenance", {}))
    for value in (a, b):
        value.pop("build_manifest", None)
        value.pop("build_manifest_sha256", None)
    if not a or a != b:
        raise ValueError("NRL reuse: native transport changed")


def _publish(source, destination, expected_sha256):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(destination) != expected_sha256:
            raise ValueError("NRL reuse: existing destination artifact differs")
        return
    # Same filesystem: atomic hardlink publication, no large log duplication.
    # Cross-filesystem: copy to a private temporary file, then publish atomically.
    try:
        os.link(source, destination)
    except OSError:
        import shutil, uuid
        temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            shutil.copyfile(source, temporary)
            if sha256(temporary) != expected_sha256:
                raise ValueError("NRL reuse: copied artifact checksum differs")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def _receipt(source, case, old_identity):
    return dict(correction=FIX_ID, source_run=str(source), case_id=case["id"],
                original_identity=old_identity,
                method="reuse original finite complete arrays and candidate bytes; no numerical regeneration",
                justification="old finite DN(1)*0 contributes zero; correction removes only this undefined self-read")


def adopt_reference(config, case, sim, identity, destination):
    ctx = context(config, case)
    if ctx is None:
        return None
    source, old = ctx
    directory = source / "cases" / case["id"]
    path = directory / "reference.npz"
    if not path.is_file():
        return None
    meta = read_json(directory / "reference_manifest.json")
    origin = meta["manifests"][-1]
    expected = fingerprint(dict(schema=SCHEMA, config=old, case=case, native_id=native_id(origin)))
    if meta["identity"] != expected or meta["sha256"] != sha256(path):
        raise ValueError("NRL reuse: original reference provenance/checksum mismatch")
    _compatible_runtime(origin, sim.manifests[-1])
    with np.load(path, allow_pickle=False) as data:
        states, times = data["states"].copy(), data["times"].copy()
    if (states.shape != (config["duration_sec"]+1, 6) or not np.isfinite(states).all()
            or not np.array_equal(times, np.arange(config["duration_sec"]+1))
            or not np.array_equal(states[0], sim.initial_state)):
        raise ValueError("NRL reuse: reference is incomplete/nonfinite or initial state differs")
    accepted = {**meta, "identity": identity, "native_id": native_id(sim.manifests[-1]),
                "generated_native_id": native_id(origin),
                "identity_scope": "acceptance by corrected run; original generation provenance retained",
                "reuse": _receipt(source, case, meta["identity"])}
    write_json(destination / "reference_manifest.json", accepted)
    _publish(path, destination / "reference.npz", meta["sha256"])
    return states


def adopt_teacher(config, case, sim, identity, destination, algorithm):
    ctx = context(config, case)
    if ctx is None:
        return False
    source, old = ctx
    directory = source / "generations/000" / case["id"]
    path = directory / "episode.npz"
    if not path.is_file():
        return False
    meta = read_json(directory / "manifest.json")
    logs = directory / "candidates.jsonl.gz"
    if (not meta.get("complete") or meta["episode_sha256"] != sha256(path)
            or meta["candidates_sha256"] != sha256(logs)):
        raise ValueError("NRL reuse: original teacher incomplete or checksum differs")
    episode = load_episode(path)
    origin = episode["native_manifests"][-1]
    local = deepcopy(old)
    local["behavior_policy_id"] = None
    expected = fingerprint(dict(schema=SCHEMA, config=local, case=case, generation=0,
        reference_sha256=sha256(source / "cases" / case["id"] / "reference.npz"),
        native_id=native_id(origin), algorithm=algorithm))
    if meta["identity"] != expected or not all(meta["source_sha256"].get(k) == v for k, v in algorithm.items()):
        raise ValueError("NRL reuse: original teacher algorithm/provenance differs")
    _compatible_runtime(origin, sim.manifests[-1])
    duration = config["duration_sec"]
    if (not episode.get("complete") or episode["case_id"] != case["id"] or episode["split"] != case["split"]
            or episode["generation"] != 0
            or not np.array_equal(episode["decision_times"], np.arange(config["warmup_sec"], duration))
            or episode["states"].shape != (duration+1, 6)
            or episode["features"].shape != (duration+1, 19)
            or len(episode["actions"]) != duration-config["warmup_sec"]
            or len(episode["applied_S"]) != duration
            or not all(np.isfinite(episode[k]).all() for k in
                       ("states", "features", "reference", "actions", "applied_S"))):
        raise ValueError("NRL reuse: teacher arrays are partial, nonfinite, or from a different case")
    reference = config["output_dir"]
    with np.load(Path(reference) / "cases" / case["id"] / "reference.npz", allow_pickle=False) as data:
        if not np.array_equal(data["states"], episode["reference"]):
            raise ValueError("NRL reuse: teacher and accepted reference differ")
    _publish(logs, destination / "candidates.jsonl.gz", meta["candidates_sha256"])
    accepted = {**meta, "identity": identity,
                "identity_scope": "acceptance by corrected run; episode retains original native provenance",
                "reuse": _receipt(source, case, meta["identity"])}
    write_json(destination / "manifest.json", accepted)
    # The episode is the commit marker; interrupted copies can safely retry.
    _publish(path, destination / "episode.npz", meta["episode_sha256"])
    print(f"Reused verified finite teacher: {case['id']} generation=0", flush=True)
    return True


def main(argv=None):
    """Verify/adopt successful old cases only; never generate a failed case."""
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    from .config import load_config
    from . import pipeline
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = load_config(args.config)
    if not config.get("reuse_completed_teachers_from"):
        parser.error("configuration needs reuse_completed_teachers_from")
    pipeline.plan(config)
    cases = pipeline._manifest(config)["cases"]
    source = Path(config["reuse_completed_teachers_from"])
    statuses = {r["case_id"]: r for r in read_json(source / "generation_status.json")}
    chosen = [c for c in cases if statuses.get(c["id"], {}).get("status") == "complete"]
    for case in chosen:
        for suffix in (Path("cases") / case["id"] / "reference.npz",
                       Path("generations/000") / case["id"] / "episode.npz"):
            if not (source / suffix).is_file():
                raise ValueError(f"completed source artifact missing: {suffix}")
    with ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(chosen)))) as executor:
        rows = list(executor.map(lambda c: pipeline._generation_case(config, c), chosen))
    pending = [c["id"] for c in cases if c not in chosen]
    report = dict(correction=FIX_ID, source_run=str(source), adopted_cases=len(rows),
                  rows=rows, pending_case_ids=pending,
                  production_training_started=False,
                  note="adoption only; missing/failed source cases were not propagated")
    write_json(Path(config["output_dir"]) / "reuse_status.json", report)
    if any(row["status"] != "complete" for row in rows):
        raise RuntimeError("some legacy artifacts failed verification; see reuse_status.json")
    print(f"Verified/adopted {len(rows)} complete cases; pending: {pending}", flush=True)
    return report


if __name__ == "__main__":
    main()
