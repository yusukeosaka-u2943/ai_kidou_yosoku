"""110: verified CERES recovery followed by all remaining experiment stages."""
import argparse
import datetime
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import uuid

import recover_ceres_110 as recovery
import storage_safe as storage

TOOL_DIR = Path(__file__).resolve().parent
SCHEMA = "orbit-policy-120s-no-search-v5"
STAGES = (("collect", None), ("train", 0), ("dagger", 1),
          ("evaluate", 1), ("verify", None))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verify_sources(root):
    expected = read_json(TOOL_DIR / "audited_sources_110.json")
    actual = {name: storage.digest(root / name) for name in expected}
    changed = [name for name in expected if expected[name] != actual[name]]
    if changed:
        raise RuntimeError("110 sources/config changed since review; stopped: " + ", ".join(changed))
    storage.verify_sources(root)
    return actual


def require_free_space(root):
    available = shutil.disk_usage(root).free
    print(f"Available storage: {available / 2**30:.2f} GiB", flush=True)
    if available < 1024**3:
        raise RuntimeError("Less than 1 GiB is available; no next stage will start.")


def write_audit(path, record):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def validate_stage(stage, generation, run_root, counts):
    """A zero exit alone is insufficient: evaluate can return failed cases."""
    total = sum(counts.values())

    def collected(gen, expected):
        status = read_json(run_root / f"collection_{gen:03d}_status.json")
        if (status.get("schema") != SCHEMA or status.get("generation") != gen
                or status.get("failed") != 0 or status.get("complete") != expected):
            raise RuntimeError(f"Collection generation {gen} is incomplete: {status}")

    def trained(gen):
        summary = read_json(run_root / "models" / f"{gen:03d}" / "training_summary.json")
        if summary.get("schema") != SCHEMA or summary.get("generation") != gen:
            raise RuntimeError(f"Training generation {gen} summary is invalid.")

    if stage == "collect":
        collected(0, total)
    elif stage == "train":
        trained(generation)
    elif stage == "dagger":
        collected(generation, counts["train"])
        trained(generation)  # The original dagger stage already retrains.
    elif stage == "evaluate":
        summary = read_json(run_root / "evaluation" / f"{generation:03d}" / "summary.json")
        if (summary.get("schema") != SCHEMA or summary.get("generation") != generation
                or summary.get("failed_cases") != 0 or summary.get("complete_cases") != total):
            raise RuntimeError(f"Evaluation is incomplete or has failures: {summary}")
    elif stage == "verify":
        report = read_json(run_root / "saved_results_verification.json")
        if (report.get("schema") != SCHEMA or report.get("verified") is not True
                or report.get("episode_count") != total + counts["train"]
                or report.get("evaluated_trajectory_count") != 2 * total
                or report.get("initial_complete_counts") != counts):
            raise RuntimeError(f"Saved-result verification/counts are incomplete: {report}")
    else:
        raise ValueError(f"Unknown stage: {stage}")


def child_command(stage, generation):
    command = [sys.executable, "-B", str(Path(__file__).resolve()),
               "--execute", "--stage", stage]
    if generation is not None:
        command.extend(["--generation", str(generation)])
    return command


def run_stages(root, run_root, counts, audit, record, *, runner=None, guard=None):
    if runner is None:
        def runner(stage, generation):
            subprocess.run(child_command(stage, generation), cwd=root, check=True)
    if guard is None:
        def guard():
            verify_sources(root)
            require_free_space(root)

    for stage, generation in STAGES:
        row = dict(stage=stage, generation=generation, status="running", started=now())
        record["stages"].append(row)
        record.update(status="running", current_stage=stage)
        try:
            guard()
            write_audit(audit, record)
            print(f"\n=== START {stage} generation={generation} ===", flush=True)
            runner(stage, generation)
            guard()
            validate_stage(stage, generation, run_root, counts)
        except BaseException as error:
            row.update(status="failed", ended=now(), error=repr(error))
            record.update(status="failed", ended=now())
            try:
                write_audit(audit, record)
            except OSError as audit_error:
                print(f"Could not update audit: {audit_error}", file=sys.stderr)
            raise
        row.update(status="complete", ended=now())
        write_audit(audit, record)
        print(f"=== COMPLETE {stage} ===", flush=True)
    record.update(status="complete", current_stage=None, ended=now())
    write_audit(audit, record)
    print(f"\nALL STAGES COMPLETED. Audit: {audit}", flush=True)


def run_child(root, stage, generation):
    verify_sources(root)
    if stage == "environment":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in the current virtual environment.")
        from mamba_ssm.modules.mamba2 import Mamba2
        print(f"Python: {sys.executable}; PyTorch: {torch.__version__}; CUDA/Mamba-2: OK", flush=True)
        return
    # All native sessions in collection, loss calculation, DAgger and evaluation
    # are opened by threads in this interpreter in the reviewed 110 sources.
    from history_mlp import simulator
    if Path(simulator.__file__).resolve() != root / "history_mlp/simulator.py":
        raise RuntimeError("Unexpected simulator import; no native job started.")
    simulator._link_or_copy = storage.resource_symlink
    if stage == "verify":
        module = "orbit_policy.verify_saved"
        arguments = [str(root / "runs/production_120s_no_search_v5")]
    else:
        module = "orbit_policy"
        arguments = [stage, "--config", str(root / "configs/production_120s_no_search.json"), "--execute"]
        if generation is not None:
            arguments.extend(["--generation", str(generation)])
    sys.argv = [module, *arguments]
    print("Shared resources: symlinks only; copy fallback DISABLED.", flush=True)
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        verify_sources(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--stage", choices=[s[0] for s in STAGES] + ["environment"], help=argparse.SUPPRESS)
    parser.add_argument("--generation", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if sys.platform != "linux" or sys.prefix == sys.base_prefix:
        raise RuntimeError("Run on Linux 110 with the original virtual environment activated.")
    if os.environ.get("ORBIT_PYTHONC_ACTIVE") != "1":
        raise RuntimeError("Use bash run_all_110.sh so the full run stays under pythonc.")
    root = Path.cwd().resolve()
    if root.name != "mamba2_3":
        raise RuntimeError("Working directory must be the 110 mamba2_3 project.")
    sys.path.insert(0, str(root))
    if args.stage is not None:
        run_child(root, args.stage, args.generation)
        return
    actual = verify_sources(root)
    config_path = root / "configs/production_120s_no_search.json"
    config = read_json(config_path)
    run_root = (config_path.parent / config["output_dir"]).resolve()
    if run_root != root / "runs/production_120s_no_search_v5":
        raise RuntimeError("Unexpected output directory; existing run retained.")
    if config["dagger"]["rounds"] != 1 or not config["evaluation"]["include_training"]:
        raise RuntimeError("This reviewed workflow expects one DAgger round and all-split evaluation.")
    collections = run_root / "collections"
    if not collections.is_dir() or collections.is_symlink() or root not in collections.resolve().parents:
        raise RuntimeError("Unexpected collections path; no recovery started.")
    source = (root.parent / "mamba2_2/runtime_data" / recovery.NAME).resolve(strict=True)
    if not source.is_file() or source.stat().st_size != 485229420:
        raise RuntimeError("Original CERES differs from the 110 diagnostic; retained.")
    others = recovery.active_processes(root)
    if others:
        raise RuntimeError(f"Stop/wait for existing calculation processes first: {others}")
    import fcntl
    descriptor = os.open(collections, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Use a separate process: do not keep a parent CUDA context during training.
        subprocess.run(child_command("environment", None), cwd=root, check=True)
        print("=== RECOVER VERIFIED CERES COPIES ===", flush=True)
        recovered = recovery.recover(source, collections, apply=True)
        require_free_space(root)
        verify_sources(root)
        storage.probe_links(root)
        print("=== BACK UP INVALID JSON LOCKS ===", flush=True)
        repaired = storage.quarantine_invalid_locks(root)
        log_dir = root / "storage_recovery_logs"
        log_dir.mkdir(exist_ok=True)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        audit = log_dir / ("all_110_" + stamp + "_" + uuid.uuid4().hex[:8] + ".json")
        tool_hashes = {p.name: storage.digest(p) for p in TOOL_DIR.iterdir()
                       if p.is_file() and p.suffix in (".py", ".json", ".sh")}
        record = dict(schema="110-storage-safe-full-run-v1", started=now(), status="starting",
                      root=str(root), config=str(config_path), source_sha256=actual,
                      tool_sha256=tool_hashes, recovery=recovered, invalid_lock_backups=repaired,
                      storage_override="resource_symlink_no_copy_v1", stages=[])
        write_audit(audit, record)
        run_stages(root, run_root, config["random"]["split_counts"], audit, record)
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    main()
