"""Run orbit_policy with audited, read-only resource symlinks on Linux.

No experiment source/configuration, completed episode, checkpoint or catalog is
rewritten. The override lasts only for this process and its worker threads.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import runpy
import sys
import tempfile
import uuid

EXPECTED = {
    "history_mlp/simulator.py": "262817a5283ce4b3fd1e5d6b0c7558034ddb322519afbe5fbcc0daa029061b8f",
    "history_mlp/native_pool.py": "8b90e6c46b6873743579a6914827083067c365873a41363cfaefc99c52c69509",
    "orbit_policy/collection.py": "1f4835502cba7a2b94c34e64b33f9900f96c903c0c974ccb4fb42a2ce50df01d",
    "orbit_policy/native.py": "814f66e58b61b99bdffef6f9324158fda1fd67c401cf3c55be51355149c8fc3d",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resource_symlink(source, dest):
    """Share immutable resource bytes; never fall back to a physical copy.

    FortranSimulator allocates a fresh UUID directory for every new session.
    Existing mismatched destinations are errors, never silently accepted.
    Private generated input, logs and SPICE text exports do not call this hook.
    """
    source = Path(source).resolve(strict=True)
    dest = Path(dest)
    if not source.is_file():
        raise FileNotFoundError(f"native resource is not a file: {source}")
    if dest.exists() or dest.is_symlink():
        if dest.exists() and os.path.samefile(source, dest):
            return
        raise FileExistsError(f"unexpected resource destination; retained: {dest}")
    try:
        # Use absolute targets: no dependence on the native process cwd.
        dest.symlink_to(source)
    except OSError as error:
        raise OSError(
            error.errno,
            f"resource symlink failed; copying is DISABLED: {source} -> {dest}: {error}",
        ) from error


def verify_sources(root):
    actual = {name: digest(root / name) for name in EXPECTED}
    mismatches = [name for name in EXPECTED if actual[name] != EXPECTED[name]]
    if mismatches:
        raise RuntimeError("Source differs from supplied ZIP; no changes made: "
                           + ", ".join(mismatches))
    return actual


def active_experiment_processes(root):
    """Reject another collect/train/native process in this project directory."""
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            cwd = (proc / "cwd").resolve(strict=True)
            if cwd != root and root not in cwd.parents:
                continue
            args = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if any(a == "orbit_policy" or Path(a).name in
                   ("storage_safe.py", "my_program", "brief") for a in args if a):
                found.append((int(proc.name), " ".join(args)))
        except (OSError, RuntimeError):
            continue
    return found


def probe_links(root):
    with tempfile.TemporaryDirectory(prefix=".storage_link_probe_", dir=root) as folder:
        source, target = Path(folder) / "source", Path(folder) / "target"
        source.write_bytes(b"read-only resource probe\n")
        resource_symlink(source, target)
        resource_symlink(source, target)  # repeated setup is safe
        if not target.is_symlink() or target.read_bytes() != source.read_bytes():
            raise RuntimeError("symlink readback failed")
        if source.stat().st_nlink != 1:
            raise RuntimeError("probe unexpectedly increased hard-link count")


def quarantine_invalid_locks(root):
    """Offline-only: retain unreadable lock bytes at a reversible backup path.

    Caller must hold the recovery lock and exclude active experiment processes.
    Valid lock files remain for the original owner/PID recovery logic.
    No checkpoint, episode or catalog is inspected or changed.
    """
    collections = root / "runs" / "production_120s_no_search_v5" / "collections"
    if not collections.is_dir() or collections.is_symlink():
        raise ValueError("expected real collection directory is missing")
    backup = root / "storage_recovery_logs" / (
        "invalid_locks_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_" + uuid.uuid4().hex[:8])
    records = []
    for path in collections.glob("*/*/*/collection.lock"):
        if path.is_symlink() or root not in path.resolve().parents:
            raise RuntimeError(f"unexpected lock path; no change: {path}")
        if path.parent.parent.name not in ("train", "validation", "test"):
            raise RuntimeError(f"unexpected split path: {path}")
        content = path.read_bytes()
        try:
            json.loads(content.decode("utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            relative = path.relative_to(collections)
            destination = backup / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.read_bytes() != content:
                raise RuntimeError(f"lock changed during inspection: {path}")
            record = dict(original=str(path), backup=str(destination),
                          bytes=len(content), sha256=hashlib.sha256(content).hexdigest(),
                          reason=str(error))
            # Reserve destination; never overwrite an older backup.
            with destination.open("xb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            if destination.read_bytes() != content or path.read_bytes() != content:
                raise RuntimeError(f"backup/source verification failed: {path}")
            # Original lock bytes remain in the verified backup.
            path.unlink()
            records.append(record)
            (backup / "index.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
            print(f"Quarantined invalid lock ({len(content)} bytes): {path}", flush=True)
    print(f"Invalid locks quarantined: {len(records)}; "
          f"backup: {backup if records else 'none needed'}", flush=True)
    return records


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit("Usage: python -B storage_safe.py --check | --repair-locks | collect --config ... --execute")
    if os.name != "posix" or not Path("/proc").is_dir():
        raise RuntimeError("This launcher targets Linux; Windows tests do not validate Fortran.")
    root = Path.cwd().resolve()
    actual = verify_sources(root)
    others = active_experiment_processes(root)
    if others:
        raise RuntimeError(f"Stop/wait for other experiment processes first: {others}")
    import fcntl
    # Lock outside the experiment outputs. OS releases it if this process exits.
    with (root / ".storage_safe.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe_links(root)
        print("Storage check OK: original four source hashes match; symlink readback OK.", flush=True)
        if args == ["--check"]:
            return
        if args == ["--repair-locks"]:
            quarantine_invalid_locks(root)
            return
        if args[0] != "collect" or "--config" not in args or "--execute" not in args:
            raise ValueError("This recovery launcher is restricted to collect --config ... --execute")
        config_arg = Path(args[args.index("--config") + 1]).resolve(strict=True)
        if root not in config_arg.parents:
            raise ValueError("configuration must be inside this project")
        config_bytes_hash = digest(config_arg)
        # No source/config edits and no source-hash spoofing. Record the runtime
        # storage override separately so the provenance change is reviewable.
        log_dir = root / "storage_recovery_logs"
        log_dir.mkdir(exist_ok=True)
        audit = log_dir / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                           + "_" + uuid.uuid4().hex[:8] + ".json")
        record = dict(policy="resource_symlink_no_copy_v1", pid=os.getpid(),
                      root=str(root), arguments=args, source_sha256=actual,
                      launcher=str(Path(__file__).resolve()), launcher_sha256=digest(__file__),
                      config=str(config_arg), config_sha256=config_bytes_hash,
                      status="starting", old_work_directories="retained; new sessions use fresh UUIDs")
        def save_status(status, detail=None):
            record.update(status=status, detail=detail)
            temp = audit.with_suffix(".tmp")
            temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
            os.replace(temp, audit)
        save_status("starting")
        sys.path.insert(0, str(root))
        from history_mlp import simulator
        if Path(simulator.__file__).resolve() != root / "history_mlp" / "simulator.py":
            raise RuntimeError("unexpected simulator import path")
        simulator._link_or_copy = resource_symlink
        sys.argv = ["orbit_policy", *args]
        sys.dont_write_bytecode = True
        print(f"Storage override active; audit: {audit}", flush=True)
        try:
            runpy.run_module("orbit_policy", run_name="__main__", alter_sys=True)
        except SystemExit as error:
            save_status("command_returned" if error.code in (0, None) else "failed", str(error))
            raise
        except BaseException as error:
            save_status("failed", type(error).__name__ + ": " + str(error))
            raise
        else:
            save_status("command_returned")
        finally:
            # Detect concurrent edits; never rewrite or weaken the contracts.
            verify_sources(root)
            if digest(config_arg) != config_bytes_hash:
                raise RuntimeError("configuration changed during collection")


if __name__ == "__main__":
    main()
