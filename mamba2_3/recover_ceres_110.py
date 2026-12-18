"""Offline recovery of verified redundant CERES copies on the 110 machine."""
import argparse
import errno
import os
from pathlib import Path
import stat
import sys
import uuid

NAME = "CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202602.nc"


def signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_nlink)


def same_bytes(source, path):
    with source.open("rb") as original, path.open("rb") as candidate:
        while True:
            left, right = original.read(1024 * 1024), candidate.read(1024 * 1024)
            if left != right:
                return False
            if not left:
                return True


def candidates(collections):
    # Do not follow directory symlinks into a different experiment.
    for folder, dirs, files in os.walk(collections, followlinks=False):
        dirs[:] = [name for name in dirs if not (Path(folder) / name).is_symlink()]
        path = Path(folder) / NAME
        if NAME in files and any(part in ("native_reference", "native_dtm")
                                 for part in path.relative_to(collections).parts[:-1]):
            yield path


def create_link(target, path):
    path.symlink_to(target)


def replace_duplicate(source, path, info, source_info):
    """Prefer atomic replacement; on ENOSPC release only verified duplicate bytes.

    The source remains intact even if link creation fails after releasing a copy.
    The caller has compared all bytes and excluded active calculation processes.
    """
    def unchanged():
        if signature(source.stat()) != signature(source_info):
            raise RuntimeError("Original CERES changed; stopped without further recovery.")
        if signature(path.lstat()) != signature(info):
            raise RuntimeError(f"Candidate changed; retained: {path}")

    unchanged()
    temporary = path.with_name(".ceres_recovery_" + uuid.uuid4().hex)
    target = os.path.relpath(source, path.parent)
    try:
        try:
            create_link(target, temporary)
        except OSError as error:
            if error.errno != errno.ENOSPC:
                raise
            # A completely full disk may be unable to allocate even a symlink.
            # This file contains no unique bytes: a full comparison has succeeded.
            unchanged()
            path.unlink()
            try:
                create_link(target, path)
            except OSError as link_error:
                raise RuntimeError(
                    f"Duplicate bytes released, but link creation FAILED. STOP; "
                    f"original is intact: {source}; missing work link: {path}"
                ) from link_error
        else:
            unchanged()
            os.replace(temporary, path)
    finally:
        if temporary.is_symlink():
            temporary.unlink()


def recover(source, collections, apply=False):
    source_info = source.stat()
    counts = dict(replaced=0, matched=0, mismatch=0, shared=0, symlink=0)
    released = 0
    checked = 0
    for path in candidates(collections):
        checked += 1
        if checked % 5000 == 0:
            print(f"Scanned={checked}; {counts}", flush=True)
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            counts["symlink"] += 1
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        if info.st_nlink != 1 or (info.st_dev, info.st_ino) == (source_info.st_dev, source_info.st_ino):
            counts["shared"] += 1
            continue
        if info.st_size != source_info.st_size or not same_bytes(source, path):
            counts["mismatch"] += 1
            print(f"MISMATCH retained: {path}", flush=True)
            continue
        counts["matched"] += 1
        if apply:
            replace_duplicate(source, path, info, source_info)
            counts["replaced"] += 1
            released += getattr(info, "st_blocks", 0) * 512
            if counts["replaced"] == 1 or counts["replaced"] % 10 == 0:
                print(f"Replaced={counts['replaced']}; released estimate={released / 2**30:.2f} GiB", flush=True)
        elif counts["matched"] % 10 == 0:
            print(f"Verified redundant copies={counts['matched']}", flush=True)
    print(f"DONE {'APPLY' if apply else 'CHECK ONLY'}: {counts}; "
          f"released estimate={released / 2**30:.2f} GiB", flush=True)
    return counts


def active_processes(root):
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
            command = Path(args[0]).name.lower() if args else ""
            if "python" in command or "orbit_policy" in args or command in ("my_program", "brief"):
                found.append((int(proc.name), " ".join(args)))
        except (OSError, RuntimeError):
            continue
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Replace verified independent copies; default is check only")
    args = parser.parse_args()
    if sys.platform != "linux":
        raise RuntimeError("Run this tool on Linux 110, in the stopped mamba2_3 project.")
    root = Path.cwd().resolve()
    collections = root / "runs/production_120s_no_search_v5/collections"
    if root.name != "mamba2_3" or not collections.is_dir():
        raise RuntimeError("Run from ~/ai_kidou_yosoku/mamba2_3; expected collections are missing.")
    if collections.is_symlink() or root not in collections.resolve().parents:
        raise RuntimeError("Unexpected collections path; no changes made.")
    source = (root.parent / "mamba2_2/runtime_data" / NAME).resolve(strict=True)
    if not source.is_file() or source.stat().st_size != 485229420:
        raise RuntimeError("Original CERES size/type differs from the supplied 110 diagnostic; no changes made.")
    active = active_processes(root)
    if active:
        raise RuntimeError(f"Stop/wait for calculation processes first: {active}")
    import fcntl
    # Lock an existing directory: do not allocate a lock file on the full disk.
    descriptor = os.open(collections, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"Source={source}; links={source.stat().st_nlink}; apply={args.apply}", flush=True)
        print("Stop all collect/train/DAgger/evaluation/native runs while this tool is running.", flush=True)
        recover(source, collections, apply=args.apply)
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    main()
