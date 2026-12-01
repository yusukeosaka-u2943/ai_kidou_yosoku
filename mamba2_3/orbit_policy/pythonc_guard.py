"""Ensure long-running execution stages run under the `pythonc` sleep-inhibit wrapper."""
import os
from pathlib import Path
import shutil
import sys

DEFAULT_PYTHONC_PATH = "/usr/local/bin/pythonc"


def is_running_under_pythonc() -> bool:
    """Return True if already marked active or launched by systemd-inhibit (`pythonc`)."""
    if os.environ.get("ORBIT_PYTHONC_ACTIVE") == "1":
        return True
    ppid = os.getppid()
    for rel in (f"/proc/{ppid}/comm", f"/proc/{ppid}/cmdline"):
        try:
            raw = Path(rel).read_bytes()
        except OSError:
            continue
        text = raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        if "systemd-inhibit" in text or "sleep-guard-calc" in text:
            return True
    return False


def find_pythonc() -> str | None:
    """Locate the `pythonc` executable on PATH or at /usr/local/bin/pythonc."""
    found = shutil.which("pythonc")
    if found:
        return found
    candidate = Path(DEFAULT_PYTHONC_PATH)
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def ensure_pythonc_for_execution(argv_tail: list[str], *, disabled: bool = False) -> None:
    """Re-exec the current stage through `pythonc` unless already protected or disabled."""
    if disabled:
        return
    if is_running_under_pythonc():
        os.environ["ORBIT_PYTHONC_ACTIVE"] = "1"
        print("[pythonc] systemd-inhibit sleep block active.", file=sys.stderr)
        return

    pythonc_path = find_pythonc()
    if pythonc_path is None:
        print(
            "[pythonc] warning: 'pythonc' command not found; running without sleep inhibition.",
            file=sys.stderr,
        )
        return

    exe_dir = Path(sys.executable).resolve().parent
    venv_python = exe_dir / "python"
    if not venv_python.exists():
        print(
            f"[pythonc] warning: '{venv_python}' not found; 'pythonc' calls 'python' from PATH, "
            "so running current interpreter without re-exec.",
            file=sys.stderr,
        )
        return

    env = os.environ.copy()
    env["ORBIT_PYTHONC_ACTIVE"] = "1"
    env["PATH"] = f"{exe_dir}{os.pathsep}{env.get('PATH', '')}"

    cmd = [pythonc_path]
    if sys.dont_write_bytecode:
        cmd.append("-B")
    cmd.extend(argv_tail)

    print(f"[pythonc] re-launching under {pythonc_path} to prevent sleep...", file=sys.stderr)
    os.execvpe(pythonc_path, cmd, env)
