"""Persistent, isolated subprocess adapter. Public states are SI GCRF/TCG."""
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import uuid

import numpy as np
from .spice_text import SPICE_TEXT_NAMES, export_linux_kernel


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def resource_sha256(config, data, name):
    """Use explicit-stage hashes after checking the read-only file's identity."""
    table=config.get("verified_resource_hashes")
    path=Path(data)/name
    if table is None:return sha256(path)
    if name not in table:raise ValueError("resource missing from locked provenance: "+name)
    row=table[name];stat=path.stat()
    if [stat.st_size,stat.st_mtime_ns,stat.st_ino,stat.st_dev]!=row["stat"]:
        raise ValueError("read-only resource changed during stage: "+name)
    return row["sha256"]


def literal(value):
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, str):
        if "\n" in value or "\r" in value:
            raise ValueError("namelist string cannot contain a newline")
        return "'" + value.replace("'", "''") + "'"
    if not math.isfinite(value):
        raise ValueError("namelist numeric value must be finite")
    return str(value) if isinstance(value, int) else f"{float(value):.17e}".replace("e", "d")


def patch_namelist(text, fields):
    """Replace existing scalar fields only, preserving comments and group order."""
    for name, value in fields.items():
        pattern = re.compile(rf"^(\s*{re.escape(name)}\s*=\s*)(?:'[^']*(?:''[^']*)*'|\"[^\"]*\"|[^!\r\n,]+)", re.M | re.I)
        text, count = pattern.subn(lambda m: m[1] + literal(value), text)
        if count != 1:
            raise ValueError(f"expected one existing namelist field: {name} (found {count})")
    return text


def epoch_from_input(text):
    match = re.search(r"^\s*utc_start\s*=\s*['\"]([^'\"]+)['\"]", text, re.M | re.I)
    if not match:
        raise ValueError("template has no utc_start")
    return match[1]


def _link_or_copy(source, dest):
    if dest.exists():
        return
    if not source.is_file():
        raise FileNotFoundError(f"native resource missing: {source}")
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


def configure_process_stack(minimum_bytes=16*1024*1024):
    """Match the original Windows 16 MiB main-thread stack on POSIX."""
    if os.name != "posix":
        return None
    import resource
    soft,hard = resource.getrlimit(resource.RLIMIT_STACK)
    if soft != resource.RLIM_INFINITY and soft < minimum_bytes:
        if hard != resource.RLIM_INFINITY and hard < minimum_bytes:
            raise RuntimeError("Fortran needs a 16 MiB stack; raise the shell's stack limit before running")
        resource.setrlimit(resource.RLIMIT_STACK,(minimum_bytes,hard))
    return list(resource.getrlimit(resource.RLIMIT_STACK))


class FortranSimulator:
    """One private working directory and native process per orbit/model.

    No shell is used. Requests may revisit time for optimization, and always
    supply the complete six-component state. No target information crosses here.
    """
    def __init__(self, native_config, case, work_root, *, model="DTM2020"):
        self.config, self.case = native_config, case
        self.timeout = float(native_config["timeout_sec"])
        self.process = None
        self.calls = 0
        self.process_stack = configure_process_stack()
        self.work = Path(work_root) / f"{case['id']}_{model}_{uuid.uuid4().hex[:10]}"
        self.work.mkdir(parents=True, exist_ok=False)
        data = Path(native_config["data_dir"])
        executable = Path(native_config["executable"])
        if not executable.is_file():
            raise FileNotFoundError(f"Build native bridge first: {executable}")
        text = Path(native_config["template"]).read_text(encoding="utf-8-sig")
        text = patch_namelist(text, case.get("patch", {}))
        # Keep original physical switches, wind selection and UTC interval.
        match = re.search(r"^\s*mojiretsu_air_model\s*=\s*['\"]([^'\"]+)", text, re.M | re.I)
        if not match or ":" not in match[1]:
            raise ValueError("template must specify atmosphere:wind model")
        wind = match[1].split(":", 1)[1]
        text = patch_namelist(text, {
            "mojiretsu_air_model": f"{model}:{wind}", "use_dtm_density_scale": True,
            "dtm_density_scale_S": 1.0, "namae_kidou_data": "native_unused.orbit.txt",
            "namae_kasokudo_data": "native_unused.accel.txt",
        })
        if re.search(r"^\s*use_kuukiteikou\s*=\s*\.false\.", text, re.M | re.I):
            raise ValueError("History MLP requires use_kuukiteikou=.true.")
        self.epoch_utc = epoch_from_input(text)
        (self.work / "input.inp").write_text(text, encoding="utf-8")
        resources = [
            "EGM2008_to2190_TideFree_n_le_200.txt", "finals.all.iau2000.txt",
            "fes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txt",
            "msis21.parm", "hwm123114.bin", "dwm07b104i.dat", "gd2qd.dat",
            "DTM_2020_F107_Kp.dat", "SW-All.csv", "extract_sw.py", "extract_albedo.py",
        ]
        for name in resources:
            _link_or_copy(data / name, self.work / name)
        # Albedo extraction writes its own private file; never hardlink its output.
        for source in data.glob("*.nc"):
            _link_or_copy(source, self.work / source.name)
        (self.work / "data").mkdir()
        for source in (data / "data").iterdir():
            if source.is_file():
                if os.name=="posix" and source.name in SPICE_TEXT_NAMES:
                    # Private LF copy; do not alter or hardlink-convert the source.
                    export_linux_kernel(source,self.work/"data"/source.name)
                else:
                    _link_or_copy(source, self.work / "data" / source.name)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("STUDY_", "HISTORY_MLP_"))}
        env.update(HISTORY_MLP_SERVER="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        self._lines = queue.Queue()
        self._tail = deque(maxlen=20)
        self._log = (self.work / "native.log").open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                [str(executable), "input.inp"], cwd=self.work, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        except BaseException:
            self._log.close()
            raise
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        try:
            values = self._receive("HISTORY_MLP_READY", 7)
            self.initial_state = values[:6] * 1000.0
            self.total_seconds = float(values[6])
            self.manifest = {
                "case_id": case["id"], "model": model, "epoch_utc": self.epoch_utc,
                "frame": "GCRF", "time_scale": "TCG", "state_units": ["m", "m/s"],
                "executable": str(executable), "exe_sha256": sha256(executable),
                "input_sha256": sha256(self.work / "input.inp"),
                "data_dir": str(data.resolve()), "work": str(self.work),
                "initial_state_si": self.initial_state.tolist(),
                "resources": {n: resource_sha256(native_config,data,n) for n in resources},
            }
            if self.process_stack is not None:
                self.manifest["POSIX_stack_limit_bytes"] = self.process_stack
            for source in sorted((data / "data").iterdir()):
                if source.is_file():
                    self.manifest["resources"]["data/" + source.name] = resource_sha256(native_config,data,str(source.relative_to(data)))
            if os.name=="posix":
                self.manifest["staged_SPICE_text_sha256"]={name:sha256(self.work/"data"/name)
                    for name in SPICE_TEXT_NAMES if (self.work/"data"/name).is_file()}
            for source in sorted(data.glob("*.nc")):
                self.manifest["resources"][source.name] = resource_sha256(native_config,data,str(source.relative_to(data)))
            canonical_orbit = json.dumps([self.epoch_utc, self.initial_state.tolist()], separators=(",", ":"))
            self.manifest["orbit_fingerprint"] = hashlib.sha256(canonical_orbit.encode()).hexdigest()
            (self.work / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        except BaseException:
            self.close()
            raise

    def _pump(self):
        try:
            for line in self.process.stdout:
                self._log.write(line)
                self._log.flush()
                self._tail.append(line.rstrip())
                if line.lstrip().startswith("HISTORY_MLP_"):
                    self._lines.put(line.strip())
        finally:
            self._lines.put(None)

    def _receive(self, prefix, count):
        try:
            line = self._lines.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"native timeout; see {self.work / 'native.log'}") from exc
        if line is None or not line.startswith(prefix + " "):
            raise RuntimeError(f"native protocol failure ({line}); see {self.work / 'native.log'}\n" + "\n".join(self._tail))
        try:
            tokens = line[len(prefix):].split()
            if len(tokens) != count:
                raise ValueError("wrong token count")
            values = np.array([float(v.replace("D", "E").replace("d", "e")) for v in tokens])
        except ValueError as exc:
            raise RuntimeError(f"invalid native response: {line}") from exc
        if len(values) != count or not np.isfinite(values).all():
            raise RuntimeError(f"invalid native response: {line}")
        return values

    def _request(self, t0, t1, state, scale):
        state = np.asarray(state, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("state must contain six finite SI values")
        if not all(math.isfinite(v) for v in (t0, t1, scale)) or not 0 <= t0 <= t1 <= self.total_seconds + 1e-8 :
            raise ValueError("invalid interval or density scale")
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("native process is closed")
        request = [t0, t1, scale, *(state / 1000.0)]
        try:
            self.process.stdin.write(" ".join(f"{v:.17e}" for v in request) + "\n")
            self.process.stdin.flush()
            values = self._receive("HISTORY_MLP_RESULT", 10)
            if not math.isclose(values[0], t1, abs_tol=1e-8, rel_tol=0):
                raise RuntimeError("native endpoint time mismatch")
        except BaseException:
            self.close()
            raise
        self.calls += 1
        self.last_audit = {"t": t1, "raw_density": float(values[7]),
                           "effective_density": float(values[8]), "applied_S": float(values[9])}
        if values[9] != scale:
            raise RuntimeError("Fortran applied S mismatch")
        return values[1:7] * 1000.0, float(values[7])

    def density(self, t, state):
        _, rho = self._request(t, t, state, 1.0)
        if rho <= 0:
            raise ValueError("DTM raw density must be positive")
        return rho

    def propagate(self, t0, t1, state, scale):
        return self._request(t0, t1, state, scale)[0]

    def close(self):
        process = self.process
        if process is not None:
            if process.poll() is None:
                try:
                    process.stdin.close()
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=3)
            if hasattr(self, "_reader"):
                self._reader.join(timeout=3)
            if process.stdout:
                process.stdout.close()
            self.process = None
        if hasattr(self, "_log") and not self._log.closed:
            self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
