"""Persistent native transport; SI GCRF states and TCG seconds are unchanged.

Only staging and lifecycle are managed here. Native requests still restore the
complete caller state and use the original one-second integration protocol.
"""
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
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    """Replace existing scalar fields, preserving physical settings and comments."""
    for name, value in fields.items():
        pattern = re.compile(rf"^(\s*{re.escape(name)}\s*=\s*)(?:'[^']*(?:''[^']*)*'|\"[^\"]*\"|[^!\r\n,]+)", re.M | re.I)
        text, count = pattern.subn(lambda match: match[1] + literal(value), text)
        if count != 1:
            raise ValueError(f"expected one existing namelist field: {name} (found {count})")
    return text


def epoch_from_input(text):
    match = re.search(r"^\s*utc_start\s*=\s*['\"]([^'\"]+)['\"]", text, re.M | re.I)
    if not match:
        raise ValueError("template has no utc_start")
    return match[1]


def canonical_model(model):
    """Fortran compares this NRL model identifier case-sensitively."""
    model = str(model)
    return "nrlmsis2.1" if model.lower() == "nrlmsis2.1" else model


def _link_readonly_resource(source, destination):
    """Link an immutable input; never duplicate large shared data or hardlink it.

    These destinations are native input names only. Generated extraction outputs
    have different, private names. No chmod or write is made to the shared source.
    """
    source, destination = Path(source).resolve(strict=True), Path(destination)
    if not source.is_file():
        raise FileNotFoundError(f"native resource missing: {source}")
    if os.path.lexists(destination):
        raise FileExistsError(f"native resource destination already exists: {destination}")
    # Failure is deliberate: a copy fallback previously exhausted the filesystem.
    destination.symlink_to(source)


def configure_process_stack(minimum_bytes=16*1024*1024):
    """Match the original Windows 16 MiB main-thread stack on POSIX."""
    if os.name != "posix":
        return None
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    if soft != resource.RLIM_INFINITY and soft < minimum_bytes:
        if hard != resource.RLIM_INFINITY and hard < minimum_bytes:
            raise RuntimeError("Fortran needs a 16 MiB stack; raise the shell's stack limit before running")
        resource.setrlimit(resource.RLIMIT_STACK, (minimum_bytes, hard))
    return list(resource.getrlimit(resource.RLIMIT_STACK))


class FortranSimulator:
    """One owned work directory per live process; remove it only after closure.

    Successful sessions retain their small manifest in NativeSession.manifests.
    Failed sessions retain only a bounded tail and manifest in work_root/failure.
    Old data, sources, results, checkpoints and logs are never cleanup targets.
    """
    _OWNER_FILE = ".orbit_native_owner.json"
    _TAIL_LINES = 20
    _TAIL_CHARS = 2048

    def __init__(self, native_config, case, work_root, *, model="DTM2020"):
        from orbit_policy.contracts import ensure_output_path

        self.config, self.case = native_config, case
        self.model = canonical_model(model)
        self.timeout = float(native_config["timeout_sec"])
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("native timeout must be positive and finite")
        self.process = None
        self.calls = 0
        self.manifest = {}
        self._failure = None
        self._close_complete = False
        self._tail = deque(maxlen=self._TAIL_LINES)
        self._lines = queue.Queue()
        self._work_root = ensure_output_path(work_root)
        self._work_root.mkdir(parents=True, exist_ok=True)
        safe_case = re.sub(r"[^A-Za-z0-9_.-]", "_", str(case["id"]))[:64] or "case"
        safe_model = re.sub(r"[^A-Za-z0-9_.-]", "_", self.model)[:32] or "model"
        self._owner_token = uuid.uuid4().hex
        self.work = self._work_root / f"{safe_case}_{safe_model}_{self._owner_token}"
        self.work.mkdir(exist_ok=False)
        self._owned_path = self.work.resolve(strict=True)
        stat = self.work.stat()
        self._owned_inode = (stat.st_dev, stat.st_ino)
        self._owner = {
            "schema": "orbit-native-owned-work-v1", "token": self._owner_token,
            "work": str(self._owned_path), "root": str(self._work_root),
        }
        try:
            (self.work / self._OWNER_FILE).write_text(json.dumps(self._owner), encoding="utf-8")
            self.process_stack = configure_process_stack()
            self._prepare(native_config, case)
            self._start()
            values = self._receive("HISTORY_MLP_READY", 7)
            self.initial_state = values[:6] * 1000.0
            self.total_seconds = float(values[6])
            if self.total_seconds < 0:
                raise RuntimeError("native duration must be nonnegative")
            self._describe()
        except BaseException as error:
            self.close(error=error)
            raise

    def _resource_hash(self, source, name):
        hashes = self.config.get("verified_resource_hashes")
        if hashes is None:
            return sha256(source)
        record = hashes.get(name)
        if not isinstance(record, dict):
            raise ValueError(f"verified resource hash missing: {name}")
        digest = record.get("sha256")
        stat = source.stat()
        identity = [stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev]
        if record.get("stat") != identity:
            raise ValueError(f"verified native resource changed: {name}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"verified resource hash invalid: {name}")
        return digest

    def _prepare(self, native_config, case):
        self._data = Path(native_config["data_dir"]).resolve(strict=True)
        self._executable = Path(native_config["executable"]).resolve(strict=True)
        if not self._executable.is_file():
            raise FileNotFoundError(f"Build native bridge first: {self._executable}")
        text = Path(native_config["template"]).read_text(encoding="utf-8-sig")
        text = patch_namelist(text, case.get("patch", {}))
        # Preserve the source atmosphere's wind choice, force flags and UTC span.
        match = re.search(r"^\s*mojiretsu_air_model\s*=\s*['\"]([^'\"]+)", text, re.M | re.I)
        if not match or ":" not in match[1]:
            raise ValueError("template must specify atmosphere:wind model")
        wind = match[1].split(":", 1)[1]
        text = patch_namelist(text, {
            "mojiretsu_air_model": f"{self.model}:{wind}", "use_dtm_density_scale": True,
            "dtm_density_scale_S": 1.0, "namae_kidou_data": "native_unused.orbit.txt",
            "namae_kasokudo_data": "native_unused.accel.txt",
        })
        if re.search(r"^\s*use_kuukiteikou\s*=\s*\.false\.", text, re.M | re.I):
            raise ValueError("History MLP requires use_kuukiteikou=.true.")
        self.epoch_utc = epoch_from_input(text)
        (self.work / "input.inp").write_text(text, encoding="utf-8")
        self._resource_sources = {}
        resources = [
            "EGM2008_to2190_TideFree_n_le_200.txt", "finals.all.iau2000.txt",
            "fes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txt",
            "msis21.parm", "hwm123114.bin", "dwm07b104i.dat", "gd2qd.dat",
            "DTM_2020_F107_Kp.dat", "SW-All.csv", "extract_sw.py", "extract_albedo.py",
        ]
        for name in resources:
            source = self._data / name
            _link_readonly_resource(source, self.work / name)
            self._resource_sources[name] = source
        # Native extraction outputs stay private; NetCDF inputs remain symlinks.
        for source in sorted(self._data.glob("*.nc")):
            _link_readonly_resource(source, self.work / source.name)
            self._resource_sources[source.name] = source
        (self.work / "data").mkdir()
        for source in sorted((self._data / "data").iterdir()):
            if source.is_file():
                self._resource_sources["data/" + source.name] = source
                if os.name == "posix" and source.name in SPICE_TEXT_NAMES:
                    # Only four small text kernels need the existing LF conversion.
                    export_linux_kernel(source, self.work / "data" / source.name)
                else:
                    _link_readonly_resource(source, self.work / "data" / source.name)

        self._resource_digests = {name: self._resource_hash(source, name)
                                  for name, source in self._resource_sources.items()}

    def _start(self):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("STUDY_", "HISTORY_MLP_"))}
        env.update(HISTORY_MLP_SERVER="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        self.process = subprocess.Popen(
            [str(self._executable), "input.inp"], cwd=self.work, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _describe(self):
        self.manifest = {
            "case_id": self.case["id"], "model": self.model, "epoch_utc": self.epoch_utc,
            "frame": "GCRF", "time_scale": "TCG", "state_units": ["m", "m/s"],
            "executable": str(self._executable), "exe_sha256": sha256(self._executable),
            "input_sha256": sha256(self.work / "input.inp"),
            "data_dir": str(self._data), "work": str(self.work),
            "initial_state_si": self.initial_state.tolist(),
            "resources": dict(self._resource_digests),
            "resource_staging": "input symlinks; no hardlink/copy fallback; small SPICE LF text only",
            "work_retention": "owned private work removed after native process and reader close",
        }
        if self.config.get("collection_resource_identity") is not None:
            self.manifest["collection_resource_identity"] = self.config["collection_resource_identity"]
        if self.process_stack is not None:
            self.manifest["POSIX_stack_limit_bytes"] = self.process_stack
        if os.name == "posix":
            self.manifest["staged_SPICE_text_sha256"] = {
                name: sha256(self.work / "data" / name) for name in SPICE_TEXT_NAMES
                if (self.work / "data" / name).is_file()
            }
        canonical_orbit = json.dumps([self.epoch_utc, self.initial_state.tolist()], separators=(",", ":"))
        self.manifest["orbit_fingerprint"] = hashlib.sha256(canonical_orbit.encode()).hexdigest()
        (self.work / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")

    def _pump(self):
        try:
            for line in self.process.stdout:
                self._tail.append(line.rstrip()[-self._TAIL_CHARS:])
                if line.lstrip().startswith("HISTORY_MLP_"):
                    self._lines.put(line.strip())
        finally:
            self._lines.put(None)

    def _receive(self, prefix, count):
        try:
            line = self._lines.get(timeout=self.timeout)
        except queue.Empty as error:
            raise TimeoutError("native response timed out; bounded failure diagnostics will be retained") from error
        if line is None or not line.startswith(prefix + " "):
            raise RuntimeError(f"native protocol failure ({str(line)[:2048]})\n" + "\n".join(self._tail))
        try:
            tokens = line[len(prefix):].split()
            if len(tokens) != count:
                raise ValueError("wrong token count")
            values = np.array([float(value.replace("D", "E").replace("d", "e")) for value in tokens])
        except ValueError as error:
            raise RuntimeError(f"invalid native response: {line[:2048]}") from error
        if not np.isfinite(values).all():
            raise RuntimeError(f"invalid native response: {line[:2048]}")
        return values

    def _request(self, t0, t1, state, scale):
        state = np.asarray(state, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("state must contain six finite SI values")
        if not all(math.isfinite(value) for value in (t0, t1, scale)) or not 0 <= t0 <= t1 <= self.total_seconds + 1e-8:
            raise ValueError("invalid interval or density scale")
        try:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError("native process is closed")
            # Absolute S and complete explicit state/time; no hidden continuation.
            request = [t0, t1, scale, *(state / 1000.0)]
            self.process.stdin.write(" ".join(f"{value:.17e}" for value in request) + "\n")
            self.process.stdin.flush()
            values = self._receive("HISTORY_MLP_RESULT", 10)
            if not math.isclose(values[0], t1, abs_tol=1e-8, rel_tol=0):
                raise RuntimeError("native endpoint time mismatch")
            if values[9] != scale:
                raise RuntimeError("Fortran applied S mismatch")
        except BaseException as error:
            self.close(error=error)
            raise
        self.calls += 1
        self.last_audit = {
            "t": t1, "raw_density": float(values[7]),
            "effective_density": float(values[8]), "applied_S": float(values[9]),
        }
        return values[1:7] * 1000.0, float(values[7])

    def density(self, t, state):
        _, density = self._request(t, t, state, 1.0)
        if density <= 0:
            raise ValueError("DTM raw density must be positive")
        return density

    def propagate(self, t0, t1, state, scale):
        return self._request(t0, t1, state, scale)[0]

    def _write_failure(self):
        """Persist small diagnostics even when a full native log could not open."""
        if self._failure is None or hasattr(self, "failure_record"):
            return
        try:
            from orbit_policy.contracts import ensure_output_path
            root = ensure_output_path(self._work_root / "failure")
            root.mkdir(parents=True, exist_ok=True)
            destination = root / f"{self._owner_token}.json"
            record = {
                "schema": "orbit-native-failure-v1", "case_id": str(self.case.get("id", ""))[:256],
                "model": self.model, "error": self._failure,
                "tail": list(self._tail), "manifest": self.manifest,
                "private_work": str(self._owned_path), "private_work_retained": False,
            }
            with destination.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2)
            self.failure_record = str(destination)
        except (OSError, ValueError, TypeError) as error:
            # Disk-full/log errors must never prevent heavy owned-work cleanup.
            self.failure_record_error = f"{type(error).__name__}: {str(error)[:1024]}"

    def _cleanup_owned_work(self):
        if not self.work.exists():
            raise RuntimeError("owned native work disappeared before cleanup")
        if self.work.is_symlink() or self.work.resolve(strict=True) != self._owned_path:
            raise RuntimeError("refusing cleanup: native work identity changed")
        if self.work.parent != self._work_root:
            raise RuntimeError("refusing cleanup outside the exact owned work root")
        stat = self.work.stat()
        if (stat.st_dev, stat.st_ino) != self._owned_inode:
            raise RuntimeError("refusing cleanup: native work directory was replaced")
        marker = json.loads((self.work / self._OWNER_FILE).read_text(encoding="utf-8"))
        if marker != self._owner:
            raise RuntimeError("refusing cleanup: native ownership marker mismatch")
        # rmtree unlinks resource symlinks; it does not recurse into shared inputs.
        shutil.rmtree(self.work)

    def close(self, error=None):
        if error is not None:
            self._failure = {"type": type(error).__name__, "message": str(error)[-4096:]}
        if self._close_complete:
            return
        process = self.process
        if process is not None:
            if process.poll() is None:
                try:
                    if process.stdin:
                        process.stdin.close()
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=3)
            if process.poll() is None:
                raise RuntimeError("native process still live; owned work was preserved")
            if hasattr(self, "_reader"):
                self._reader.join(timeout=3)
                if self._reader.is_alive():
                    if process.stdout:
                        process.stdout.close()
                    self._reader.join(timeout=3)
                if self._reader.is_alive():
                    raise RuntimeError("native reader still live; owned work was preserved")
            if process.stdout:
                process.stdout.close()
            self.process = None
        try:
            self._write_failure()
        finally:
            self._cleanup_owned_work()
            self._close_complete = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(error=exc_value)


