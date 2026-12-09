"""Signed absolute-S boundary over the unchanged explicit native protocol.

Public states are GCRF [m,m/s] and TCG seconds from the fixed case epoch.
Fifty-second BLOCK requests retain the existing per-second solver restarts; IPC is batched.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from history_mlp.native_pool import NativeSession as _ExistingSession
from history_mlp.simulator import canonical_model, patch_namelist, sha256


def _checked_interval(sim, t0, t1, state, S):
    state = np.array(state, dtype=float, copy=True)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("state must contain six finite SI values")
    if not all(math.isfinite(value) for value in (t0, t1, S)):
        raise ValueError("time and signed absolute S must be finite")
    if not 0 <= t0 <= t1 <= sim.total_seconds + 1e-8:
        raise ValueError("interval is outside the native TCG duration")
    return state


def propagate_interval(sim, t0, t1, state, S, sample_interval_sec=1):
    """Return t0+1,...,t1 states, holding the exact same signed absolute S.

    Each one-second request supplies a private full state and explicit time.
    Repeating a candidate always starts with the caller's original state/time.
    The caller's state is never overwritten, including after a failed candidate.
    The v3 sampled protocol is mandatory. Unsupported native builds fail;
    there is no fallback to fifty separate Python/Fortran requests.
    """
    if isinstance(sample_interval_sec, bool) or sample_interval_sec != 1:
        raise ValueError("dense interval sampling is exactly one TCG second")
    current = _checked_interval(sim, t0, t1, state, S)
    if any(abs(value - round(value)) > 1e-9 for value in (t0, t1)):
        raise ValueError("interval endpoints must be integer TCG seconds")
    first, last = int(round(t0)), int(round(t1))
    count = last - first
    if not count:
        return np.empty((0, 6), dtype=float)
    absolute_S = float(S)
    if not getattr(sim, "supports_sampled", False):
        raise RuntimeError("v3 requires verified fifty-second BLOCK propagation; no per-second IPC fallback")
    if count != 50:
        raise ValueError("v3 BLOCK propagation requires exactly fifty TCG seconds")
    result = np.asarray(sim.propagate_sampled(first, last, current.copy(), absolute_S), dtype=float)
    if result.shape != (count, 6) or not np.isfinite(result).all():
        raise RuntimeError("native sampled interval returned invalid states")
    return result.copy()


class NativeSession(_ExistingSession):
    """Every native request restores complete input state/time and absolute S."""

    def __init__(self, config, case, work, model="DTM2020"):
        executable = Path(config["executable"])
        candidate = Path(config.get("build_manifest", executable.resolve().parents[1] / "build_manifest.json"))
        if not candidate.is_file():
            raise ValueError("the existing 19-feature build manifest is required")
        build = json.loads(candidate.read_text(encoding="utf-8-sig"))
        if (build.get("feature_protocol") != "dtm-current-state-19-v3"
                or not executable.is_file()
                or build.get("executable_sha256") != sha256(executable)):
            raise ValueError("native 19-feature manifest/executable identity mismatch")
        requested_sampled = config.get("sampled_propagation", True)
        if not isinstance(requested_sampled, bool):
            raise ValueError("native.sampled_propagation must be an explicit boolean")
        if not requested_sampled:
            raise ValueError("v3 requires sampled_propagation=True; per-second IPC is not a compatible mode")
        if (build.get("dense_protocol") != "constant-S-sampled-reset-v2"
                or build.get("branch_reset") != "fresh-dop853-per-second-v1"
                or build.get("sample_interval_sec") != 1
                or build.get("control_interval_sec") != 50):
            raise ValueError("v3 requires a fresh matching BLOCK/reset protocol build")
        server = Path(__file__).parents[1]/"history_mlp/native/history_mlp_server.f90"
        if build.get("generated_sha256", {}).get(server.name) != sha256(server):
            raise ValueError("native BLOCK server source/build provenance mismatch")
        self.last_audit = {}
        self.supports_sampled = requested_sampled
        self.sampled_calls = 0
        self.sampled_points = 0
        self._build_manifest_path = candidate.resolve()
        self._build_manifest_bytes = candidate.read_bytes()
        self.transport_provenance = {
            "module": "history_mlp.native_pool.NativeSession",
            "protocol": "HISTORY_MLP_RESULT: t state[6] raw_rho effective_rho absolute_S",
            "feature_protocol": "dtm-current-state-19-v3",
            "policy_update": "absolute signed S; no multiplication by previous S",
            "interval_protocol": "constant-S-sampled-reset-v2",
            "branch_reset": "fresh-dop853-per-second-v1",
            "runtime_handshake": "HISTORY_MLP_BLOCK_READY 2 1 50",
            "source_sha256": {name: sha256(Path(__file__).parents[1] / name) for name in (
                "history_mlp/native_pool.py", "history_mlp/simulator.py",
                "history_mlp/native/history_mlp_server.f90",
                "history_mlp/native/history_mlp_control.f90")},
            "build_manifest": str(self._build_manifest_path),
            "build_manifest_sha256": sha256(candidate),
        }
        # Missing/changed transport sources fail before opening any process.
        super().__init__(config, case, work, model=canonical_model(model))

    def _open(self):
        super()._open()
        try:
            capability = self.sim._receive("HISTORY_MLP_BLOCK_READY", 3)
            if not np.array_equal(capability, np.array([2., 1., 50.])):
                raise RuntimeError("Fortran runtime BLOCK capability differs from verified manifest")
            config = self.args[0]
            if config.get("required_force_flags"):
                from .central_drag import verify_force_flags
                self.manifests[-1]["required_force_flags_verified"] = verify_force_flags(
                    (self.sim.work / "input.inp").read_text(encoding="utf-8-sig"),
                    config["required_force_flags"])
            self.manifests[-1]["transport_provenance"] = self.transport_provenance
            self.manifests[-1]["CERES_time_rule"] = "original simulator: start-epoch month held for entire case"
            (self.sim.work / "reused_build_manifest.json").write_bytes(self._build_manifest_bytes)
            (self.sim.work / "manifest.json").write_text(json.dumps(self.manifests[-1], indent=2), encoding="utf-8")
            # Identity is stable across restarts; do not grow RAM with sessions.
            self.manifests[:] = self.manifests[-1:]
        except BaseException as error:
            self.close(error=error)
            raise

    def close(self, error=None):
        if self.sim is not None:
            self.sim.close(error=error)
            self.sim = None

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(error=exc_value)

    def propagate_sampled(self, t0, t1, state, S):
        """Optional existing protocol; never silently select another solver."""
        from history_mlp.parallel import check_cancelled
        check_cancelled()
        if not self.supports_sampled:
            raise ValueError("sampled propagation requires explicit opt-in and the matching build")
        state = _checked_interval(self, t0, t1, state, S)
        if t1-t0 != 50 or any(abs(value - round(value)) > 1e-9 for value in (t0, t1)):
            raise ValueError("sampled propagation requires exactly fifty integer TCG seconds")
        if self.sim is None:
            self._open()
        count = int(round(t1 - t0))
        start = time.perf_counter()
        self.calls += 1
        self.sampled_calls += 1
        try:
            request = [t0, t1, S, *(state / 1000.0)]
            self.sim.process.stdin.write("BLOCK " + " ".join(f"{value:.17e}" for value in request) + "\n")
            self.sim.process.stdin.flush()
            samples = []
            for step in range(count):
                row = self.sim._receive("HISTORY_MLP_SAMPLE", 7)
                if not math.isclose(row[0], t0 + step + 1, rel_tol=0, abs_tol=1e-8):
                    raise RuntimeError("native dense sample time mismatch")
                samples.append(row[1:7] * 1000.0)
            final = self.sim._receive("HISTORY_MLP_RESULT", 10)
            if not math.isclose(final[0], t1, rel_tol=0, abs_tol=1e-8) or final[9] != S:
                raise RuntimeError("native dense endpoint or absolute S mismatch")
            if not np.array_equal(samples[-1], final[1:7] * 1000.0):
                raise RuntimeError("native dense terminal state mismatch")
            if not str(self.model).lower().startswith("nrl"):
                if final[7] <= 0 or not math.isclose(final[8], S * final[7], rel_tol=5e-15, abs_tol=0):
                    raise RuntimeError("native dense density differs from absolute S * raw density")
            self.last_audit = self.sim.last_audit = {
                "t": float(t1), "raw_density": float(final[7]),
                "effective_density": float(final[8]), "applied_S": float(final[9])}
            self.sampled_points += count
            self.last_interval_audit = {
                "protocol": "constant-S-sampled-reset-v2", "python_requests": 1,
                "t0_TCG": float(t0), "t1_TCG": float(t1), "samples": count,
                "held_absolute_S": float(S), "branch_reset": "fresh-dop853-per-second-v1"}
            return np.asarray(samples)
        except BaseException as error:
            self.close(error=error)
            raise
        finally:
            self.request_seconds += time.perf_counter() - start

    def request(self, t0, t1, state, S):
        state = _checked_interval(self, t0, t1, state, S)
        if t1 != t0:
            raise ValueError("positive intervals require the verified BLOCK method, not per-second IPC")
        try:
            result, raw = super().request(t0, t1, state, float(S))
            if not str(self.model).lower().startswith("nrl"):
                if not math.isfinite(raw) or raw <= 0:
                    raise ValueError("raw DTM density must be positive and finite")
                actual = self.last_audit["effective_density"]
                expected = float(S) * raw
                if not math.isfinite(expected) or not math.isclose(actual, expected, rel_tol=5e-15, abs_tol=0.0):
                    raise RuntimeError("Fortran effective density differs from absolute S * raw DTM density")
            return result, raw
        except BaseException as error:
            self.close(error=error)
            raise

    def feature_observation(self, t, state):
        """Current DTM state, preserving existing UT1/ITRF/weather conversion."""
        from .space_weather import validate_observation
        if str(self.model).lower().startswith("nrl"):
            raise ValueError("features must be queried at the DTM state")
        state = _checked_interval(self, t, t, state, 1.0)
        if self.sim is None:
            self._open()
        start = time.perf_counter()
        try:
            self.calls += 1
            values = [t, t, 1.0, *(state / 1000.0)]
            self.sim.process.stdin.write("FEATURES " + " ".join(f"{value:.17e}" for value in values) + "\n")
            self.sim.process.stdin.flush()
            row = self.sim._receive("HISTORY_MLP_FEATURES", 14)
            observation = validate_observation(row, t)
            observation["state_si"] = state.copy()
            return observation
        except BaseException as error:
            self.close(error=error)
            raise
        finally:
            self.request_seconds += time.perf_counter() - start

    def density(self, t, state):
        if str(self.model).lower().startswith("nrl"):
            raise ValueError("density() requires the raw DTM session")
        return self.request(t, t, state, 1.0)[1]


def open_session(config, case, work, model="DTM2020"):
    """Explicit backend only; scientific failures are never replaced by mocks."""
    from .contracts import ensure_output_path
    work = ensure_output_path(work)
    model = canonical_model(model)
    backend = config.get("backend", "fortran")
    if backend == "fortran":
        native = dict(config["native"])
        # Parent prepares these once per explicit stage, before opening sessions.
        for key in ("verified_resource_hashes", "collection_resource_identity"):
            if key in config:
                native[key] = config[key]
        return NativeSession(native, case, work, model=model)
    if backend == "mock":
        if not config.get("smoke_test", False):
            raise ValueError("mock backend requires explicit smoke_test=true")
        from .mock_native import MockSession
        return MockSession(config, case, work, model=model)
    raise ValueError(f"unknown native backend: {backend}")


def protected_snapshot(config):
    """Hash reused source/data/input/exe and existing original build outputs.

    Used before and after native verification. Old experiment trees are read-only
    dependencies, and new work is confined to the caller's fresh work root.
    """
    native = config.get("native", config)
    repo, data = Path(native["repo"]), Path(native["data_dir"])
    paths = {Path(native["executable"]), Path(native["template"])}
    manifest_path = Path(native.get("build_manifest", Path(native["executable"]).resolve().parents[1] / "build_manifest.json"))
    if manifest_path.is_file():
        paths.add(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        origin = Path(manifest.get("original_repository", repo))
        paths.update(origin / name for name in manifest.get("original_sha256", {}))
        generated = Path(manifest.get("generated_source", manifest_path.parent / "src"))
        paths.update(generated / name for name in manifest.get("generated_sha256", {}))
    paths.update(path for path in data.iterdir() if path.is_file() and
                 (path.suffix.lower() in (".inp", ".exe", ".nc", ".parm", ".bin", ".dat", ".csv", ".py")
                  or path.name.startswith("out_")))
    paths.update(path for path in (data / "data").glob("*") if path.is_file())
    root = Path(__file__).parents[1]
    for name in ("model_a", "history_mlp", "s_policy"):
        for pattern in ("*.py", "native/*.py", "native/*.f90", "configs/*.json"):
            paths.update((root / name).glob(pattern))
    return {str(path.resolve()): sha256(path) for path in sorted(paths) if path.is_file()}

