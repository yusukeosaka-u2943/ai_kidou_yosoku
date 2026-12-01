"""Absolute signed-S boundary over the existing, isolated Fortran protocol.

Only native transport is reused from history_mlp. Its multiplier policy, teacher,
datasets and checkpoints are not used. Public states are GCRF [m,m/s], time TCG
seconds from the fixed case epoch; raw density is always kg/m^3.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from history_mlp.native_pool import NativeSession as _ExistingSession
from history_mlp.simulator import patch_namelist, sha256


class NativeSession(_ExistingSession):
    """Reuse the signed server; send S itself for each explicit interval.

Every request restores the supplied six-component state and original epoch.
The server ends integration at t1, so no previous S crosses an update boundary.
One private process/cwd per case protects fixed-name Fortran temporary files.
"""
    def __init__(self, config, case, work, model="DTM2020"):
        from .contracts import ensure_output_path
        ensure_output_path(work)
        for key in ("repo","template","executable","brief_executable","build_manifest"):
            if config.get(key):
                ensure_output_path(config[key])
        candidate = Path(config.get("build_manifest", Path(config["executable"]).resolve().parents[1] / "build_manifest.json"))
        if not candidate.is_file():
            raise ValueError("new feature-protocol build manifest is required")
        build = json.loads(candidate.read_text(encoding="utf-8-sig"))
        if (build.get("feature_protocol") != "dtm-current-state-19-v3"
                or not Path(config["executable"]).is_file()
                or build.get("executable_sha256") != sha256(Path(config["executable"]))):
            raise ValueError("rebuild Fortran for 19 features; manifest/executable identity mismatch")
        self.last_audit = {}
        self.supports_sampled = False
        self.sampled_calls = 0
        self.sampled_points = 0
        super().__init__(config, case, work, model=model)
        if config.get("required_force_flags"):
            from .central_drag import verify_force_flags
            try:
                flags = verify_force_flags((self.sim.work / "input.inp").read_text(encoding="utf-8-sig"),
                                           config["required_force_flags"])
            except Exception:
                self.close()
                raise
            self.manifests[-1]["required_force_flags_verified"] = flags
        self.transport_provenance = {
            "module": "history_mlp.native_pool.NativeSession",
            "protocol": "HISTORY_MLP_RESULT: t state[6] raw_rho effective_rho absolute_S",
            "policy_update": "absolute signed S; no multiplication by previous S",
            "source_sha256": {name: sha256(Path(__file__).parents[1] / name) for name in (
                "history_mlp/native_pool.py", "history_mlp/simulator.py",
                "history_mlp/native/history_mlp_server.f90",
                "history_mlp/native/history_mlp_control.f90")},
        }
        candidate = Path(config.get("build_manifest", Path(config["executable"]).resolve().parents[1] / "build_manifest.json"))
        if candidate.is_file():
            build = json.loads(candidate.read_text(encoding="utf-8-sig"))
            if build.get("feature_protocol") != "dtm-current-state-19-v3":
                self.close()
                raise ValueError("19-feature protocol requires the new Fortran build")
            self.supports_sampled = bool(config.get("sampled_propagation", False)) and build.get("dense_protocol") == "constant-S-sampled-v1"
            self.transport_provenance["build_manifest"] = str(candidate.resolve())
            self.transport_provenance["build_manifest_sha256"] = sha256(candidate)
            # Preserve a copy alongside new results; never rewrite the old build.
            destination = self.sim.work / "reused_build_manifest.json"
            destination.write_bytes(candidate.read_bytes())
        self.manifests[-1]["transport_provenance"] = self.transport_provenance
        self.manifests[-1]["CERES_time_rule"] = "original simulator: start-epoch month held for entire case"
        (self.sim.work / "manifest.json").write_text(json.dumps(self.manifests[-1], indent=2), encoding="utf-8")

    def propagate_sampled(self, t0, t1, state, S):
        """One constant-S integration, every integer-second endpoint in SI.

        Only explicit opt-in with a matching new build permits this protocol.
        S changes must be split by the caller before invoking this method.
        The final audit is evaluated at the actual terminal state. Intermediate
        raw densities are deliberately not fabricated from the final audit.
        """
        from history_mlp.parallel import check_cancelled
        check_cancelled()
        if not self.supports_sampled:
            raise ValueError("sampled propagation requires native.sampled_propagation=true and the new dense-protocol build")
        state = np.asarray(state, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("state must contain six finite SI values")
        if not all(math.isfinite(v) for v in (t0, t1, S)) or not 0 <= t0 < t1 <= self.total_seconds + 1e-8:
            raise ValueError("invalid constant-S interval")
        if any(abs(v - round(v)) > 1e-9 for v in (t0, t1)):
            raise ValueError("sampled propagation requires integer TCG seconds")
        if self.sim is None:
            self._open()
        count = int(round(t1-t0))
        start = time.perf_counter()
        self.calls += 1
        self.sampled_calls += 1
        try:
            request = [t0, t1, S, *(state / 1000.0)]
            self.sim.process.stdin.write("BLOCK " + " ".join(f"{v:.17e}" for v in request) + "\n")
            self.sim.process.stdin.flush()
            samples = []
            for step in range(count):
                row = self.sim._receive("HISTORY_MLP_SAMPLE", 7)
                if not math.isclose(row[0], t0+step+1, rel_tol=0, abs_tol=1e-8):
                    raise RuntimeError("native dense sample time mismatch")
                samples.append(row[1:7] * 1000.0)
            final = self.sim._receive("HISTORY_MLP_RESULT", 10)
            if not math.isclose(final[0], t1, rel_tol=0, abs_tol=1e-8) or final[9] != S:
                raise RuntimeError("native dense endpoint or absolute S mismatch")
            if not np.array_equal(samples[-1], final[1:7] * 1000.0):
                raise RuntimeError("native dense terminal state mismatch")
            if not str(self.model).lower().startswith("nrl"):
                if final[7] <= 0 or not math.isclose(final[8], S*final[7], rel_tol=5e-15, abs_tol=0):
                    raise RuntimeError("native dense density differs from absolute S * raw density")
            self.last_audit = self.sim.last_audit = {
                "t": float(t1), "raw_density": float(final[7]),
                "effective_density": float(final[8]), "applied_S": float(final[9])}
            self.sampled_points += count
            return np.asarray(samples)
        except BaseException:
            self.sim.close()
            self.sim = None
            raise
        finally:
            self.request_seconds += time.perf_counter() - start

    def request(self, t0, t1, state, S):
        if not math.isfinite(S):
            raise ValueError("S must be finite; negative and zero are allowed")
        result, raw = super().request(t0, t1, state, float(S))
        if not str(self.model).lower().startswith("nrl"):
            if not math.isfinite(raw) or raw <= 0:
                raise ValueError("raw DTM density must be positive and finite")
            actual = self.last_audit["effective_density"]
            expected = float(S) * raw
            if not math.isfinite(expected) or not math.isclose(actual, expected, rel_tol=5e-15, abs_tol=0.0):
                raise RuntimeError("Fortran effective density differs from absolute S * raw DTM density")
        return result, raw

    def feature_observation(self, t, state):
        """Use current DTM position and the existing UT1/ITRF/weather conversion."""
        from .space_weather import validate_observation
        if str(self.model).lower().startswith("nrl"):
            raise ValueError("features must be queried at the DTM state")
        state = np.asarray(state, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all() or not 0 <= t <= self.total_seconds:
            raise ValueError("invalid DTM feature state/time")
        if self.sim is None:
            self._open()
        start = time.perf_counter()
        try:
            self.calls += 1
            values = [t, t, 1., *(state/1000.)]
            self.sim.process.stdin.write("FEATURES " + " ".join(f"{v:.17e}" for v in values) + "\n")
            self.sim.process.stdin.flush()
            row = self.sim._receive("HISTORY_MLP_FEATURES", 14)
            observation = validate_observation(row, t)
            observation["state_si"] = state.copy()
            return observation
        except BaseException:
            self.close()
            raise
        finally:
            self.request_seconds += time.perf_counter() - start

    def density(self, t, state):
        if str(self.model).lower().startswith("nrl"):
            raise ValueError("density() is the raw DTM feature and requires a DTM session")
        return self.request(t, t, state, 1.0)[1]


def open_session(config, case, work, model="DTM2020"):
    """Explicit backend selection. A failed scientific run never becomes a mock."""
    backend = config.get("backend", "fortran")
    if backend == "fortran":
        return NativeSession(config["native"], case, work, model=model)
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
