"""Local one-second Fortran loss and central-difference output gradient.

There is no differentiation through the collected trajectory, the reference, or
the Fortran solver. Only d(loss)/d(output S) is attached to PyTorch autograd.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import threading
import time
import uuid

import numpy as np
import torch

from .io import write_json
from .contracts import ensure_output_path, native_identity


def position_huber(distance_m, delta_m):
    if not math.isfinite(delta_m) or delta_m <= 0:
        raise ValueError("position_huber_delta_m must be positive, in metres")
    d = np.asarray(distance_m, dtype=np.float64)
    if not np.isfinite(d).all() or np.any(d < 0):
        raise FloatingPointError("nonfinite/negative 3D position distance")
    return np.where(d <= delta_m, 0.5 * d * d, delta_m * (d - 0.5 * delta_m))


def central_difference(evaluate, S, h, delta_m, factors=(0.5, 1., 2.), check=False,
                       rtol=0.2, atol=1e-12):
    """evaluate(S) MUST restore exactly the same current state and time."""
    if not all(math.isfinite(x) for x in (S, h)) or h <= 0:
        raise ValueError("finite S and positive finite-difference h required")
    centre_d = float(evaluate(S))
    centre = float(position_huber(centre_d, delta_m))
    gradients = {}
    for factor in (factors if check else (1.,)):
        step = h * factor
        if S + step == S or S - step == S:
            raise FloatingPointError("finite-difference probes are indistinguishable in float64")
        # Failures propagate, including a failure on just one side. No clipping,
        # one-sided replacement, stale loss reuse, or implicit zero gradient.
        plus = float(position_huber(evaluate(S + step), delta_m))
        minus = float(position_huber(evaluate(S - step), delta_m))
        gradient = (plus - minus) / (2 * step)
        if not math.isfinite(gradient):
            raise FloatingPointError("nonfinite central finite-difference gradient")
        gradients[float(factor)] = gradient
    gradient = gradients[1.]
    stable = all(abs(v - gradient) <= atol + rtol * max(abs(v), abs(gradient))
                 for v in gradients.values())
    diagnostics = dict(S=S, h=h, position_distance_m=centre_d, loss=centre,
                       gradients=gradients, stable=stable, checked=check)
    if check and not stable:
        error = FloatingPointError("finite-difference gradient unstable across h/2, h, 2h")
        error.diagnostics = diagnostics
        raise error
    return centre, gradient, diagnostics


class _AttachFiniteDifference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S, values, gradients):
        ctx.save_for_backward(gradients.to(device=S.device, dtype=S.dtype))
        return values.to(device=S.device)  # actual float64 physical loss

    @staticmethod
    def backward(ctx, grad_output):
        (gradient,) = ctx.saved_tensors
        return grad_output.to(gradient.dtype) * gradient, None, None


def attach_loss(S, values, gradients):
    return _AttachFiniteDifference.apply(S, torch.as_tensor(values, dtype=torch.float64),
                                         torch.as_tensor(gradients, dtype=torch.float64))


class PositionOracle:
    """Bounded, thread-private persistent native sessions (one per worker).

    Batches are grouped by case to avoid opening a process for every sample.
    A worker closes its old case before opening another: at most workers native
    processes. Each request explicitly restores state/time/absolute S.
    """
    def __init__(self, config, work, opener=None):
        from .native import open_session
        self.config, self.settings = config, config["position_loss"]
        self.work = ensure_output_path(work)
        self.opener = open_session if opener is None else opener
        self.executor = ThreadPoolExecutor(max_workers=self.settings["workers"])
        self.local = threading.local()
        self.sessions = []
        self.lock = threading.Lock()
        self.batch_count = self.native_calls = self.process_starts = 0
        self.run_id = uuid.uuid4().hex[:12]
        self.started = time.perf_counter()

    def _session(self, case):
        key = case["id"]
        if getattr(self.local, "key", None) != key:
            previous = getattr(self.local, "session", None)
            if previous is not None:
                previous.close()
                with self.lock:
                    self.sessions.remove(previous)
            session = self.opener(self.config, case, self.work, "DTM2020")
            self.local.key, self.local.session = key, session
            with self.lock:
                self.sessions.append(session)
                self.process_starts += 1
        return self.local.session

    def _group(self, rows, check, training):
        output = []
        for index, context, S in rows:
            sim = self._session(context["case"])
            state = np.asarray(context["state_si"], dtype=np.float64)
            target = np.asarray(context["reference_position_next_m"], dtype=np.float64)
            t = context["t_TCG"]
            if self.config["backend"] == "fortran":
                if context["native_identity"] != native_identity(sim):
                    raise ValueError("native physics/data identity differs from collected training context")
            if state.shape != (6,) or target.shape != (3,) or not np.isfinite(state).all() or not np.isfinite(target).all():
                raise ValueError("invalid local position-loss context")

            def evaluate(scale):
                if not math.isfinite(scale):
                    raise FloatingPointError("nonfinite S; no output clipping")
                bound = self.config["execution"].get("max_abs_scale")
                if bound is not None and abs(scale) > bound:
                    raise ValueError("S or finite-difference probe exceeds explicit safety stop")
                result = np.asarray(sim.propagate(t, t + 1, state.copy(), scale), dtype=np.float64)
                if result.shape != (6,) or not np.isfinite(result).all():
                    raise FloatingPointError("failed/nonfinite native propagation")
                with self.lock:
                    self.native_calls += 1
                return float(np.linalg.norm(result[:3] - target))

            if training:
                value, gradient, audit = central_difference(
                    evaluate, float(S), self.settings["finite_difference_h"],
                    self.settings["position_huber_delta_m"], self.settings["stability_factors"],
                    check, self.settings["stability_rtol"], self.settings["stability_atol"])
            else:
                distance = evaluate(float(S))
                value = float(position_huber(distance, self.settings["position_huber_delta_m"]))
                gradient, audit = 0., dict(position_distance_m=distance)
            output.append((index, value, gradient, audit))
        return output

    def loss(self, predictions, contexts, *, training):
        values = predictions.detach().cpu().double().numpy()
        if values.shape != (len(contexts),) or not np.isfinite(values).all():
            raise FloatingPointError("nonfinite/malformed policy outputs")
        check = training and self.batch_count % self.settings["check_every_batches"] == 0
        groups = {}
        for i, (context, S) in enumerate(zip(contexts, values)):
            groups.setdefault(context["case"]["id"], []).append((i, context, S))
        size = max(1, (len(contexts) + self.settings["workers"] - 1) // self.settings["workers"])
        futures = [self.executor.submit(self._group, rows[start:start+size], check, training)
                   for rows in groups.values() for start in range(0,len(rows),size)]
        rows = []
        try:
            for future in futures:
                rows.extend(future.result())
        except Exception as exc:
            write_json(self.work / "failure.json", dict(error_type=type(exc).__name__, error=str(exc),
                        batch=self.batch_count, diagnostics=getattr(exc, "diagnostics", None)))
            raise
        rows.sort(key=lambda row: row[0])
        if check:
            write_json(self.work / f"stability_{self.run_id}_{self.batch_count:08d}.json",
                       dict(backend=self.config["backend"], samples=[r[3] for r in rows]))
        self.batch_count += 1
        measured = [r[1] for r in rows]
        if training:
            return attach_loss(predictions, measured, [r[2] for r in rows]).mean()
        return torch.tensor(measured, device=predictions.device, dtype=torch.float64).mean()

    def close(self):
        self.executor.shutdown(wait=True)
        for session in self.sessions:
            session.close()
        path = self.work / "performance.json"
        if path.exists():
            if self.batch_count == 0:
                return
            path = self.work / f"performance_{self.run_id}.json"
        write_json(path, dict(backend=self.config["backend"],
                   wall_seconds=time.perf_counter() - self.started, batches=self.batch_count,
                   native_calls=self.native_calls, process_starts=self.process_starts,
                   scope="fixed collected states; local one-second gradient only"))
