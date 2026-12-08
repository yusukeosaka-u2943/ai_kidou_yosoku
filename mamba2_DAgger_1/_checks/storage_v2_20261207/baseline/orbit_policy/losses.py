"""Optional A loss: teacher-S regression with detached prestate-error weights.

This does not differentiate physical position error. The latter only weights
samples, and no Fortran or numerical derivative is called from a batch.
"""
from __future__ import annotations
import math

import torch
from torch.nn import functional as F

A_MODE = "teacher_regression_weighted"


def require_loss_configuration(config):
    loss = config.get("loss", config)
    if not isinstance(loss, dict):
        raise ValueError("loss must be an explicit configuration mapping")
    mode = loss.get("mode", "unresolved")
    if mode == "unresolved":
        raise ValueError("loss.mode is unresolved: training is disabled until the user selects A or B")
    if mode != A_MODE:
        raise ValueError("B has no designed differentiable position surrogate; only explicitly selected A is implemented")
    if loss.get("weighting") != "prestate_position_error_detached":
        raise ValueError("A requires explicit detached prestate position-error weighting")
    for key in ("s_scale", "position_scale_m", "position_weight_power", "position_weight_max"):
        value = loss.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"loss.{key} requires an explicit positive finite choice; proposals are not defaults")
    if loss["position_weight_max"] < 1:
        raise ValueError("loss.position_weight_max must be >=1")
    if loss.get("s_loss") not in ("mse", "huber"):
        raise ValueError("loss.s_loss requires an explicit mse/huber choice")
    if loss["s_loss"] == "huber":
        delta = loss.get("s_huber_delta")
        if isinstance(delta, bool) or not isinstance(delta, (float, int)) or not math.isfinite(delta) or delta <= 0:
            raise ValueError("loss.s_huber_delta must be explicitly positive for normalized S Huber loss")
    for key, default in (("reject_failed_teacher", True), ("allow_budget_limited_teacher", True)):
        if not isinstance(loss.get(key, default), bool):
            raise ValueError(f"loss.{key} must be boolean")
    return loss


def teacher_regression_loss(prediction, teacher_S, prestate_position_error_m, config):
    """Only the teacher residual carries model gradients; weights are detached."""
    config = require_loss_configuration(config)
    target = teacher_S.to(device=prediction.device, dtype=prediction.dtype).detach()
    error = prestate_position_error_m.to(device=prediction.device, dtype=prediction.dtype).detach()
    if prediction.shape != target.shape or error.shape != target.shape:
        raise ValueError("prediction, teacher S and prestate errors must align")
    if (not torch.isfinite(prediction).all() or not torch.isfinite(target).all()
            or not torch.isfinite(error).all() or (error < 0).any()):
        raise ValueError("loss inputs must be finite; prestate distances must be nonnegative")
    residual = (prediction-target)/float(config["s_scale"])
    weight = (1+(error/float(config["position_scale_m"])).pow(float(config["position_weight_power"])))
    weight = weight.clamp(max=float(config["position_weight_max"])).detach()
    element = (residual.square() if config["s_loss"] == "mse" else
               F.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=float(config["s_huber_delta"])))
    return (element*weight).mean()

