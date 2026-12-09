"""Mixed position/teacher loss with a detached smooth alpha and target-side PCHIP.

Legacy A helper remains explicitly named for history inspection, not normal training.
"""
from __future__ import annotations
import math

import torch
from torch.nn import functional as F

A_MODE = "teacher_regression_weighted"


def _require_legacy_A_configuration(config):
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
    config = _require_legacy_A_configuration(config)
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



MIXED_MODE = 'mixed_position_teacher_surrogate_v1'


def require_loss_configuration(config):
    loss = config.get('loss', config)
    if not isinstance(loss, dict) or loss.get('mode') != MIXED_MODE:
        raise ValueError('new training requires explicit mixed position/teacher surrogate v1, not legacy weighted A')
    required = dict(s_loss='mse', alpha_formula='e2_over_e2_plus_e0sq_detached',
                    position_loss='interval_mean_squared_distance', position_surrogate='pchip_search_response_v1',
                    surrogate_out_of_support='error', response_schema='position-mse-pchip-v1')
    for key, value in required.items():
        if loss.get(key) != value:
            raise ValueError('incompatible mixed loss contract: '+key)
    for key in ['s_scale', 'position_scale_m', 'alpha_e0_m']:
        value = loss.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('mixed loss requires explicit finite positive '+key)
    if loss['alpha_e0_m'] != 1000.:
        raise ValueError('user alpha midpoint is exactly1000m')
    for key in ['reject_failed_teacher', 'allow_budget_limited_teacher']:
        if not isinstance(loss.get(key), bool):
            raise ValueError('mixed loss requires boolean '+key)
    return loss


def mixed_alpha(prestate_position_error_m, e0_m=1000.):
    """Overflow-safe e²/(e²+e0²); all pre-output weighting is detached."""
    if not math.isfinite(float(e0_m)) or e0_m <= 0:
        raise ValueError('positive finite alpha midpoint required')
    error = prestate_position_error_m.detach().to(dtype=torch.float64)
    if not torch.isfinite(error).all() or (error < 0).any():
        raise ValueError('prestate error must be finite nonnegative meters')
    # Smaller/larger ratio is bounded by1, avoiding overflow at large errors.
    small = error <= e0_m
    ratio = torch.where(small, error/e0_m, e0_m/torch.where(error > 0, error, torch.ones_like(error)))
    square = ratio.square()
    return torch.where(small, square/(1+square), 1/(1+square)).detach()


def mixed_position_teacher_loss(prediction, teacher_S, prestate_position_error_m, batch, config):
    """Weighted normalized MSEs; position gradients use observed PCHIP only.

    No Fortran calls, S±h or numerical gradient approximation occurs here.
    At alpha==0 the position term is exactly inactive and is not interpolated.
    Otherwise unsupported S/gaps cause an explicit failure, never clipping or
    substituting the old S=1 error. The physical approximation is target-side.
    """
    from .position_response import pchip_position_mse, RESPONSE_KEYS
    loss = require_loss_configuration(config)
    if prediction.ndim != 1 or not prediction.numel():
        raise ValueError('mixed loss requires a nonempty one-dimensional batch')
    target = teacher_S.to(device=prediction.device, dtype=torch.float64).detach()
    error = prestate_position_error_m.to(device=prediction.device, dtype=torch.float64).detach()
    if target.shape != prediction.shape or error.shape != prediction.shape:
        raise ValueError('S targets and prestate errors must align with prediction')
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError('prediction/teacher S must be finite; missing labels are not fabricated')
    alpha = mixed_alpha(error, float(loss['alpha_e0_m']))
    ls = ((prediction.to(dtype=torch.float64)-target)/float(loss['s_scale'])).square()
    active = alpha > 0
    lp = torch.zeros_like(ls)
    if active.any():
        subset = {key: batch[key][active.to(device=batch[key].device)] for key in RESPONSE_KEYS}
        value = pchip_position_mse(prediction[active], subset)/float(loss['position_scale_m'])**2
        lp = lp.index_copy(0, torch.nonzero(active, as_tuple=False).flatten(), value)
    result = alpha*lp+(1-alpha)*ls
    if not torch.isfinite(result).all():
        raise FloatingPointError('mixed loss nonfinite; no clipping/fallback applied')
    return result.mean()
