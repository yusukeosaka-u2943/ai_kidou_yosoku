"""Train-only scalar position-MSE response and differentiable PCHIP.

The knots are outputs of the same-state Fortran teacher trials, not policy
features. Interpolation is an approximation to the 50-point physical objective;
its Torch derivative is NOT an exact derivative of Fortran. No extrapolation,
policy clipping, finite difference, simulator call or surrogate neural net.
PCHIP rules: https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html
This module has no SciPy dependency.
"""
from __future__ import annotations
import math
import numpy as np
import torch

RESPONSE_SCHEMA = 'position-mse-pchip-v1'
RESPONSE_KEYS = ('position_response_S', 'position_response_J_m2',
                 'position_response_count', 'position_response_interval_valid')


class PositionResponseError(ValueError):
    """Explicit unsupported response/invalid interval; never a zero fallback."""


def response_from_record(record, budget):
    """Store sorted successful scalar trials; failed-S gaps stay unsupported.

    Failed/unidentifiable decisions may have zero knots and are still saved
    honestly. Dataset teacher validity decides whether a row can be trained.
    NaN is explicit padding, never a fabricated observed cost or teacher label.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 2:
        raise ValueError('response budget must be an integer >=2')
    candidates = record.get('candidates')
    if not isinstance(candidates, list) or len(candidates) > budget:
        raise ValueError('complete candidate records within the budget required')
    success, failed = {}, []
    for row in candidates:
        value = row.get('S')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('candidate S must be finite, including failed trials')
        value = float(value)
        if row.get('failed', False):
            failed.append(value)
            continue
        cost = row.get('objective')
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
            raise ValueError('successful position objective must be finite nonnegative m2')
        if 'position_mse_m2' in row and float(row['position_mse_m2']) != float(cost):
            raise ValueError('candidate objective and physical position MSE differ')
        if value in success and success[value] != float(cost):
            raise ValueError('same-state duplicate S has conflicting position responses')
        success[value] = float(cost)
    xs = sorted(success)
    count = len(xs)
    x, y = np.full(budget, np.nan, dtype=np.float64), np.full(budget, np.nan, dtype=np.float64)
    mask = np.zeros(budget-1, dtype=np.bool_)
    x[:count] = xs
    y[:count] = [success[v] for v in xs]
    for i in range(count-1):
        mask[i] = not any(xs[i] < bad < xs[i+1] for bad in failed)
    return dict(position_response_S=x, position_response_J_m2=y,
                position_response_count=np.int64(count), position_response_interval_valid=mask)


def validate_position_response(episode):
    """Strict dtype/schema/NaN-padding contract, including empty prefixes."""
    present = [key for key in episode if key.startswith('position_response_') or key == 'response_schema']
    if episode.get('split') != 'train':
        if present:
            raise ValueError('validation/test cannot contain teacher position responses')
        return episode
    if episode.get('response_schema') != RESPONSE_SCHEMA or not all(k in episode for k in RESPONSE_KEYS):
        raise ValueError('train requires current position response schema and all arrays')
    xs, ys, counts, edges = (np.asarray(episode[k]) for k in RESPONSE_KEYS)
    rows = len(episode['decision_times'])
    if (xs.ndim != 2 or xs.shape[0] != rows or xs.shape[1] < 2 or ys.shape != xs.shape
            or counts.shape != (rows,) or edges.shape != (rows, xs.shape[1]-1)):
        raise ValueError('position response arrays must align with decision rows/budget')
    if xs.dtype != np.dtype('float64') or ys.dtype != np.dtype('float64') or counts.dtype != np.dtype('int64') or edges.dtype != np.dtype('bool'):
        raise ValueError('position response requires float64/int64/bool without downcast')
    for i, count in enumerate(counts):
        count = int(count)
        if not 0 <= count <= xs.shape[1]:
            raise ValueError('position response count outside saved width')
        x, y = xs[i, :count], ys[i, :count]
        if (not np.isfinite(x).all() or not np.isfinite(y).all() or (y < 0).any()
                or (np.diff(x) <= 0).any() or not np.isfinite(np.diff(x)).all()):
            raise ValueError('position response knots must be sorted finite distinct S/nonnegative J')
        if not np.isnan(xs[i, count:]).all() or not np.isnan(ys[i, count:]).all() or edges[i, max(0, count-1):].any():
            raise ValueError('position response padding must be NaN/False, not fake observations')
        if np.asarray(episode.get('teacher_valid', np.zeros(rows, dtype=bool)))[i] and count < 2:
            raise ValueError('valid teacher row lacks two position response knots')
    return episode


def _endpoint_slope(h0, h1, d0, d1):
    slope = ((2*h0+h1)*d0-h0*d1)/(h0+h1)
    different = torch.sign(slope) != torch.sign(d0)
    restricted = (torch.sign(d0) != torch.sign(d1)) & (slope.abs() > 3*d0.abs())
    return torch.where(different, torch.zeros_like(slope), torch.where(restricted, 3*d0, slope))


def _pchip_slopes(xs, ys, edges):
    """Vectorized shape-preserving derivatives, separated at failed-S gaps."""
    h = torch.where(edges, xs[:, 1:]-xs[:, :-1], torch.ones_like(xs[:, 1:]))
    if not torch.isfinite(h).all() or (h <= 0).any():
        raise PositionResponseError('response S spacing is not numerically representable')
    delta = torch.where(edges, (ys[:, 1:]-ys[:, :-1])/h, torch.zeros_like(h))
    if not torch.isfinite(delta).all():
        raise PositionResponseError('response secant is nonfinite; no numerical fallback')
    z = torch.zeros_like(xs[:, :1]);o = torch.ones_like(z)
    left = torch.cat([torch.zeros_like(edges[:, :1]), edges], dim=1)
    right = torch.cat([edges, torch.zeros_like(edges[:, :1])], dim=1)
    hl, hr = torch.cat([o, h], 1), torch.cat([h, o], 1)
    dl, dr = torch.cat([z, delta], 1), torch.cat([delta, z], 1)
    same = (torch.sign(dl) == torch.sign(dr)) & (dl != 0) & (dr != 0)
    safe_l, safe_r = torch.where(dl != 0, dl, torch.ones_like(dl)), torch.where(dr != 0, dr, torch.ones_like(dr))
    w1, w2 = 2*hr+hl, hr+2*hl
    denominator = w1/safe_l+w2/safe_r
    denominator = torch.where(same, denominator, torch.ones_like(denominator))
    middle = torch.where(same, (w1+w2)/denominator, torch.zeros_like(denominator))
    next_right = torch.cat([right[:, 1:], torch.zeros_like(right[:, :1])], 1)
    next_hr, next_dr = torch.cat([hr[:, 1:], o], 1), torch.cat([dr[:, 1:], z], 1)
    first = torch.where(next_right, _endpoint_slope(hr, next_hr, dr, next_dr), dr)
    prev_left = torch.cat([torch.zeros_like(left[:, :1]), left[:, :-1]], 1)
    prev_hl, prev_dl = torch.cat([o, hl[:, :-1]], 1), torch.cat([z, dl[:, :-1]], 1)
    last = torch.where(prev_left, _endpoint_slope(hl, prev_hl, dl, prev_dl), dl)
    result = torch.where(left & right, middle,
                         torch.where(right, first, torch.where(left, last, torch.zeros_like(xs))))
    if not torch.isfinite(result).all():
        raise PositionResponseError('position response derivative is nonfinite')
    return result


def pchip_position_mse(prediction, batch):
    """Differentiable J-hat(S) for aligned rows; all observed knots detached.

    Index clamping below is only to address tensor slots, NEVER a clamp of S.
    Outside observed support, an isolated knot, or a failed-candidate gap raises.
    """
    if prediction.ndim != 1 or not prediction.numel() or not torch.isfinite(prediction).all():
        raise PositionResponseError('position response requires a nonempty finite S vector')
    device = prediction.device
    xs = batch['position_response_S'].to(device=device, dtype=torch.float64).detach()
    ys = batch['position_response_J_m2'].to(device=device, dtype=torch.float64).detach()
    counts = batch['position_response_count'].to(device=device).detach()
    edge = batch['position_response_interval_valid'].to(device=device).detach()
    if (xs.ndim != 2 or xs.shape[0] != len(prediction) or xs.shape[1] < 2 or ys.shape != xs.shape
            or counts.shape != prediction.shape or edge.shape != (len(prediction), xs.shape[1]-1)
            or counts.dtype != torch.int64 or edge.dtype != torch.bool):
        raise PositionResponseError('batched position response shape/count/mask mismatch')
    if ((counts < 2) | (counts > xs.shape[1])).any():
        raise PositionResponseError('position response needs at least two observed knots')
    positions = torch.arange(xs.shape[1], device=device)[None, :]
    active = positions < counts[:, None]
    if (not torch.isfinite(xs[active]).all() or not torch.isfinite(ys[active]).all()
            or (ys[active] < 0).any() or not torch.isnan(xs[~active]).all() or not torch.isnan(ys[~active]).all()):
        raise PositionResponseError('response observations/padding are invalid')
    real_edges = positions[:, :-1] < counts[:, None]-1
    if (edge & ~real_edges).any() or ((xs[:, 1:]-xs[:, :-1])[real_edges] <= 0).any():
        raise PositionResponseError('response knots or interval padding are invalid')
    query = prediction.to(dtype=torch.float64)
    row = torch.arange(len(query), device=device)
    lo, hi = xs[:, 0], xs[row, counts-1]
    outside = (query < lo) | (query > hi)
    if outside.any():
        bad = torch.nonzero(outside, as_tuple=False).flatten().tolist()
        raise PositionResponseError(f'policy S outside observed interpolation support in batch rows {bad}; S is not clipped')
    ordered = torch.where(active, xs, torch.full_like(xs, float('inf'))).contiguous()
    slot = torch.searchsorted(ordered, query[:, None].contiguous(), right=True).squeeze(1)-1
    slot = torch.minimum(slot, counts-2).clamp(min=0)
    # At a knot with an invalid right edge, use its observed left component.
    can_left = (slot > 0) & (query == xs[row, slot])
    previous_slot = (slot-1).clamp(min=0)
    use_left = can_left & ~edge[row, slot] & edge[row, previous_slot]
    slot = torch.where(use_left, previous_slot, slot)
    if not edge[row, slot].all():
        bad = torch.nonzero(~edge[row, slot], as_tuple=False).flatten().tolist()
        raise PositionResponseError(f'policy S falls in failed-candidate gap/isolated knot in batch rows {bad}')
    clean_x, clean_y = torch.where(active, xs, torch.zeros_like(xs)), torch.where(active, ys, torch.zeros_like(ys))
    slopes = _pchip_slopes(clean_x, clean_y, edge)
    x0, x1 = xs[row, slot], xs[row, slot+1]
    y0, y1 = ys[row, slot], ys[row, slot+1]
    h = x1-x0
    u = (query-x0)/h
    m0, m1 = slopes[row, slot], slopes[row, slot+1]
    value = ((2*u**3-3*u**2+1)*y0+(u**3-2*u**2+u)*h*m0
             +(-2*u**3+3*u**2)*y1+(u**3-u**2)*h*m1)
    if not torch.isfinite(value).all() or (value < 0).any():
        raise PositionResponseError('position response produced invalid negative/nonfinite MSE')
    return value
