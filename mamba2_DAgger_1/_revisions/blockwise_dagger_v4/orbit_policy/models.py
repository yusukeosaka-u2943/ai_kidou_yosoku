"""Source Mamba-2 equations with an unbounded signed absolute-S head.

``reference`` is a slow, ordinary-PyTorch implementation of the Mamba-2
``Mamba2Simple`` equations, not an MLP/RNN stand-in. It uses the unchunked SSD
state recurrence and therefore needs no Triton/CUDA extension. ``official``
uses the official CUDA module. Both use the same mixer parameter layout.

Architecture references (upstream Apache-2.0):
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/layernorm_gated.py
"""
from __future__ import annotations

import math
import numpy as np  # Import first for the installed Windows Intel runtime.
import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dimension, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.eps = eps

    def forward(self, x, gate=None):
        # Mamba2Simple uses norm_before_gate=False: gate, then normalize.
        value = x if gate is None else x * F.silu(gate)
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps) * self.weight


def ssd_recurrent(x, dt, a, b, c, skip):
    """Ungrouped B/C SSD recurrence; x[B,L,H,P], b/c[B,L,N].

    state_t = exp(dt_t*A)*state_(t-1) + dt_t*x_t outer B_t.
    y_t = state_t @ C_t + D*x_t. Zero initial state is intentional: each
    explicitly supplied history window starts a new sequence.
    """
    batch, length, heads, width = x.shape
    state = x.new_zeros(batch, heads, width, b.shape[-1])
    outputs = []
    for k in range(length):
        decay = torch.exp(dt[:, k] * a)
        injection = (dt[:, k, :, None] * x[:, k]).unsqueeze(-1) * b[:, k, None, None, :]
        state = decay[:, :, None, None] * state + injection
        outputs.append((state * c[:, k, None, None, :]).sum(-1) + skip[None, :, None] * x[:, k])
    return torch.stack(outputs, dim=1)


class ReferenceMamba2(nn.Module):
    """Single-group Mamba-2 with causal convolution and scalar-per-head A.

    State names intentionally match upstream Mamba2Simple, permitting optional
    CUDA parity tests. Sequence processing here is sequential O(L); upstream
    uses the mathematically equivalent chunked SSD kernels.
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, headdim=16):
        super().__init__()
        self.d_inner = d_model * expand
        if min(d_model, d_state, d_conv, expand, headdim) < 1 or self.d_inner % headdim:
            raise ValueError("Mamba-2 expand*d_model must be divisible by headdim; dimensions must be positive")
        self.d_state, self.headdim = d_state, headdim
        self.nheads = self.d_inner // headdim
        self.in_proj = nn.Linear(d_model, 2*self.d_inner+2*d_state+self.nheads, bias=False)
        channels = self.d_inner + 2*d_state
        self.conv1d = nn.Conv1d(channels, channels, d_conv, groups=channels, padding=d_conv-1, bias=True)
        initial_dt = torch.exp(torch.empty(self.nheads).uniform_(math.log(.001), math.log(.1)))
        self.dt_bias = nn.Parameter(initial_dt + torch.log(-torch.expm1(-initial_dt)))
        self.A_log = nn.Parameter(torch.empty(self.nheads).uniform_(1., 16.).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        for parameter in (self.dt_bias, self.A_log, self.D):
            parameter._no_weight_decay = True
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):
        if u.ndim != 3 or u.shape[1] < 1:
            raise ValueError("Mamba-2 input must be [batch, nonempty sequence, d_model]")
        z, xbc, raw_dt = torch.split(self.in_proj(u),
                                    [self.d_inner, self.d_inner+2*self.d_state, self.nheads], -1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[:, :, :u.shape[1]].transpose(1, 2))
        x, b, c = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], -1)
        x = x.reshape(u.shape[0], u.shape[1], self.nheads, self.headdim)
        dt = F.softplus(raw_dt + self.dt_bias)
        y = ssd_recurrent(x, dt, -self.A_log.exp(), b, c, self.D).flatten(-2)
        return self.out_proj(self.norm(y, z))


def architecture(config):
    backend = config.get("backend", "reference")
    if backend == "torch_reference":
        backend = "reference"
    if backend not in ("reference", "official"):
        raise ValueError("model.backend must be reference or official")
    result = {"backend": backend, "d_model": int(config.get("d_model", 32)),
              "n_layers": int(config.get("n_layers", config.get("layers", 2))),
              "d_state": int(config.get("d_state", 16)), "d_conv": int(config.get("d_conv", 4)),
              "expand": int(config.get("expand", 2)), "headdim": int(config.get("headdim", 16))}
    if min(result[k] for k in result if k != "backend") < 1:
        raise ValueError("all Mamba-2 architecture dimensions must be positive")
    frozen = {"d_model": 32, "n_layers": 2, "d_state": 16, "d_conv": 4, "expand": 2, "headdim": 16}
    if any(result[key] != value for key, value in frozen.items()):
        raise ValueError("the source Mamba2 architecture is frozen: d_model32/layers2/d_state16/d_conv4/expand2/headdim16")
    if result["d_model"] * result["expand"] % result["headdim"]:
        raise ValueError("Mamba-2 expand*d_model must be divisible by headdim")
    return result


def align_projection_storage(module, inputs, projected):
    """Keep projection values/shape, but align the sequence pitch for CUDA conv.

    Mamba's split views share the projection's row stride. For four heads that
    stride is 164, which causal-conv1d rejects in channel-last layout. Padding
    only the backing storage makes it 168 without adding model parameters or
    changing any projected value. Autograd propagates through pad and slice.
    """
    if projected.stride(0) % 8 == 0 and projected.stride(1) % 8 == 0:
        return projected
    width = projected.shape[-1]
    padding = (-width) % 8
    contiguous = projected.contiguous()
    return F.pad(contiguous, (0, padding))[..., :width] if padding else contiguous


def make_mixer(config):
    kwargs = {k: config[k] for k in ("d_model", "d_state", "d_conv", "expand", "headdim")}
    if config["backend"] == "reference":
        return ReferenceMamba2(**kwargs)
    if not torch.cuda.is_available():
        raise RuntimeError("official Mamba-2 backend requires a working CUDA GPU; reference is available for CPU checks")
    try:
        from mamba_ssm.modules.mamba2_simple import Mamba2Simple
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install the official mamba-ssm and its CUDA dependencies before selecting backend=official") from exc
    mixer = Mamba2Simple(**kwargs, ngroups=1, use_mem_eff_path=False, chunk_size=64, device="cuda")
    mixer.in_proj.register_forward_hook(align_projection_storage)
    return mixer


class MambaEncoder(nn.Module):
    def __init__(self, config, feature_count=19):
        super().__init__()
        self.architecture = architecture(config)
        width = self.architecture["d_model"]
        self.projection = nn.Linear(feature_count, width)
        self.pre_norms = nn.ModuleList([RMSNorm(width) for _ in range(self.architecture["n_layers"])])
        self.mixers = nn.ModuleList([make_mixer(self.architecture) for _ in self.pre_norms])
        self.final_norm = RMSNorm(width)

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.projection.in_features:
            raise ValueError("history must have shape [batch, sequence, features]")
        value = self.projection(x)
        for norm, mixer in zip(self.pre_norms, self.mixers):
            value = value + mixer(norm(value))
        return self.final_norm(value[:, -1])


class SignedSPolicy(nn.Module):
    """Unbounded linear signed absolute-S output, with no multiplicative update."""
    def __init__(self, config, feature_count=19):
        super().__init__()
        self.encoder = MambaEncoder(config, feature_count)
        self.head = nn.Linear(self.encoder.architecture["d_model"], 1)

    def forward(self, history):
        return self.head(self.encoder(history)).squeeze(-1)


class HistoryMLP(nn.Module):
    """The same raw history, flattened; output is signed absolute S."""
    def __init__(self, points=60, feature_count=19, hidden_sizes=(64, 32), activation="tanh"):
        super().__init__()
        if isinstance(points, bool) or not isinstance(points, int) or points < 1:
            raise ValueError("history points must be a positive integer")
        if any(isinstance(width, bool) or not isinstance(width, int) or width < 1 for width in hidden_sizes):
            raise ValueError("MLP hidden sizes must be positive integers")
        activations = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU}
        if activation not in activations:
            raise ValueError("unsupported MLP activation")
        self.points, self.feature_count = points, feature_count
        layers, width = [], points * feature_count
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), activations[activation]()])
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, history):
        if history.ndim != 3 or tuple(history.shape[1:]) != (self.points, self.feature_count):
            raise ValueError("MLP history must retain shape [batch, points, features]")
        return self.network(history.flatten(1)).squeeze(-1)

