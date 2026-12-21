"""The two process-structured comparators of Phase 4, ported from NeuralHydrology 1.13 into the zoo trainer
so that every LSTM comparison shares data, windows, loss, early stopping and the stress battery.

    mclstm   MC-LSTM (Hoedt et al. 2021), NeuralHydrology's hydrology configuration: rainfall (raw mm) is the
             conserved mass input, every normalised input and attribute is an auxiliary input; input gate
             (normalised sigmoid), redistribution (normalised ReLU), output gate; the prediction is the mass
             leaving every cell but the first (the "trash cell"). One change: the cell state fed back to
             the gates is divided by its own L1 norm per sequence (NeuralHydrology divides by the norm of
             the whole batch, which makes a sequence's output depend on the rest of its batch and would put
             noise into paired stress-test passes).
    hybrid   NeuralHydrology's HybridModel: an LSTM over the window sets the nine parameters of the SHM
             bucket model (zoo/conceptual.py) at every step after a 365-step warm-up; the SHM runs from its
             standard initial states over those steps and its outflow is the prediction (a stand-in for the
             differentiable models of Feng et al. 2022).

Both loop over time in Python, so they are trained sequence-to-sequence (the last `n_out` = 365 steps of
each 730-step window, as in NeuralHydrology's examples) and simulated with windows every 365 steps
(zoo.train, zoo.wrapper). Their predictions are causal at every step. Both need raw rainfall,
temperature and radiation, and the target's scale: `meta` carries the channel roles and the normaliser.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from zoo import conceptual as C

SIZES = {"mclstm": (64, 128), "hybrid": (64, 128)}
N_OUT = 365


class _Raw(nn.Module):
    """Raw rain, temperature and radiation from the normalised window, and the target's normaliser."""

    def __init__(self, meta: dict):
        super().__init__()
        ch, roles = list(meta["channels"]), meta["roles"]
        self.i_rain = ch.index(roles["rain"])
        self.i_temp = [ch.index(k) for k in roles["temps"]]
        self.i_rad = ch.index(roles["radiation"])
        self.rad_to_mj = float(roles.get("radiation_to_mj", 1.0))
        self.register_buffer("x_mean", torch.as_tensor(meta["x_mean"], dtype=torch.float32))
        self.register_buffer("x_std", torch.as_tensor(meta["x_std"], dtype=torch.float32))
        self.y_mean, self.y_std = float(meta["y_mean"]), float(meta["y_std"])

    def channel(self, x, i):
        return x[..., i] * self.x_std[i] + self.x_mean[i]

    def rain(self, x):
        return torch.clamp(self.channel(x, self.i_rain), min=0.0)

    def temp(self, x):
        return torch.stack([self.channel(x, i) for i in self.i_temp], -1).mean(-1)

    def rad(self, x):
        return torch.clamp(self.channel(x, self.i_rad), min=0.0) * self.rad_to_mj

    def to_norm(self, q):
        return (q - self.y_mean) / self.y_std


class _NormGate(nn.Module):
    def __init__(self, n_in, shape, act):
        super().__init__()
        self.fc, self.shape, self.act = nn.Linear(n_in, shape[0] * shape[1]), shape, act
        nn.init.orthogonal_(self.fc.weight); nn.init.zeros_(self.fc.bias)

    def forward(self, f):
        h = self.act(self.fc(f)).view(-1, *self.shape)
        return F.normalize(h, p=1, dim=-1)


class MCLSTMModel(nn.Module):
    def __init__(self, n_in: int, hidden: int, meta: dict, initial_output_bias: float = 0.0):
        super().__init__()
        self.raw = _Raw(meta)
        n_gate = n_in + hidden + 1
        self.out_gate = nn.Linear(n_gate, hidden)
        nn.init.orthogonal_(self.out_gate.weight); nn.init.constant_(self.out_gate.bias, initial_output_bias)
        self.in_gate = _NormGate(n_gate, (1, hidden), torch.sigmoid)
        self.redist = _NormGate(n_gate, (hidden, hidden), F.relu)
        self.hidden = hidden

    def mass_run(self, x, a=None):
        """Outgoing mass (B, L, hidden), cell states (B, L, hidden) and the mass input (B, L)."""
        xa = x if a is None else torch.cat([x, a[:, None, :].expand(-1, x.shape[1], -1)], -1)
        xm = self.raw.rain(x)
        B, L = xm.shape
        c = x.new_zeros(B, self.hidden)
        outs, cs = [], []
        for t in range(L):
            m = xm[:, t:t + 1]
            f = torch.cat([m, xa[:, t], c / (c.sum(-1, keepdim=True) + 1e-5)], -1)
            i, r, o = self.in_gate(f), self.redist(f), torch.sigmoid(self.out_gate(f))
            m_new = torch.bmm(m.unsqueeze(1), i).squeeze(1) + torch.bmm(c.unsqueeze(1), r).squeeze(1)
            outs.append(o * m_new)
            c = (1 - o) * m_new
            cs.append(c)
        return torch.stack(outs, 1), torch.stack(cs, 1), xm

    def forward(self, x, a=None, n_out: int = 1):
        m_out, _, _ = self.mass_run(x, a)
        q = m_out[:, -n_out:, 1:].sum(-1)
        q = self.raw.to_norm(q)
        return q[:, -1] if n_out == 1 else q


class HybridModel(nn.Module):
    def __init__(self, n_in: int, hidden: int, meta: dict, warmup: int = 365, forget_bias: float = 3.0):
        super().__init__()
        self.raw = _Raw(meta)
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.lstm.bias_hh_l0.data[hidden:2 * hidden] = forget_bias
        self.linear = nn.Linear(hidden, len(C.NAMES))
        self.warmup = warmup

    def parameters_of(self, x, a=None):
        xa = x if a is None else torch.cat([x, a[:, None, :].expand(-1, x.shape[1], -1)], -1)
        h, _ = self.lstm(xa)
        u = torch.sigmoid(self.linear(h[:, self.warmup:]))
        return {k: C.from_unit(u[..., i], k) for i, k in enumerate(C.NAMES)}

    def forward(self, x, a=None, n_out: int = 1):
        par = self.parameters_of(x, a)
        w = self.warmup
        q = C.shm_run(self.raw.rain(x)[:, w:], self.raw.temp(x)[:, w:], self.raw.rad(x)[:, w:], par)
        q = self.raw.to_norm(q[:, -n_out:])
        return q[:, -1] if n_out == 1 else q


def build(family: str, size: str, n_dyn: int, n_static: int, meta: dict) -> nn.Module:
    w = SIZES[family][0 if size == "small" else 1]
    if family == "mclstm":
        return MCLSTMModel(n_dyn + n_static, w, meta)
    if family == "hybrid":
        return HybridModel(n_dyn + n_static, w, meta, warmup=int((meta.get("roles") or {}).get("hybrid_warmup", 365)))
    raise ValueError(family)
