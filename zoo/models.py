"""The five model families of the zoo, each in two sizes.

Every model maps a normalised input window x (B, L, C) and normalised static attributes a (B, n) or None
to the normalised prediction for the window's last step (B,). All are causal: the prediction for step t
uses inputs up to t only.

    lstm         one-layer LSTM as NeuralHydrology's cudalstm: static attributes appended to every step,
                 forget-gate bias 3 at start, dropout 0.4 before a linear head        sizes 64 / 128 units
    transformer  causal Transformer: linear input layer, ALiBi recency bias in place of positions (heads
                 with recency scales of about 4, 16, 64 and 256 steps), 2 pre-norm blocks, 4 heads,
                 feed-forward 4 d, GELU, dropout 0.1, head on the last step           d = 32 / 64
    s4d          S4D (Gu et al. 2022): diagonal state-space layers (S4D-Lin, N = 64, zero-order hold,
                 step sizes log-uniform in [1e-3, 1e-1]), convolution by FFT, 2 blocks with GELU, GLU and
                 residuals                                                              d = 64 / 128
    tcn          temporal convolutional network (Bai et al. 2018): 9 residual blocks of two dilated causal
                 convolutions (kernel 3, dilations 1 ... 256, receptive field 2,045 steps), ReLU, dropout 0.1
                                                                                         32 / 64 channels
    mlp          MLP on lagged inputs: the last 30 steps one by one, steps 31-180 as 10-step means and steps
                 181-720 as 30-step means (63 values per channel); for hourly 336-step windows the last 24
                 hours, then 6-hour means to 168 h and 24-hour means to 336 h (55 values); plus the
                 attributes; 2 hidden layers, GELU, dropout 0.1                          128 / 256 units
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"lstm": (64, 128), "transformer": (32, 64), "s4d": (64, 128), "tcn": (32, 64), "mlp": (128, 256)}
FAMILIES = tuple(SIZES)


def _with_static(x, a):
    if a is None:
        return x
    return torch.cat([x, a[:, None, :].expand(-1, x.shape[1], -1)], dim=-1)


class LSTMModel(nn.Module):
    def __init__(self, n_in: int, hidden: int, dropout: float = 0.4, forget_bias: float = 3.0):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)
        self.lstm.bias_hh_l0.data[hidden:2 * hidden] = forget_bias

    def forward(self, x, a=None):
        h, _ = self.lstm(_with_static(x, a))
        return self.head(self.dropout(h[:, -1])).squeeze(-1)


def alibi_bias(L: int, heads: int, device) -> torch.Tensor:
    """Causal ALiBi bias (Press et al. 2022): head h penalises a key k steps back by slope_h * k, slopes
    2^(-8 h / heads); future keys are masked. Gives each head a recency scale (about 4, 16, 64 and 256
    steps with 4 heads)."""
    slopes = torch.tensor([2 ** (-8 * (h + 1) / heads) for h in range(heads)], device=device)
    i = torch.arange(L, device=device)
    dist = (i[:, None] - i[None, :]).float()                          # query - key
    bias = -slopes[:, None, None] * dist[None]
    return bias.masked_fill(dist[None] < 0, float("-inf"))            # (heads, L, L)


class _Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.heads, self.drop = heads, nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x, bias):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.out(att.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class TransformerModel(nn.Module):
    def __init__(self, n_in: int, d: int, layers: int = 2, heads: int = 4, dropout: float = 0.1, head_dropout: float = 0.4):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.blocks = nn.ModuleList([_Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(d, 1)
        self.d, self.heads = d, heads
        self._bias = {}

    def forward(self, x, a=None):
        L = x.shape[1]
        key = (L, x.device)
        if key not in self._bias:
            self._bias = {key: alibi_bias(L, self.heads, x.device)}
        z = self.inp(_with_static(x, a))
        for b in self.blocks:
            z = b(z, self._bias[key])
        return self.head(self.dropout(self.ln(z[:, -1]))).squeeze(-1)


class S4DKernel(nn.Module):
    """Diagonal state-space convolution kernel (S4D-Lin initialisation, zero-order hold)."""

    def __init__(self, d: int, N: int = 64, dt_min: float = 1e-3, dt_max: float = 1e-1):
        super().__init__()
        H = d
        log_dt = torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        C = torch.randn(H, N // 2, dtype=torch.cfloat)
        self.C = nn.Parameter(torch.view_as_real(C))
        self.log_dt = nn.Parameter(log_dt)
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(H, N // 2)))
        self.A_imag = nn.Parameter(math.pi * torch.arange(N // 2).float().repeat(H, 1))

    def forward(self, L: int):
        dt = torch.exp(self.log_dt)
        C = torch.view_as_complex(self.C)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag
        dtA = A * dt[:, None]
        K = dtA[:, :, None] * torch.arange(L, device=A.device)
        C = C * (torch.exp(dtA) - 1.0) / A
        return 2 * torch.einsum("hn,hnl->hl", C, torch.exp(K)).real          # (H, L)


class S4DLayer(nn.Module):
    def __init__(self, d: int, N: int = 64, dropout: float = 0.1):
        super().__init__()
        self.kernel = S4DKernel(d, N)
        self.D = nn.Parameter(torch.randn(d))
        self.out = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 2 * d), nn.GLU(dim=-1))

    def forward(self, u):                       # u (B, L, d)
        L = u.shape[1]
        k = self.kernel(L)
        uf = torch.fft.rfft(u.transpose(1, 2), n=2 * L)
        y = torch.fft.irfft(uf * torch.fft.rfft(k, n=2 * L), n=2 * L)[..., :L].transpose(1, 2)
        return self.out(y + u * self.D)


class S4DModel(nn.Module):
    def __init__(self, n_in: int, d: int, layers: int = 2, dropout: float = 0.1, head_dropout: float = 0.4):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.layers = nn.ModuleList([S4DLayer(d, dropout=dropout) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.drop, self.dropout, self.head = nn.Dropout(dropout), nn.Dropout(head_dropout), nn.Linear(d, 1)

    def forward(self, x, a=None):
        z = self.inp(_with_static(x, a))
        for layer, norm in zip(self.layers, self.norms):
            z = z + self.drop(layer(norm(z)))
        return self.head(self.dropout(z[:, -1])).squeeze(-1)


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, dilation, k=3, dropout=0.1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1 = nn.Conv1d(c_in, c_out, k, dilation=dilation)
        self.c2 = nn.Conv1d(c_out, c_out, k, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):                       # (B, C, L)
        y = self.drop(F.relu(self.c1(F.pad(x, (self.pad, 0)))))
        y = self.drop(F.relu(self.c2(F.pad(y, (self.pad, 0)))))
        return F.relu(y + self.res(x))


class TCNModel(nn.Module):
    def __init__(self, n_in: int, channels: int, levels: int = 9, dropout: float = 0.1, head_dropout: float = 0.4):
        super().__init__()
        blocks, c = [], n_in
        for i in range(levels):
            blocks.append(_TCNBlock(c, channels, 2 ** i, dropout=dropout))
            c = channels
        self.net = nn.Sequential(*blocks)
        self.dropout, self.head = nn.Dropout(head_dropout), nn.Linear(channels, 1)

    def forward(self, x, a=None):
        z = self.net(_with_static(x, a).transpose(1, 2))
        return self.head(self.dropout(z[:, :, -1])).squeeze(-1)


LAGS_DAILY = ((1, 30), (10, 15), (30, 18))      # (block width, blocks): steps 1-30, 31-180, 181-720
LAGS_HOURLY = ((1, 24), (6, 24), (24, 7))       # hourly windows of 336 steps: 1-24, 25-168, 169-336


def lag_scheme(seq: int) -> tuple:
    return LAGS_DAILY if seq >= 720 else LAGS_HOURLY


def lag_features(x: torch.Tensor, scheme=LAGS_DAILY) -> torch.Tensor:
    """(B, L, C) -> (B, n_lags * C): the last steps one by one, then block means further back (scheme)."""
    B, L, C = x.shape
    r = x.flip(1)                               # r[:, 0] is the last step
    parts, start = [], 0
    for w, n in scheme:
        parts.append(r[:, start:start + w * n].reshape(B, n, w, C).mean(2))
        start += w * n
    return torch.cat(parts, 1).reshape(B, -1)


class LaggedMLP(nn.Module):
    def __init__(self, n_dyn: int, n_static: int, hidden: int, dropout: float = 0.1, head_dropout: float = 0.4,
                 seq: int = 730):
        super().__init__()
        self.scheme = lag_scheme(seq)
        n_lags = sum(n for _, n in self.scheme)
        self.net = nn.Sequential(nn.Linear(n_lags * n_dyn + n_static, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(head_dropout), nn.Linear(hidden, 1))

    def forward(self, x, a=None):
        f = lag_features(x, self.scheme)
        if a is not None:
            f = torch.cat([f, a], 1)
        return self.net(f).squeeze(-1)


def build(family: str, size: str, n_dyn: int, n_static: int, meta: dict | None = None) -> nn.Module:
    """size is 'small' or 'large'. The Phase 4 comparators (mclstm, hybrid; zoo/comparators.py) also need
    meta: the channel names, their roles and the normaliser."""
    if family in ("mclstm", "hybrid"):
        from zoo import comparators
        return comparators.build(family, size, n_dyn, n_static, meta)
    w = SIZES[family][0 if size == "small" else 1]
    n_in = n_dyn + n_static
    if family == "lstm":
        return LSTMModel(n_in, w)
    if family == "transformer":
        return TransformerModel(n_in, w)
    if family == "s4d":
        return S4DModel(n_in, w)
    if family == "tcn":
        return TCNModel(n_in, w)
    if family == "mlp":
        return LaggedMLP(n_dyn, n_static, w, seq=int((meta or {}).get("seq", 730)))
    raise ValueError(f"unknown family {family}")


def load_neuralhydrology_lstm(model: LSTMModel, state: dict) -> None:
    """Copy a NeuralHydrology cudalstm state dict into an LSTMModel (same layout), for the equivalence check."""
    lstm = {k.split("lstm.", 1)[1]: v for k, v in state.items() if k.startswith("lstm.")}
    head = [v for k, v in state.items() if k.startswith("head.")]
    model.lstm.load_state_dict(lstm)
    w = [v for v in head if v.ndim == 2][0]
    b = [v for v in head if v.ndim == 1][0]
    model.head.weight.data.copy_(w)
    model.head.bias.data.copy_(b)
