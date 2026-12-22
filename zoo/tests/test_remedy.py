"""Checks of Phase 4 (run from the repository root: python -m pytest zoo/tests/test_remedy.py -q).

* A linear reservoir (positive, linear, temperature-blind, runoff ratio below c_max) gets exactly zero
  stress penalty on every task; a model with a negative lobe and a growing tail gets a positive one; the
  response control is positive for any responsive model.
* lambda_0 balancing, warm-up and the first selectable epoch behave as documented, for every kind.
* MC-LSTM conserves mass; MC-LSTM and the hybrid train sequence-to-sequence, and their evaluation paths
  (prediction and the stress-test wrapper) agree.
* The augmented record adds one copy per site with amplified storms on training days only, and keeps the
  original normalisation.
* The lambda rule picks the largest multiplier within tolerance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
import ist                                                                       # noqa: E402
from zoo import comparators as CP, conceptual as C, data as D, remedy as R, train as TR   # noqa: E402

SEQ = 120
ROLES = {"rain": "prcp", "temps": ["tmean"], "radiation": "srad", "hybrid_warmup": 60}


def _record(n_sites=3, years=12, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-01", periods=365 * years)
    n = len(dates)
    doy = dates.dayofyear.values
    P = (rng.random((n, n_sites)) < 0.3) * rng.gamma(0.8, 8.0, (n, n_sites))
    T = 12 + 10 * np.sin(2 * np.pi * (doy[:, None] - 100) / 365) + rng.normal(0, 2, (n, n_sites))
    Re = 20 + 15 * np.sin(2 * np.pi * (doy[:, None] - 80) / 365) + 0 * T
    k = 0.9
    Q = np.zeros_like(P)
    for t in range(1, n):
        Q[t] = k * Q[t - 1] + 0.4 * (1 - k) * P[t]
    X = np.stack([P, T, Re], -1).astype(np.float32)
    A = rng.random((n_sites, 2)).astype(np.float32)
    tr_end = n - 4 * 365
    periods = {"train": (0, tr_end), "valid": (tr_end, tr_end + 2 * 365), "test": (tr_end + 2 * 365, n)}
    return D.Record([f"s{i}" for i in range(n_sites)], dates, ["prcp", "tmean", "srad"], X, Q.astype(np.float32), A,
                    ["a1", "a2"], periods)


def _constraints(rec, seq=SEQ):
    P, Q = rec.X[..., 0].astype(float), rec.y.astype(float)
    const = ist.site_constants(P, Q, rec.rows("train"), c_max_margin=0.1)
    const.index = rec.sites
    return R.Constraints(rec, ROLES, const, None, {}, seq)


def _trainer(rec, tmp_path, family="lstm", seq=SEQ, **kw):
    cfg = dict(name=f"t_{family}_{seq}", run_dir=str(tmp_path), family=family, size="small", lr=1e-3, seed=1, seq=seq,
               batch=32, epochs=3, max_updates_per_epoch=5, roles=ROLES, **kw)
    return TR.Trainer(cfg, rec)


class Reservoir(nn.Module):
    """q_t = c (1 - k) sum_j k^j P_{t-j} over the window, from the normalised input; T and Re ignored."""

    def __init__(self, sc, c=0.3, k=0.8, lobe=0.0, grow=0.0):
        super().__init__()
        self.mu, self.sd = float(sc.x_mean[0]), float(sc.x_std[0])
        self.ym, self.ys = sc.y_mean, sc.y_std
        self.c, self.k, self.lobe, self.grow = c, k, lobe, grow
        self.dummy = nn.Parameter(torch.zeros(()))

    def forward(self, x, a=None):
        P = x[..., 0] * self.sd + self.mu
        L = x.shape[1]
        j = torch.arange(L - 1, -1, -1, dtype=x.dtype)
        w = self.c * (1 - self.k) * self.k ** j
        if self.lobe:                                   # a negative lobe 5-10 days after rain
            w = w - self.lobe * ((j >= 5) & (j < 10)).to(x.dtype)
        if self.grow:                                   # a response that grows with lag
            w = w + self.grow * j / L
        q = (P * w).sum(-1) + self.dummy
        return (q - self.ym) / self.ys


def test_physical_model_has_zero_stress_penalty(tmp_path):
    rec = _record(years=14)
    tr = _trainer(rec, tmp_path, seq=730)          # the full-horizon terms need windows as long as the lags
    cons = _constraints(rec, seq=730)
    assert all(v["days"] > 0 for k, v in cons.summary().items() if k in ("pulse", "dry", "t3"))
    good = Reservoir(tr.scaler)
    pen = R.Penalty(tr, "stress", 1.0, cons, seed=3)
    with torch.no_grad():
        vals = [float(pen._pulse(good, 30)), float(pen._pulse(good, 90)), float(pen._dry(good, 30)), float(pen._t3(good))]
        t7 = pen._t7(good)
    assert max(vals) < 1e-6, vals
    assert t7 is None or float(t7) < 1e-6
    bad = Reservoir(tr.scaler, lobe=0.05, grow=0.02)
    with torch.no_grad():
        assert float(pen._pulse(bad, 30)) > 0.01
        assert float(pen._t3(bad)) > 0.0
    resp = R.Penalty(tr, "response", 1.0, cons, seed=3)
    with torch.no_grad():
        assert float(resp._pulse(good, 30)) > 0.0


def test_conservation_hinge(tmp_path):
    """T1 alone (T4 and T8 dropped): a reservoir returning less water than c_max costs nothing, one returning
    several times c_max costs something, and dropping T1 too removes that cost."""
    rec = _record(years=14)
    tr = _trainer(rec, tmp_path, seq=730)
    cons = _constraints(rec, seq=730)
    lo, hi = 0.5 * float(cons.const["c_max"].min()), 4.0 * float(cons.const["c_max"].max())
    pulse = lambda c, drop: R.Penalty(tr, "stress", 1.0, cons, drop=drop, seed=3)._pulse(Reservoir(tr.scaler, c=c), 90)
    with torch.no_grad():                           # the same seed draws the same pulse each time
        assert float(pulse(lo, ("T4", "T8"))) < 1e-6
        assert float(pulse(hi, ("T4", "T8"))) > 0.01
        assert pulse(hi, ("T1", "T4", "T8")) is None


def test_penalty_gradients_flow(tmp_path):
    rec = _record()
    tr = _trainer(rec, tmp_path)
    cons = _constraints(rec)
    pen = R.Penalty(tr, "stress", 1.0, cons, seed=0, p_full=0.0)
    pen.lam0, pen.lam = 1.0, 1.0
    tr.model.head.bias.data.fill_(0.0)
    with torch.no_grad():                           # make the LSTM respond negatively, so T4 is active
        tr.model.head.weight.data.fill_(-0.5)
    s, t = tr.tr
    batch = dict(s=s[:8], t=t[:8], x=TR.windows(tr.Xn, s[:8], t[:8], SEQ), a=tr.An[s[:8]])
    total = sum(pen(tr.model, batch, epoch=3) for _ in range(5))
    assert float(total) > 0
    total.backward()
    assert tr.model.lstm.weight_ih_l0.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["none", "stress", "response", "jacobian", "elasticity", "weight_decay"])
def test_kinds_train_with_warmup(tmp_path, kind):
    rec = _record()
    cfg = dict(name=f"r_{kind}", run_dir=str(tmp_path), family="lstm", size="small", lr=1e-3, seed=1, seq=SEQ,
               batch=32, epochs=4, min_epochs=1, max_updates_per_epoch=4, roles=ROLES)
    cfg["min_select_epoch"] = 3
    if kind == "weight_decay":
        cfg["optimizer"], cfg["weight_decay"] = "adamw", 0.01
    tr = TR.Trainer(cfg, rec)
    cons = _constraints(rec) if kind in ("stress", "response") else None
    pen = R.Penalty(tr, kind, 1.0, cons, warmup=2, seed=1)
    m = tr.fit(penalty=pen)
    assert (m.loc[m["epoch"] <= 2, "penalty"] == 0).all()
    if kind in ("stress", "response", "jacobian", "elasticity"):
        log = json.loads((tr.dir / "remedy_log.json").read_text())
        assert log["log"][0]["epoch"] == 1 and log["log"][-1]["lambda0"] is not None
        assert pen.lam == pytest.approx(pen.lam0)
    assert TR.best_epoch(tr.dir) >= 3
    if kind == "weight_decay":
        assert isinstance(tr.opt, torch.optim.AdamW)


def test_mclstm_conserves_mass():
    torch.manual_seed(0)
    rec = _record(n_sites=1)
    sc = D.Scaler.fit(rec)
    meta = TR.model_meta({"roles": ROLES}, sc, rec.channels)
    m = CP.build("mclstm", "small", 3, 2, meta)
    x = torch.from_numpy(sc.x(rec.X[:200, 0]))[None].repeat(2, 1, 1)
    a = torch.zeros(2, 2)
    out, c, xm = m.mass_run(x, a)
    total_in = xm.sum(1)
    total_out = out.sum((1, 2)) + c[:, -1].sum(-1)
    assert torch.allclose(total_in, total_out, rtol=1e-4)


@pytest.mark.parametrize("family", ["mclstm", "hybrid"])
def test_seq2seq_comparators_train_and_agree(tmp_path, family):
    from zoo.wrapper import ZooModel
    rec = _record(n_sites=2, years=12)
    cfg = dict(name=f"c_{family}", run_dir=str(tmp_path), family=family, size="small", lr=1e-3, seed=1, seq=SEQ,
               batch=8, epochs=2, min_epochs=1, max_updates_per_epoch=3, roles=ROLES, predict_last_n=30)
    tr = TR.Trainer(cfg, rec)
    assert tr.n_out == 30
    m = tr.fit()
    assert np.isfinite(m["valid_loss"]).all()
    pred, ep = TR.predict(tr.dir, rec, "test")
    zm = ZooModel(tr.dir, sites=rec.sites)
    s0, e0 = rec.periods["test"]
    inputs = {k: rec.X[..., i] for i, k in enumerate(rec.channels)}
    cat = np.array([0, 1])
    sim = zm.simulate_period(inputs, cat, s0, e0)
    assert np.allclose(np.maximum(sim, 0.0), pred, atol=1e-4, equal_nan=True)


def test_shm_conserves_water():
    P = torch.rand(1, 400) * 10
    T = torch.full((1, 400), 10.0)
    R_ = torch.zeros(1, 400)                        # no radiation: no evaporation
    par = {k: torch.tensor([[float(np.mean(C.RANGES[k]))]]) for k in C.NAMES}
    q, st = C.shm_run(P, T, R_, par, return_states=True)
    storage0 = sum(C.INITIAL.values())
    storage1 = sum(float(v) for v in st.values())
    assert abs(float(P.sum()) + storage0 - float(q.sum()) - storage1) < 1e-2


def test_augmented_record(tmp_path):
    from zoo import augment as AU
    rec = _record(n_sites=2)
    exp = {"out": str(tmp_path)}
    (tmp_path / "exp.json").write_text(json.dumps(exp))
    P, T, R_ = AU._series(rec, ROLES)
    shm = {s: dict(params={k: float(np.mean(C.RANGES[k])) for k in C.NAMES}, kge=0.5) for s in rec.sites}
    AU.params_path(exp).write_text(json.dumps(shm))
    out, sc = AU.record({"exp": str(tmp_path / "exp.json"), "roles": ROLES}, rec)
    assert out.sites == ["s0", "s1", "s0__aug", "s1__aug"]
    assert np.allclose(sc.x_mean, D.Scaler.fit(rec).x_mean)
    tr = rec.mask("train")[:, 0]
    p0, p2 = rec.X[:, 0, 0], out.X[:, 2, 0]
    assert (p2[~tr] == p0[~tr]).all() and (p2[tr] >= p0[tr]).all() and (p2 > p0).any()
    assert np.isnan(out.y[~tr, 2]).all() and (out.y[tr, 2] >= rec.y[tr, 0] - 1e-6).all()
    assert not out.mask("valid")[:, 2:].any()
    assert len(sc.site_std) == 4


def test_lambda_rule():
    from zoo import remedy_sweep as RS
    t = pd.DataFrame(dict(mult=[0, 0, 0, 0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 1, 1, 1, 10, 10, 10],
                          seed=[1, 2, 3] * 5,
                          val_nse=[0.70, 0.72, 0.71, 0.71, 0.71, 0.71, 0.705, 0.70, 0.70, 0.69, 0.69, 0.70, 0.5, 0.5, 0.5]))
    ch = RS.choose(t)
    assert ch["tolerance"] == pytest.approx(0.01)
    assert ch["mult"] == 0.1                         # 0.1: mean 0.7017 >= 0.71 - 0.01; 1: mean 0.6933 < 0.70
