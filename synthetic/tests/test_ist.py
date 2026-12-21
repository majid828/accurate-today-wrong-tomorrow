"""Checks of ist.py, the domain-general stress battery and constraint recipes.

* With the default channels it reproduces the registered stress_tests.run_battery exactly, for correct and
  broken models, and the placements and constants match too.
* With differently named channels (Daymet-style prcp, tmax and tmin) it gives the same values, warming
  both temperature channels.
* The data-derived recipes recover a known runoff ratio, recession time scale and rain sign, and the
  split-half validity check passes on the noise-free synthetic truth's own record.
* The rank score ranks within each site.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generator as G    # noqa: E402
import ist               # noqa: E402
import stress_tests as ST  # noqa: E402

_BUILT = {}


def _built():
    if not _BUILT:
        _BUILT.update(G.build(None, n=6))
    return _BUILT


def _setup(n_cat=3, n_place=4):
    res = _built()
    obs = dict(res["obs"]["primary"]["hist"], Re=res["truth"]["hist"]["Re"])
    const = ST.catchment_constants(obs, res["dates"])
    pl = {}
    for t in ("T1", "T4", "T6", "T6_snowfree", "T7_snowfree", "T7_snowy", "T8"):
        p = ST.placements(t, obs, res["dates"], const, n_place=n_place, seed=1)
        pl[t] = [q if i < n_cat else q[:0] for i, q in enumerate(p)]
    return res, obs, const, pl


def test_same_as_registered_battery():
    res, obs, const, pl = _setup()
    for kw in ({}, {"neg_lobe": 0.5}, {"temp_coef": 0.05, "dry_rise": 0.01}, {"second_hump": 0.3}):
        m = ST.LinearModel(gain=const["rr"].values, tau=const["tau_rec"].values, **kw)
        a = ST.run_battery(m, obs, const, pl)
        b = ist.hydrology_battery(ist.LegacyModel(m), obs, const, pl)
        assert a[["catchment", "t0", "test", "size"]].equals(b[["catchment", "t0", "test", "size"]])
        assert np.array_equal(a["value"].values, b["value"].values), kw


def test_same_placements_and_constants():
    res, obs, const, pl = _setup()
    d = res["dates"]
    tr = np.where(G.period_mask(d, G.TRAIN))[0]
    c2 = ist.site_constants(obs["P"], obs["Q"], tr)
    for col in ("rr", "alpha_small", "p90", "p99", "tau_rec", "H", "q_mean", "maf"):
        assert np.allclose(c2[col].values, const[col].values), col
    start = int(np.argmax(np.asarray(d >= G.TRAIN[0])))
    end = int(np.where(np.asarray(d <= G.VALID[1]))[0][-1]) + 1
    for t in ("T1", "T6_snowfree", "T7_snowy"):
        a = ST.placements(t, obs, d, const, n_place=4, seed=1)
        b = ist.placements(t, obs["P"], obs["T"], obs["Q"], d, const, tr, start, end, n_place=4, seed=1)
        assert all(np.array_equal(x, y) for x, y in zip(a, b)), t


class _Daymet:
    """A legacy model seen through Daymet-style channels: rain 'prcp', temperature = mean of tmax, tmin."""

    def __init__(self, m):
        self.m, self.warmup = m, m.warmup

    def simulate(self, cat, t0, X):
        return self.m.simulate(cat, t0, X["prcp"], (X["tmax"] + X["tmin"]) / 2, X["srad"])


def test_named_channels():
    res, obs, const, pl = _setup()
    m = ST.LinearModel(gain=const["rr"].values, tau=const["tau_rec"].values, temp_coef=0.05)
    a = ist.hydrology_battery(ist.LegacyModel(m), obs, const, pl)
    X = dict(prcp=obs["P"], tmax=obs["T"] + 5, tmin=obs["T"] - 5, srad=obs["Re"])
    ch = ist.Channels(rain="prcp", temp=("tmax", "tmin"), names=("prcp", "tmax", "tmin", "srad"))
    b = ist.hydrology_battery(_Daymet(m), X, const, pl, ch)
    assert np.allclose(a["value"].values, b["value"].values, rtol=1e-12, atol=1e-12)


def test_recipes_on_known_series():
    rng = np.random.default_rng(0)
    n = 6000
    P = rng.gamma(0.5, 8.0, n) * (rng.random(n) < 0.4)
    tau, gain = 20.0, 0.4
    h = np.exp(-np.arange(400) / tau); h *= gain / h.sum()
    Q = np.convolve(P, h)[:n] + 1e-3
    rows = np.arange(400, n)
    c = ist.site_constants(P[:, None], Q[:, None], rows).iloc[0]
    assert abs(c["rr"] - gain) < 0.02
    assert abs(c["tau_rec"] - tau) / tau < 0.1
    T = 10 + rng.normal(0, 3, n)
    years = (np.arange(n) // 365).astype(int)
    s = ist.sign_stability(P, T, Q, rows, years, n_boot=50, lags=60)
    assert s["rain"] == 1


def test_split_half_on_truth():
    res = _built()
    d = res["dates"]
    tr = np.where(G.period_mask(d, G.TRAIN))[0]
    tru = res["truth"]["hist"]
    v = ist.split_half_validity(tru["P"][:, :3], tru["T"][:, :3], tru["Q"][:, :3], d, tr, c_max_margin=0.5, n_boot=30)
    assert v["T1"].all() and v["T4"].all() and v["T3"].all()


def test_rank_score():
    t = pd.DataFrame(dict(catchment=[0, 0, 0, 1, 1, 1], model=[1, 2, 3, 1, 2, 3],
                          T1=[0.0, 1.0, 2.0, 5.0, 5.0, 0.0], T4=[2.0, 1.0, 0.0, 0.0, 1.0, 2.0]))
    s = ist.rank_score(t, ["T1", "T4"])
    assert list(s) == [2.0, 2.0, 2.0, 1.75, 2.25, 2.0]
