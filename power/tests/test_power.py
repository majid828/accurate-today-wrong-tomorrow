"""Checks of the electricity pipeline (run from the repository root: python -m pytest power/tests -q).

* The change-point fit recovers set balance points; the relaxation time of a first-order lag is found.
* A physically sensible demand model (heating and cooling terms of smoothed temperature, rising with larger
  spells, decaying after them, flat when mild) passes every test; one whose demand falls in heat and keeps
  growing violates T7 and T3.
* The shifts: the test seasons are the most extreme ones; masks are disjoint; held-out authorities have no
  training hours; the target is demand over the baseline.
* The informativeness rule counts models as documented.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
import ist                                                                  # noqa: E402
from power import ist_power as IP, splits as SP                             # noqa: E402
from zoo.data import Record                                                 # noqa: E402

SEQ = 336


def _record(S=3, years=5, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=years * 8760, freq="h")
    doy, hod = dates.dayofyear.values, dates.hour.values
    T = np.stack([12 - 12 * np.cos(2 * np.pi * (doy - 15) / 365.25) + 4 * np.sin(2 * np.pi * (hod - 9) / 24)
                  + np.cumsum(rng.normal(0, 0.2, len(dates))) * 0.02 + 3 * s for s in range(S)], 1)
    Ts = pd.DataFrame(T).ewm(halflife=24).mean().values
    D = 1000 * (1 + 0.03 * np.maximum(0, 12 - Ts) + 0.04 * np.maximum(0, Ts - 20)) * (1 + rng.normal(0, 0.01, T.shape))
    X = np.zeros((len(dates), S, 2), np.float32)
    X[..., 0], X[..., 1] = T, np.sin(2 * np.pi * hod / 24)[:, None]
    rec = Record([f"B{s}" for s in range(S)], dates, ["temp", "hour_sin"], X, D.astype(np.float32), np.zeros((S, 1), np.float32),
                 ["a"], {})
    rec.extra["demand"] = D.astype(np.float32)
    return rec


class Physical:
    """Demand over baseline = 1 + heating and cooling terms of the 24 h-smoothed temperature of the window."""

    def __init__(self, warmup=SEQ - 1, sign=1.0, grow=0.0):
        self.warmup, self.sign, self.grow = warmup, sign, grow

    def simulate(self, cat, t0, X):
        T = X["temp"]                                   # (warmup + L, B)
        Ts = pd.DataFrame(T).ewm(halflife=24).mean().values
        heat = np.maximum(0, 12 - Ts) * 0.03
        cool = np.maximum(0, Ts - 20) * 0.04 * self.sign
        drift = self.grow * np.maximum(0, T - T[self.warmup:self.warmup + 1]).cumsum(0) * 1e-3
        return 1 + heat + cool + drift


def test_change_point_and_tau():
    rng = np.random.default_rng(1)
    T = rng.uniform(-10, 35, 3000)
    D = 1 + 0.03 * np.maximum(0, 12 - T) + 0.04 * np.maximum(0, T - 21) + rng.normal(0, 0.005, T.size)
    cp = IP.change_point(T, D)
    assert abs(cp["T_h"] - 12) < 1.5 and abs(cp["T_c"] - 21) < 1.5 and cp["b_h"] > 0 and cp["b_c"] > 0
    rec = _record(S=1)
    tr = np.ones(rec.y.shape, bool)
    c = IP.site_constants(rec.X[..., 0].astype(float), rec.y.astype(float) / 1000, rec.dates, tr)
    assert 6 <= c.loc[0, "tau"] <= 120 and c.loc[0, "H"] <= IP.L


def _setup(rec):
    T = rec.X[..., 0].astype(float)
    y = rec.y.astype(float) / 1000
    tr = np.ones(rec.y.shape, bool)
    const = IP.site_constants(T, y, rec.dates, tr)
    pl = {k: [p[:3] for p in IP.placements(k, T, rec.dates, const, tr, SEQ)] for k in ("heat", "cold", "mild")}
    inputs = {"temp": T, "hour_sin": rec.X[..., 1].astype(float)}
    ch = ist.Channels(rain=None, temp=("temp",), names=("temp", "hour_sin"))
    return inputs, const, pl, ch


def test_physical_model_passes_and_bad_model_fails():
    rec = _record()
    inputs, const, pl, ch = _setup(rec)
    assert all(sum(len(p) for p in pl[k]) > 0 for k in ("heat", "cold", "mild"))
    v = IP.violations(IP.battery(Physical(), inputs, const, pl, ch))
    bad = v[v["violation"] > 1e-9]
    assert bad.empty, bad.groupby("test")["violation"].max()
    vb = IP.violations(IP.battery(Physical(sign=-1.0, grow=1.0), inputs, const, pl, ch))
    worst = vb.groupby("test")["violation"].max()
    assert worst["T7_heat"] > 0 and worst["T3_regrow"] > 0


def test_extreme_seasons_and_regions():
    rec = _record(S=5, years=6, seed=2)
    rng = np.random.default_rng(3)
    for i in range(5):                                         # make 2019's summer the hottest everywhere
        m = (rec.dates.year == 2019) & np.isin(rec.dates.month, [6, 7, 8])
        rec.X[m, i, 0] += 4 + rng.random()
    r = SP.apply(rec, "extreme_seasons")
    assert set(r.extra["split_info"]["summer"].values()) == {2019}
    m = {k: r.mask(k) for k in ("train", "valid", "test")}
    assert not (m["train"] & m["valid"]).any() and not (m["train"] & m["test"]).any() and not (m["valid"] & m["test"]).any()
    assert np.allclose(np.nanmean(r.y[m["train"]]), 1.0, atol=0.2)
    rec2 = _record(S=5, years=4, seed=4)
    r2 = SP.apply(rec2, "held_out_regions")
    test_sites = [r2.sites.index(s) for s in r2.extra["split_info"]["test"]]
    assert len(test_sites) == 2 and not r2.mask("train")[:, test_sites].any()


def test_informativeness_rule():
    def tab(frac):
        n = 100
        return pd.DataFrame(dict(catchment=0, t0=np.arange(n), test="T6", family="T6",
                                 violation=(np.arange(n) < frac * n).astype(float)))
    tables = {f"m{i}": tab(0.10 if i == 0 else 0.0) for i in range(10)}
    out = IP.informative(tables, [f"m{i}" for i in range(10)])
    assert out["share"]["T6"] == pytest.approx(0.1) and "T6" in out["kept"]
    tables["m0"] = tab(0.02)
    assert "T6" not in IP.informative(tables, [f"m{i}" for i in range(10)])["kept"]
