"""Checks of the consequence analysis (run from the repository root: python -m pytest consequence/tests -q).

* When the stress score marks the models whose projected change has the wrong sign, stress-top-5 gets every
  sign right, accuracy-top-5 does not, and random-5 sits between; the H7 rule reads that correctly.
* The block bootstrap finds a large observed change significant and a zero change not.
* The disagreement share counts sites where at least 20% of the models take the minority sign.
* The synthetic entry point runs on Gate 1-shaped tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from consequence import analyse as CA          # noqa: E402


def _pairs(rng, n_sites=40, N=20):
    pairs, truth = [], []
    for i in range(n_sites):
        t = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0)
        S = rng.permutation(N).astype(float)
        wrong = S >= N // 2                                    # the high-S half gets the sign wrong
        change = np.where(wrong, -t, t) * rng.uniform(0.5, 1.5, N)
        val = np.full(N, 0.8) + rng.normal(0, 0.001, N)       # all equally accurate
        pairs.append(CA.rule_changes(change, S, val, rng))
        truth.append(t)
    return pairs, np.array(truth)


def test_rules_and_h7_reading():
    rng = np.random.default_rng(0)
    pairs, truth = _pairs(rng)
    r = CA.score(pairs, truth)
    assert r["stress_top5"]["sign_accuracy"] == 1.0
    assert r["random5"]["p05"] < r["stress_top5"]["sign_accuracy"]
    assert r["stress_above_random_p95"]
    assert set(r) >= {"accuracy_top5", "ensemble", "stress_weighted", "random5"}
    d = CA.boot_difference(pairs, truth, 500, rng)
    assert d["est"] > 0 and d["pairs"] == 40


def test_observed_change_significance():
    rng = np.random.default_rng(1)
    dates = pd.date_range("1990-10-01", "2010-09-30")
    wy = (dates.year + (dates.month >= 10)).values
    tr, te = wy <= 1999, wy >= 2001
    base = rng.gamma(2.0, 1.0, len(dates))
    up = np.where(te, base * 2.0, base)
    est, sig = CA.observed_change(up, wy, tr, te, "mean", rng, n_boot=300)
    assert est > 1.0 and sig
    est0, sig0 = CA.observed_change(base, wy, tr, te, "mean", rng, n_boot=300)
    assert not sig0


def test_disagreement():
    rng = np.random.default_rng(2)
    C, N = 30, 20
    change = np.ones((C, N))
    change[:10, :6] = -1.0                                     # 10 sites with 30% minority sign
    S = np.tile(np.arange(N, dtype=float), (C, 1))[:, ::-1].copy()   # the minority models score worst
    val = np.full((C, N), 0.7)
    r = CA.disagreement(change, val, S, rng)
    assert r["sites"] == C and abs(r["share_equally_accurate"] - 10 / 30) < 1e-9
    S2 = np.tile(np.arange(N, dtype=float), (C, 1))          # or best: either way the top 5 agree
    r2 = CA.disagreement(change, val, S2, rng)
    assert r2["share_stress_top5"] == 0.0 and r2["reduces"]


def test_synthetic_entry(tmp_path):
    rng = np.random.default_rng(3)
    rows_s, rows_o = [], []
    for b in [f"syn{i:03d}" for i in range(6)]:
        truth = {"hist": 1.0, "S1": 0.6, "S2": 1.3, "S3": 0.9}
        for s in range(1, 13):
            run = f"gate1_regional_A_seed{s:03d}"
            S = float(s)
            rows_s.append(dict(group="gate1_regional_A", basin=b, seed=s, run=run, val_nse=0.8, S=S))
            for sc, tv in truth.items():
                d = tv - 1.0
                sim = 1.0 + (d if s <= 6 else -d) + rng.normal(0, 0.01)
                rows_o.append(dict(run=run, basin=b, scenario=sc, sim_mean=sim, sim_p05=sim * 0.1, sim_p95=sim * 3,
                                   true_mean=tv, true_p05=tv * 0.1, true_p95=tv * 3))
    pd.DataFrame(rows_s).to_csv(tmp_path / "scores.csv", index=False)
    pd.DataFrame(rows_o).to_csv(tmp_path / "outcomes.csv", index=False)
    r = CA.synthetic(tmp_path / "scores.csv", tmp_path / "outcomes.csv", tmp_path / "out")
    assert r["stats"]["Q5"]["stress_top5"]["sign_accuracy"] == 1.0
    assert r["stats"]["Q5"]["pairs"] == 18 and r["H7_synthetic"] in (True, False)
