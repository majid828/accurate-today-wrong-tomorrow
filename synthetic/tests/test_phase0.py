"""Checks of the Phase 0 code, runnable with pytest from the phase0 folder (`python -m pytest tests -q`).

They are quick (about a minute) and need only numpy, pandas and scipy, so they can run on the cluster
before any training: the generator conserves water, the decision-rule simulation's rank correlation and
calibration are right, and the stress tests pass a correct model and catch a broken one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generator as G       # noqa: E402
import oc_simulation as OC  # noqa: E402
import stress_tests as ST   # noqa: E402

_BUILT = {}


def _built():
    if not _BUILT:
        _BUILT.update(G.build(None))
    return _BUILT


def test_water_balance():
    res = _built()
    par = G.params_of(res["cats"])
    for sc, tr in res["truth"].items():
        err = G.water_balance_error(par, tr["P"], tr["T"], tr["Re"])
        assert np.nanmax(np.abs(err)) < 1e-10, sc


def test_weighted_spearman_matches_scipy():
    rng = np.random.default_rng(3)
    X, Y = rng.standard_normal((1, 15)), rng.standard_normal((1, 15))
    W = rng.integers(0, 4, size=(1, 1, 15)).astype(float)
    W[0, 0, :3] = np.maximum(W[0, 0, :3], 1)
    got = OC._wcorr(OC._midranks(X, W), OC._midranks(Y, W), W)[0, 0]
    rep = W[0, 0].astype(int)
    want = spearmanr(np.repeat(X[0], rep), np.repeat(Y[0], rep)).correlation
    assert abs(got - want) < 1e-12


def test_calibration_hits_targets():
    r_vg, r_sg, r_ng = OC.calibrate(0.3, 0.3, 20)
    rv, rs = OC.expected_rhos(r_vg, r_sg, 20, C=20000, seed=5)
    rv2, rn = OC.expected_rhos(r_vg, r_ng, 20, C=20000, seed=6)
    assert abs(rv - 0.3) < 0.01 and abs(rs - 0.6) < 0.01 and abs(rn - 0.3) < 0.01


def _small_battery(model, n_cat=3, n_place=5):
    res = _built()
    obs = dict(res["obs"]["primary"]["hist"], Re=res["truth"]["hist"]["Re"])
    const = ST.catchment_constants(obs, res["dates"])
    pl = {}
    for t in ("T1", "T4", "T6", "T6_snowfree", "T7_snowfree", "T7_snowy", "T8"):
        p = ST.placements(t, obs, res["dates"], const, n_place=n_place, seed=1)
        pl[t] = [q if i < n_cat else q[:0] for i, q in enumerate(p)]
    tab = ST.run_battery(model(const), obs, const, pl)
    return ST.violations(tab, const, t1_margin=1.0)


def test_correct_linear_model_passes_t4_t8_t3end():
    v = _small_battery(lambda c: ST.LinearModel(gain=c["rr"].values, tau=c["tau_rec"].values))
    for t in ("T4", "T8", "T3_end"):
        assert v.loc[v["test"] == t, "passed"].all(), t


def test_negative_lobe_fails_t4():
    v = _small_battery(lambda c: ST.LinearModel(gain=c["rr"].values, tau=c["tau_rec"].values, neg_lobe=0.5))
    assert v.loc[v["test"] == "T4", "passed"].mean() < 0.5
