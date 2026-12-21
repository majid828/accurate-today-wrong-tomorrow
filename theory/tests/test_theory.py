"""Checks of the theory experiments (python -m pytest theory/tests -q).

* E2: Proposition 2's three terms add up to the simulated out-of-distribution error, the variance shares
  add up to 1, and with a band-limited training input the off-support term dominates.
* E3: a correct linear model gets no certificate; a model with a negative lobe gets a sign certificate,
  and the search confirms it (C <= W_search).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
from theory import linear_suite as LS   # noqa: E402


def test_linear_suite(tmp_path):
    r = LS.main(tmp_path, n_models=60)
    assert r["decomposition_max_relative_error"] < 0.03
    s = r["variance_share"]
    assert abs(sum(s.values()) - 1) < 1e-9
    assert r["H3_off_support_share_at_least_half"]


def test_certificates_on_linear_models():
    pytest.importorskip("cma")
    import generator as G
    import ist
    import stress_tests as ST
    from theory import certificates as CE
    res = G.build(None, n=4)
    truth = ST.HBVTruth(res["cats"], res["truth"]["hist"]["states"])
    forcing = res["truth"]["hist"]
    obs = dict(res["obs"]["primary"]["hist"], Re=forcing["Re"])
    const = ST.catchment_constants(obs, res["dates"])
    pl = ST.placements("T1", obs, res["dates"], const, n_place=3, seed=1)
    places = CE.pick_places(pl, 4)
    inputs = {"P": obs["P"], "T": obs["T"], "Re": obs["Re"]}
    good = ist.LegacyModel(ST.LinearModel(gain=const["rr"].values, tau=const["tau_rec"].values))
    bad = ist.LegacyModel(ST.LinearModel(gain=const["rr"].values, tau=const["tau_rec"].values, neg_lobe=0.5))
    a = CE.run(good, inputs, "P", truth, forcing, const, places, evals=120)
    b = CE.run(bad, inputs, "P", truth, forcing, const, places, evals=120)
    assert a["qualifies"].all() and b["qualifies"].all()          # linear models pass the linearity check
    assert (a["C_sign"] == 0).all()
    assert (b["C_sign"] > 0).all() and b["confirmed"].all()
