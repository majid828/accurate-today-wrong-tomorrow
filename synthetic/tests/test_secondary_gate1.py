"""Checks of gate1_pipeline/secondary_gate1.py on simulated runs with known answers.

The primary pipeline's inputs come from test_analyse_gate1.write_fake (a small version: 20 catchments,
12 seeds). On top of them the test writes the secondary inputs (extended outcome columns, baseline tables,
daily simulations, a small dataset and an ensemble battery table) built so that each answer is known:
a baseline equal to validation NSE must give exactly the primary rule's estimate; simulations whose
error grows with the latent stress score must make the stress top 5 beat the accuracy top 5 and random
fives; an ensemble with no violations must have a shared part of zero.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate1_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_gate1 as AG        # noqa: E402
import secondary_gate1 as SG      # noqa: E402
import stress_tests as ST         # noqa: E402
from test_analyse_gate1 import write_fake   # noqa: E402

C, N = 20, 12


def test_holm_and_auroc():
    adj = SG.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": np.nan})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    assert np.isnan(adj["d"])
    assert SG.auroc(np.array([1, 2, 3, 4.0]), np.array([0, 0, 1, 1.0])) == 1.0
    assert SG.auroc(np.array([1, 1, 1, 1.0]), np.array([0, 1, 0, 1.0])) == 0.5


def _dataset(root: Path, basins, rng):
    xr = pytest.importorskip("xarray")
    d = pd.date_range("1980-01-01", "2019-12-31")
    doy = d.day_of_year.values
    for sc in ("hist", "S1", "S2", "S3"):
        (root / "primary" / sc / "time_series").mkdir(parents=True, exist_ok=True)
        for b in basins:
            P = rng.gamma(0.6, 5.0, len(d))
            T = 10 + 10 * np.sin(2 * np.pi * doy / 365.25) + rng.normal(0, 2, len(d))
            Q = 1.5 + np.sin(2 * np.pi * doy / 365.25) + 0.3 * rng.standard_normal(len(d))
            xr.Dataset({"prcp": ("date", P), "tmean": ("date", T), "qobs": ("date", Q), "qtrue": ("date", Q)},
                       coords={"date": d}).to_netcdf(root / "primary" / sc / "time_series" / f"{b}.nc")


def _setup(tmp_path: Path):
    rng = np.random.default_rng(5)
    latent = write_fake(tmp_path, delta=0.3, N=N, C=C, local_seeds=N)
    AG.main(tmp_path / "outcomes.csv", tmp_path / "battery", tmp_path / "primary", level=0.95, n_boot=50)
    scores = pd.read_csv(tmp_path / "primary" / "gate1_scores.csv")
    o = pd.read_csv(tmp_path / "outcomes.csv")
    n = len(o)
    o["test_kge"] = o["test_nse"] + rng.normal(0, 0.01, n)
    o["test_rmse"] = 1 - o["test_nse"]
    o["train_wb_error"] = rng.normal(0, 0.05, n)
    for p in ("sim", "true", "obs"):
        for st in ("mean", "p05", "p95"):
            o[f"{p}_{st}"] = 1.0 + rng.normal(0, 0.05, n) if p == "sim" else 1.0
    o.to_csv(tmp_path / "outcomes.csv", index=False)
    basins = sorted(scores["basin"].unique())
    _dataset(tmp_path / "phase0", basins, rng)
    # baselines: grad_norm = -validation NSE, so the input-gradient baseline IS validation NSE
    reg = scores[scores["group"] == "gate1_regional_A"]
    base = pd.DataFrame(dict(run=reg["run"], basin=reg["basin"], grad_norm=-reg["val_nse"],
                             eps_p_model=1.0 + rng.normal(0, 0.1, len(reg)), sens_t_model=rng.normal(0, 0.02, len(reg))))
    (tmp_path / "baselines").mkdir()
    base.to_csv(tmp_path / "baselines" / "all.csv", index=False)
    # simulations: future flow = observed + noise whose size grows with the latent stress score
    (tmp_path / "sims").mkdir()
    dates = pd.date_range("2010-01-01", "2019-12-31")
    obs = {}
    import xarray as xr
    for sc in ("S1", "S2", "S3"):
        obs[sc] = np.stack([xr.open_dataset(tmp_path / "phase0" / "primary" / sc / "time_series" / f"{b}.nc")["qobs"]
                            .sel(date=dates).values for b in basins], 1)
    S_lat = latent[("regional", "A")]["S"]                       # (C, N), larger = worse
    for i in range(N):
        run = reg.loc[reg["seed"] == i + 1, "run"].iloc[0]
        z = dict(basins=np.array(basins), dates_test=dates.values.astype("datetime64[D]").astype(str))
        for sc in ("hist", "S1", "S2", "S3"):
            amp = np.exp(S_lat[:, i])[None, :] if sc != "hist" else 1.0
            ref = obs.get(sc, obs["S1"])
            z[sc] = (ref + 0.3 * amp * rng.standard_normal(ref.shape)).astype(np.float32)
        np.savez_compressed(tmp_path / "sims" / f"{run}.npz", epoch=5, **z)
    # an ensemble battery with no violation at the members' placements: the shared part must be 0
    (tmp_path / "decomp").mkdir()
    b0 = pd.read_csv(sorted((tmp_path / "battery").glob("gate1_regional_A_*.csv"))[0])
    thr = {"T1": ST.T1_BOUND, **ST.DEFAULT_TOL}
    b0 = b0[b0["test"].isin(AG.TEST_FAMILY)].copy()
    b0["value"] = b0["test"].map(thr) - 0.5
    b0["group"], b0["n_members"] = "gate1_regional_A", N
    b0.drop(columns=["run"]).to_csv(tmp_path / "decomp" / "gate1_regional_A.csv", index=False)
    return latent


def test_secondary_end_to_end(tmp_path):
    _setup(tmp_path)
    r = SG.main(tmp_path / "primary", tmp_path / "outcomes.csv", tmp_path / "out", tmp_path / "battery",
                tmp_path / "baselines", tmp_path / "sims", tmp_path / "decomp", tmp_path / "phase0",
                n_boot=200, groups=["gate1_regional_A"])
    comp = r["comparisons"].set_index("comparison")
    prim = AG.main(tmp_path / "outcomes.csv", tmp_path / "battery", tmp_path / "primary2", level=0.95, n_boot=50)
    want = prim["groups"]["gate1_regional_A"]["delta_rho"]
    # 1. a baseline equal to validation NSE reproduces the primary estimate exactly
    assert comp.loc["S vs input_gradient", "est"] == pytest.approx(want, abs=1e-12)
    # 2. every secondary baseline and the selections were computed, with Holm-adjusted p-values
    for name in ("S vs water_balance", "S vs elasticity", "S vs ensemble_deviation", "S_P vs validation NSE",
                 "selection: stress5 - accuracy5", "decomposition: shared part > 0"):
        assert name in comp.index, name
        assert np.isfinite(comp.loc[name, "p_holm"])
    # 3. simulations whose error grows with the stress score: the stress top 5 beats the others
    g = r["result"]["groups"]["gate1_regional_A"]
    m = g["selections_mean_nse"]
    assert m["nse_stress5"] > m["nse_accuracy5"] and m["nse_stress5"] > m["nse_random5_mean"]
    assert comp.loc["selection: stress5 - accuracy5", "est"] > 0
    # 4. an ensemble without violations: shared part 0, so everything is seed-specific
    assert g["decomposition_shared_share"] == 0.0
    assert comp.loc["decomposition: seed_specific part > 0", "est"] > 0
    # 5. the remaining summaries exist
    assert set(g["h1_median_sd_future_nse_by_shift"]) == {"S1", "S2", "S3"}
    assert 0 <= g["auroc_catastrophe"]["S"] <= 1 or np.isnan(g["auroc_catastrophe"]["S"])
    assert "regret_top1" in g and "mixed_model" in g
    assert (tmp_path / "out" / "secondary.json").exists()


def test_mixed_model_fits():
    """The mixed model must fit, not return an error (a local variable named C once shadowed patsy's C())."""
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(0)
    n_cat, K, N = 12, 3, 10
    val = rng.uniform(0.7, 0.9, (n_cat, N))
    S = rng.normal(size=(n_cat, N))
    F = val[:, None, :] - 0.05 * S[:, None, :] - 0.1 * np.arange(K)[None, :, None] + rng.normal(0, 0.02, (n_cat, K, N))
    g = dict(F=F, val=val, S=S, keep=np.ones((n_cat, N), bool), basins=[f"b{c:02d}" for c in range(n_cat)])
    res = SG.mixed_model(g)
    assert "error" not in res, res
    assert res["n"] == n_cat * K * N
    assert res["coef_S_per_sd"] > 0          # more violation, more future error, as built in
    assert res["ci_S"][0] < res["coef_S_per_sd"] < res["ci_S"][1]
