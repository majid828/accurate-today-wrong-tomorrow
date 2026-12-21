"""End-to-end check of gate1_pipeline/analyse_gate1.py on simulated runs with a known effect.

Seed-level validation NSE, stress violations and future NSE are drawn from oc_simulation's factor model and
written out as the files the real pipeline produces (evaluate_shifts.py outcomes and one run_battery.py
table per run). Every family's violation is the same increasing function of the latent stress score, so
the rank-mean score equals the latent score's rank, and the script's point estimate must equal
oc_simulation.analyse on the latent arrays exactly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate1_pipeline"))
import analyse_gate1 as AG     # noqa: E402
import oc_simulation as OC     # noqa: E402
import stress_tests as ST      # noqa: E402

THR = {"T1": ST.T1_BOUND, **ST.DEFAULT_TOL}
ROWS = [("T1", "small"), ("T4", "small"), ("T4", "p90"), ("T3_end", "small"), ("T3_end", "p90"),
        ("T6_snowfree", "120d"), ("T7_snowfree", "+3C"), ("T7_snowy", "+3C"), ("T8", "p90"),
        ("T3_growth", "small"), ("T6", "120d")]          # the last two are not scored: they must be ignored


def write_fake(folder: Path, delta: float, rho_val=0.3, icc=0.2, N=40, C=100, seed=0, local_seeds=12):
    rng = np.random.default_rng(seed)
    cal = OC.calibrate(rho_val, delta, N)
    basins = [f"syn{c:03d}" for c in range(C)]
    out_rows, latent = [], {}
    (folder / "battery").mkdir(parents=True, exist_ok=True)
    groups = [("regional", cfg, N) for cfg in "AB"] + [("local", cfg, local_seeds) for cfg in "AB"]
    for setting, cfg, n in groups:
        Cg = C if setting == "regional" else 5
        d = OC.draw(rng, Cg, n, *cal, icc=icc)
        latent[(setting, cfg)] = d
        for i in range(n):
            for c in range(Cg):
                b = basins[c]
                run = (f"gate1_regional_{cfg}_seed{i + 1:03d}_2112_120000" if setting == "regional"
                       else f"gate1_local_{b}_{cfg}_seed{i + 1:03d}_2112_120000")
                for k, sc in enumerate(("S1", "S2", "S3")):
                    out_rows.append(dict(run=run, epoch=5, basin=b, scenario=sc, val_nse=d["val"][c, i],
                                         test_nse=d["F"][c, k, i]))
                out_rows.append(dict(run=run, epoch=5, basin=b, scenario="hist", val_nse=d["val"][c, i], test_nse=0.8))
        # one battery table per run, two placements per test; violation = exp(latent S), same for all tests
        runs = sorted({r["run"] for r in out_rows if f"_{cfg}_" in r["run"] and setting in r["run"]})
        for run in runs:
            i = int(run.split("_seed")[1][:3]) - 1
            cs = range(Cg) if setting == "regional" else [basins.index(run.split("_")[2])]
            rows = []
            for c in cs:
                v = float(np.exp(d["S"][c, i]))
                for t, size in ROWS:
                    for t0 in (100, 200):
                        rows.append(dict(run=run, catchment=c, t0=t0, test=t, size=size, value=THR[t] + v,
                                         basin=basins[c]))
            pd.DataFrame(rows).to_csv(folder / "battery" / f"{run}.csv", index=False)
    pd.DataFrame(out_rows).to_csv(folder / "outcomes.csv", index=False)
    return latent


def check(folder: Path, delta: float, oc_summary: Path, n_boot=2000, seed=0):
    latent = write_fake(folder, delta, seed=seed)
    r = AG.main(folder / "outcomes.csv", folder / "battery", folder / "result", oc_csv=oc_summary, n_boot=n_boot)
    d = latent[("regional", "A")]
    want = OC.analyse(dict(val=d["val"], S=d["S"], Snm=d["S"], F=d["F"]), 0, np.random.default_rng(1))
    got = r["groups"]["gate1_regional_A"]
    return r, want, got


def test_null_fails_and_estimates_match(tmp_path):
    oc = Path(__file__).resolve().parents[1] / "results" / "oc_results.csv"
    r, want, got = check(tmp_path, 0.0, oc)
    assert abs(got["delta_rho"] - want["est"]) < 1e-12
    assert abs(got["claimA_delta_rho_Snm_S1S2"] - want["est_s12"]) < 1e-12   # S_nm = S here
    assert r["decisions"]["gate1_regional"]["rule_outcome"] == "fail"


def test_real_effect_passes(tmp_path):
    oc = Path(__file__).resolve().parents[1] / "results" / "oc_results.csv"
    r, want, got = check(tmp_path, 0.3, oc)
    assert abs(got["delta_rho"] - want["est"]) < 1e-12
    assert r["decisions"]["gate1_regional"]["rule_outcome"] == "pass"
    assert r["decisions"]["gate1_regional"]["claim"] == "A"
