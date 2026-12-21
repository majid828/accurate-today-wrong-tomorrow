"""Inputs of Fig. 1b-c: two equally accurate seeds of one configuration in one catchment, rerun on a small
rain pulse and on a warm spell, with their streamflow under shift S1.

The choice is fixed here, before the Gate 1 results:
* group: regional configuration A (`--group`);
* catchment: the one where the across-seed SD of S1 NSE among the equally accurate seeds is largest (within
  0.02 of the best validation NSE, all seeds where fewer than 10 are, as in the Gate 1 rule);
* seeds: among pairs of those seeds whose validation NSE differs by at most 0.005 (else the closest pair),
  the pair with the largest difference in S1 NSE;
* placements: that catchment's first T1 placement (small pulse, alpha_small) and its first T7_snowfree
  placement (+3 C for 10 days; T7_snowy if it has none), as in the battery;
* hydrograph window: the 365 days of the S1 test period where the two seeds differ most (sum of squared
  differences of 365-day windows starting on 1 October).

    python -m figures.exemplar --scores results/gate1/primary/gate1_scores.csv --runs <run_dir> \
        --sims <sims dir> --phase0 <phase0> --kind nh --out results/gate1/exemplar.npz
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "synthetic", ROOT / "synthetic" / "gate1_pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

KEEP_WITHIN, MIN_KEEP, PAIR_WITHIN, WINDOW = 0.02, 10, 0.005, 365


def choose(scores: pd.DataFrame, group: str) -> tuple[str, list[str], pd.DataFrame]:
    g = scores[scores["group"] == group].copy()
    best = g.groupby("basin")["val_nse"].transform("max")
    within = g["val_nse"] >= best - KEEP_WITHIN
    few = within.groupby(g["basin"]).transform("sum") < MIN_KEEP
    k = g[within | few]
    sd = k.groupby("basin")["nse_S1"].std().dropna()
    if sd.empty:
        raise SystemExit(f"no catchment with two equally accurate seeds in {group}")
    basin = sd.idxmax()
    b = k[k["basin"] == basin].reset_index(drop=True)
    pairs = [(i, j) for i, j in itertools.combinations(range(len(b)), 2)]
    close = [p for p in pairs if abs(b.loc[p[0], "val_nse"] - b.loc[p[1], "val_nse"]) <= PAIR_WITHIN]
    if not close:
        close = [min(pairs, key=lambda p: abs(b.loc[p[0], "val_nse"] - b.loc[p[1], "val_nse"]))]
    i, j = max(close, key=lambda p: abs(b.loc[p[0], "nse_S1"] - b.loc[p[1], "nse_S1"]))
    pick = b.loc[[i, j]].sort_values("nse_S1", ascending=False)       # first: the seed that does better under S1
    return basin, list(pick["run"]), pick


def models(kind: str, runs: list[str], run_dir: Path, phase0: Path, noise: str, device: str):
    import pickle
    if kind == "nh":
        import ist
        from nh_wrapper import NHModel, inputs_from_dataset
        basins = (phase0 / "basins_all.txt").read_text().split()
        raw = inputs_from_dataset(phase0 / noise / "hist", basins=basins)
        inputs = {"P": raw["P"], "T": raw["T"], "Re": raw["Re"]}
        ms = [ist.LegacyModel(NHModel(run_dir / r, basins=basins, device=device, cache_size=0)) for r in runs]
        ch = ist.Channels()
        const = pd.read_csv(phase0 / f"const_{noise}.csv", index_col=0)
        with open(phase0 / f"placements_{noise}.pkl", "rb") as f:
            pl = pickle.load(f)
        return ms, inputs, const, pl, ch, basins
    from zoo.adapters import Synthetic
    from zoo.wrapper import ZooModel
    inputs, const, pl, ch, basins = Synthetic(str(phase0), noise).battery_setup()
    ms = [ZooModel(run_dir / r, sites=basins, device=device, cache_size=0) for r in runs]
    return ms, inputs, const, pl, ch, basins


def responses(ms, inputs, const, pl, ch, c: int) -> dict:
    import ist
    L = ist.L_MAX if hasattr(ist, "L_MAX") else 730
    out = {}
    t1 = pl["T1"][c]
    if len(t1):
        t0 = np.array([int(t1[0])])
        amt = const["alpha_small"].values

        def add(X, w, cc):
            X[ch.rain][w] += amt[cc]
        out["pulse"] = np.stack([np.subtract(*ist.paired_runs(m, inputs, np.array([c]), t0, L, add, ch.names)[::-1])[:, 0]
                                 for m in ms], 1)
        out["pulse_alpha"], out["pulse_t0"] = float(amt[c]), int(t0[0])
    for key in ("T7_snowfree", "T7_snowy"):
        p = pl.get(key, [[]] * (c + 1))[c]
        if len(p):
            t0 = np.array([int(p[0])])

            def warm(X, w, cc):
                for k in ch.temp:
                    X[k][w:w + 10] += 3.0
            out["warm"] = np.stack([np.subtract(*ist.paired_runs(m, inputs, np.array([c]), t0, L, warm, ch.names)[::-1])[:, 0]
                                    for m in ms], 1)
            out["warm_test"], out["warm_t0"] = key, int(t0[0])
            break
    return out


def hydrograph(runs: list[str], basin: str, sims: Path, phase0: Path, noise: str) -> dict:
    import xarray as xr
    sim, dates = [], None
    for r in runs:
        z = np.load(sims / f"{r}.npz")
        i = list(z["basins"]).index(basin)
        sim.append(z["S1"][:, i].astype(float))
        dates = pd.to_datetime(z["dates_test"])
    sim = np.stack(sim, 1)
    ds = xr.open_dataset(phase0 / noise / "S1" / "time_series" / f"{basin}.nc")
    obs = ds["qobs"].sel(date=dates).values.astype(float)
    starts = [k for k in range(len(dates) - WINDOW + 1) if dates[k].month == 10 and dates[k].day == 1] or [0]
    diff = (sim[:, 0] - sim[:, 1]) ** 2
    k = max(starts, key=lambda s: np.nansum(diff[s:s + WINDOW]))
    sl = slice(k, k + WINDOW)
    return dict(dates=dates[sl].values.astype("datetime64[D]").astype(str), sim_S1=sim[sl], obs_S1=obs[sl])


def main(scores: Path, run_dir: Path, sims: Path, phase0: Path, out: Path, kind: str = "nh",
         group: str = "gate1_regional_A", noise: str = "primary", device: str = "cpu") -> dict:
    sc = pd.read_csv(scores, dtype={"basin": str})
    basin, runs, pick = choose(sc, group)
    ms, inputs, const, pl, ch, basins = models(kind, runs, Path(run_dir), Path(phase0), noise, device)
    c = basins.index(basin)
    res = dict(basin=basin, runs=np.array(runs), group=group, val_nse=pick["val_nse"].values,
               nse_S1=pick["nse_S1"].values, S=pick["S"].values if "S" in pick else np.full(2, np.nan),
               T1_returned=pick["T1_returned"].values if "T1_returned" in pick else np.full(2, np.nan))
    res.update(responses(ms, inputs, const, pl, ch, c))
    res.update(hydrograph(runs, basin, Path(sims), Path(phase0), noise))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **res)
    print(f"{basin}: {runs[0]} (S1 NSE {res['nse_S1'][0]:.2f}) and {runs[1]} (S1 NSE {res['nse_S1'][1]:.2f}), "
          f"validation NSE {res['val_nse'][0]:.3f} and {res['val_nse'][1]:.3f} -> {out}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path, help="folder holding the trained runs")
    ap.add_argument("--sims", required=True, type=Path, help="folder of <run>.npz simulations")
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--kind", choices=["nh", "zoo"], default="nh")
    ap.add_argument("--group", default="gate1_regional_A")
    ap.add_argument("--noise", default="primary")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    main(a.scores, a.runs, a.sims, a.phase0, a.out, a.kind, a.group, a.noise, a.device)
