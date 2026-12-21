"""Gate 2: the stress score against validation NSE on the four CAMELS-US splits (seed sets of LSTM A).

    python -m camels.analyse_gate2 --experiments ~/camels_runs/exp_dsst.json ... --level 0.95 --out gate2_result/

Each experiment (one per split, zoo/jobs.py outputs) holds 40 seeds of LSTM configuration A. For each split:

  scores      battery violations with the split's data-derived c_max for T1 and its validity exclusions
              (camels/validity.py); S, S_P and S_nm (pairings of DECISIONS_phase3-6.md, section 3) as
              rank-means across seeds within each basin.
  humid_arid  the arid test basins have no training data, so the score, validation NSE and the baselines
              that need training data are the model's values over the humid training basins (mean of
              violations, median of NSE) and are the same at every test basin.
  rule        H2 holds in a split if delta rho (S minus validation NSE, mean over test basins of within-basin
              Spearman correlations with test NSE, crossed bootstrap 2,000 replicates) is at least 0.2 and
              its one-sided bootstrap p-value (share of replicates <= 0), Holm-adjusted over the 4 splits,
              is below (1 - level) / 2, i.e. the CI is above 0 after correction.
  gate        passes if H2 holds in at least 2 splits. Claim A if S_nm beats validation NSE with its CI above
              0, pooled over the splits where H2 holds; otherwise claim B. Under claim B the paper stays on
              the NMI track only if S beats the elasticity baseline, pooled over the same splits. If S beats
              the elasticity baseline in at least 2 splits, the paper may say it beats current practice.
  baselines   per split, with Holm: water balance, input gradient, elasticity, ensemble deviation,
              agreement-on-the-line (ALine-D; not in humid_arid, which has no in-distribution labels at the
              test basins) and MC-dropout spread; S_P against validation NSE.
Writes gate2_decision.json and gate2_comparisons.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
sys.path.insert(0, str(ROOT / "synthetic" / "gate1_pipeline"))
import ist                                                   # noqa: E402
import oc_simulation as OC                                   # noqa: E402
from analyse_gate1 import rank_mean                          # noqa: E402
from secondary_gate1 import boot_p, delta_rho, holm         # noqa: E402

SNM = {"dsst": ist.SCORES["nm_warming"], "humid_arid": ist.SCORES["nm_warming"],
       "extremes": ist.SCORES["nm_extremes"], "prepost": ist.SCORES["nm_prepost"]}
FAMS = ["T1", "T3", "T4", "T6", "T7", "T8", "T3s", "T4s"]



def _drho(a, b, F, keep, n_boot, rng, level):
    """delta_rho over every shift of F (one per CAMELS-US split; Gate 1's default is its three shifts)."""
    return delta_rho(a, b, F, keep, n_boot, rng, level, tuple(range(F.shape[1])))

def family_table(exp: dict, ad) -> pd.DataFrame:
    const = pd.read_csv(Path(ad.constraints) / f"const_{ad.split}.csv", index_col=0)
    excl = ad.exclusions()[["catchment", "family"]]
    out = []
    for f in sorted((Path(exp["out"]) / "battery").glob("*.csv")):
        df = pd.read_csv(f, dtype={"basin": str})
        run = df["run"].iloc[0]
        v = ist.violations(df, const, use_c_max=True)
        fm = ist.family_means(v.assign(model=run), by=("model", "catchment"), exclude=excl)
        fm["basin"] = df.groupby("catchment")["basin"].first().reindex(fm["catchment"]).values
        out.append(fm.rename(columns={"model": "run"}))
    return pd.concat(out, ignore_index=True)


def _seed(run: str) -> int:
    return int(run.split("_seed")[1][:3])


def split_arrays(exp: dict, ad) -> dict:
    """C test basins x N seeds arrays for one split."""
    out = Path(exp["out"])
    o = pd.read_csv(out / "outcomes.csv", dtype={"basin": str})
    o = o.assign(seed=o["run"].map(_seed))
    fam = family_table(exp, ad).assign(seed=lambda d: d["run"].map(_seed))
    test = o[(o["scenario"] == ad.split) & (o["n_test"] > 0)]
    tb = sorted(test["basin"].unique())
    seeds = sorted(o["seed"].unique())
    F = test.pivot_table(index="basin", columns="seed", values="test_nse").reindex(index=tb, columns=seeds).values
    hist = o[o["scenario"] == "hist"]
    spatial = ad.split == "humid_arid"
    vfam = fam.copy()
    if spatial:            # model-level values over the training basins, the same at every test basin
        trb = sorted(hist.dropna(subset=["val_nse"])["basin"].unique())
        val1 = hist[hist["basin"].isin(trb)].groupby("seed")["val_nse"].median().reindex(seeds).values
        val = np.repeat(val1[None], len(tb), 0)
        fm1 = fam[fam["basin"].isin(trb)].groupby("seed")[[c for c in FAMS if c in fam]].mean().reindex(seeds)
        V = {f: np.repeat(fm1[f].values[None], len(tb), 0) for f in fm1.columns}
        wb1 = hist[hist["basin"].isin(trb)].groupby("seed")["train_wb_error"].apply(lambda x: np.nanmedian(np.abs(x)))
        wb = np.repeat(wb1.reindex(seeds).values[None], len(tb), 0)
    else:
        val = hist.pivot_table(index="basin", columns="seed", values="val_nse").reindex(index=tb, columns=seeds).values
        V = {f: vfam.pivot_table(index="basin", columns="seed", values=f).reindex(index=tb, columns=seeds).values
             for f in FAMS if f in vfam}
        wb = np.abs(hist.pivot_table(index="basin", columns="seed", values="train_wb_error").reindex(index=tb, columns=seeds).values)
    d = dict(basins=tb, seeds=seeds, val=val, F=F[:, None, :], V=V, spatial=spatial, wb=wb)
    d["S"] = rank_mean(V, ist.SCORES["S"])
    d["SP"] = rank_mean(V, ist.SCORES["SP"])
    d["Snm"] = rank_mean(V, SNM[ad.split])
    d["keep"] = OC.kept_mask(val)
    return d


def baseline_arrays(exp: dict, ad, d: dict) -> dict:
    """Each baseline (C, N), oriented larger = better; NaN where it does not apply."""
    out = Path(exp["out"])
    tb, seeds = d["basins"], d["seeds"]
    res = {"water_balance": -d["wb"]}
    bdir = out / "baselines"
    if any(bdir.glob("*.csv")):
        b = pd.concat([pd.read_csv(f, dtype={"basin": str}) for f in bdir.glob("*.csv")]).assign(seed=lambda x: x["run"].map(_seed))
        if d["spatial"]:
            g = b.groupby("seed")["grad_norm"].mean().reindex(seeds).values
            res["input_gradient"] = -np.repeat(g[None], len(tb), 0)
        else:
            res["input_gradient"] = -b.pivot_table(index="basin", columns="seed", values="grad_norm").reindex(index=tb, columns=seeds).values
        res["elasticity"] = -elasticity_distance(ad, b, tb, seeds, d["spatial"])
    mdir = out / "mcdropout"
    if any(mdir.glob("*.csv")):
        m = pd.concat([pd.read_csv(f, dtype={"basin": str}) for f in mdir.glob("*.csv")]).assign(seed=lambda x: x["run"].map(_seed))
        m = m[m["scenario"] == ad.split]
        res["mc_dropout"] = -m.pivot_table(index="basin", columns="seed", values="mc_rel_sd").reindex(index=tb, columns=seeds).values
    sims = _load_sims(out, d)
    if sims is not None:
        res["ensemble_deviation"] = -sims["deviation"]
        if not d["spatial"]:
            res["aline"] = sims["aline"]
    return res


def elasticity_distance(ad, b: pd.DataFrame, tb, seeds, spatial: bool) -> np.ndarray:
    from camels.data import RAIN, TEMPS
    rec = ad.record()
    tr = rec.mask("train")
    P = rec.X[..., rec.channels.index(RAIN)]
    T = rec.X[..., [rec.channels.index(k) for k in TEMPS]].mean(-1)
    wy = rec.dates.year + (rec.dates.month >= 10)
    obs = {}
    sites = [s for s in rec.sites if tr[:, rec.sites.index(s)].any()]
    for s in sites:
        i = rec.sites.index(s)
        df = pd.DataFrame({"P": P[:, i], "T": T[:, i], "Q": rec.y[:, i], "wy": wy})[tr[:, i]].groupby("wy").mean().dropna()
        if len(df) < 6:
            continue
        x1 = (df["P"] - df["P"].mean()) / df["P"].mean(); x2 = df["T"] - df["T"].mean()
        y = (df["Q"] - df["Q"].mean()) / df["Q"].mean()
        X = np.column_stack([np.ones(len(df)), x1, x2])
        beta, *_ = np.linalg.lstsq(X, y.values, rcond=None)
        r = y.values - X @ beta
        se = np.sqrt(np.diag(r @ r / max(len(df) - 3, 1) * np.linalg.inv(X.T @ X)))
        obs[s] = (beta[1], beta[2], se[1], se[2])
    b = b[b["basin"].isin(obs)]
    e = np.array([obs[s] for s in b["basin"]])
    dist = np.sqrt(((b["eps_p_model"].values - e[:, 0]) / e[:, 2]) ** 2 + ((b["sens_t_model"].values - e[:, 1]) / e[:, 3]) ** 2)
    b = b.assign(dist=dist)
    if spatial:
        g = b.groupby("seed")["dist"].median().reindex(seeds).values
        return np.repeat(g[None], len(tb), 0)
    return b.pivot_table(index="basin", columns="seed", values="dist").reindex(index=tb, columns=seeds).values


def _load_sims(out: Path, d: dict) -> dict | None:
    from zoo.aline import aline_d
    o = pd.read_csv(out / "outcomes.csv", dtype={"basin": str})
    runs = {_seed(r): r for r in o["run"].unique()}
    if not all((out / "sims" / f"{runs[s]}.npz").exists() for s in d["seeds"] if s in runs):
        return None
    Z = {s: np.load(out / "sims" / f"{runs[s]}.npz", allow_pickle=False) for s in d["seeds"]}
    split = [k for k in Z[d["seeds"][0]].files if k not in ("basins", "epoch", "train", "dates_train", "valid",
                                                             "dates_valid", "dates_test", "hist")][0]
    basins = list(Z[d["seeds"][0]]["basins"])
    C, N = len(d["basins"]), len(d["seeds"])
    dev, al = np.full((C, N), np.nan), np.full((C, N), np.nan)
    for c, bsn in enumerate(d["basins"]):
        j = basins.index(bsn)
        Y = np.stack([Z[s][split][:, j] for s in d["seeds"]])
        keep = d["keep"][c]
        med = np.nanmedian(Y[keep], 0)
        dev[c] = np.sqrt(np.nanmean((Y - med) ** 2, 1)) / max(np.nanstd(med), 1e-9)
        if not d["spatial"]:
            Vp = np.stack([Z[s]["valid"][:, j] for s in d["seeds"]])
            obs_v = d.get("obs_valid", {}).get(bsn)
            if obs_v is not None:
                al[c] = aline_d(Vp, Y, obs_v)
    return dict(deviation=dev, aline=al)


def main(exp_paths: list[Path], level: float, out_dir: Path, n_boot: int = 2000, seed: int = 2030) -> dict:
    from zoo import adapters
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    per, comps, arrays = {}, [], {}
    for p in exp_paths:
        exp = json.loads(Path(p).read_text())
        ad = adapters.load(exp)
        d = split_arrays(exp, ad)
        if not d["spatial"]:
            rec = ad.record()
            vo = rec.obs("valid")
            d["obs_valid"] = {b: vo[:, rec.sites.index(b)] for b in d["basins"]}
        arrays[ad.split] = d
        r = _drho((d["S"], -1.0), (d["val"], 1.0), d["F"], d["keep"], n_boot, rng, level)
        r["p_one_sided"] = _one_sided(d, rng, n_boot, level)
        per[ad.split] = dict(basins=len(d["basins"]), seeds=len(d["seeds"]), S_vs_val=r)
        fam = {}
        for name, b in baseline_arrays(exp, ad, d).items():
            if np.isfinite(b).any():
                rb = _drho((d["S"], -1.0), (b, 1.0), d["F"], d["keep"], n_boot, rng, level)
                comps.append(dict(split=ad.split, comparison=f"S vs {name}", **rb)); fam[f"S vs {name}"] = rb["p"]
                per[ad.split][f"S_vs_{name}"] = rb
        rp = _drho((d["SP"], -1.0), (d["val"], 1.0), d["F"], d["keep"], n_boot, rng, level)
        comps.append(dict(split=ad.split, comparison="S_P vs validation NSE", **rp)); fam["S_P vs validation NSE"] = rp["p"]
        adj = holm(fam)
        for c in comps:
            if c["split"] == ad.split:
                c["p_holm"] = adj.get(c["comparison"], np.nan)
    # H2 per split, Holm over the splits on the one-sided p-values
    adj = holm({s: v["S_vs_val"]["p_one_sided"] for s, v in per.items()})
    alpha = (1 - level) / 2
    held = [s for s, v in per.items() if v["S_vs_val"]["est"] >= 0.2 and adj[s] < alpha]
    for s in per:
        per[s]["p_one_sided_holm"], per[s]["H2"] = adj[s], s in held
    result = dict(level=level, splits=per, H2_splits=held, gate2_pass=len(held) >= 2)
    if held:
        pooled = _pool([arrays[s] for s in held])
        ca = _drho((pooled["Snm"], -1.0), (pooled["val"], 1.0), pooled["F"], pooled["keep"], n_boot, rng, level)
        result["claim_A_test"] = ca
        result["claim"] = "A" if (ca["est"] > 0 and ca["ci"][0] > 0) else "B"
        if "elasticity" in [c["comparison"].split()[-1] for c in comps]:
            pe = _pooled_baseline(exp_paths, held, arrays, "elasticity", rng, n_boot, level)
            result["S_vs_elasticity_pooled"] = pe
            result["nmi_track"] = result["gate2_pass"] and (result["claim"] == "A" or (pe and pe["ci"][0] > 0))
        result["beats_elasticity_in_splits"] = [s for s in per if per[s].get("S_vs_elasticity", {}).get("ci", [0])[0] > 0]
        result["claims_beating_current_practice"] = len(result["beats_elasticity_in_splits"]) >= 2
    (out_dir / "gate2_decision.json").write_text(json.dumps(result, indent=2, default=float))
    pd.DataFrame(comps).to_csv(out_dir / "gate2_comparisons.csv", index=False)
    return result


def _one_sided(d, rng, n_boot, level) -> float:
    """One-sided bootstrap p-value of delta rho <= 0 (a separate bootstrap, same scheme)."""
    from secondary_gate1 import oriented_rhos
    C, K, N = d["F"].shape
    vals = []
    for s in range(0, n_boot, 250):
        nb = min(250, n_boot - s)
        Ws = rng.multinomial(N, np.full(N, 1.0 / N), size=nb).astype(np.float32)
        Wc = rng.multinomial(C, np.full(C, 1.0 / C), size=nb).astype(np.float32)
        dd = oriented_rhos(d["S"], -1.0, d["F"], d["keep"], Ws) - oriented_rhos(d["val"], 1.0, d["F"], d["keep"], Ws)
        vals.append(OC.summarise(dd, Wc, (0,)))
    return boot_p(np.concatenate(vals), one_sided=True)


def _pool(ds: list[dict]) -> dict:
    """Pairs of several splits as one set of rows, seeds aligned by seed number."""
    seeds = sorted(set.intersection(*(set(d["seeds"]) for d in ds)))
    take = lambda d, x: x[..., [d["seeds"].index(s) for s in seeds]]
    return dict(seeds=seeds, val=np.vstack([take(d, d["val"]) for d in ds]), F=np.vstack([take(d, d["F"]) for d in ds]),
                Snm=np.vstack([take(d, d["Snm"]) for d in ds]), S=np.vstack([take(d, d["S"]) for d in ds]),
                keep=np.vstack([take(d, d["keep"]) for d in ds]))


def _pooled_baseline(exp_paths, held, arrays, name, rng, n_boot, level):
    from zoo import adapters
    ds = []
    for p in exp_paths:
        exp = json.loads(Path(p).read_text())
        ad = adapters.load(exp)
        if ad.split in held:
            d = arrays[ad.split]
            b = baseline_arrays(exp, ad, d).get(name)
            if b is None:
                return None
            ds.append(dict(d, B=b))
    seeds = sorted(set.intersection(*(set(d["seeds"]) for d in ds)))
    take = lambda d, x: x[..., [d["seeds"].index(s) for s in seeds]]
    S = np.vstack([take(d, d["S"]) for d in ds]); B = np.vstack([take(d, d["B"]) for d in ds])
    F = np.vstack([take(d, d["F"]) for d in ds]); keep = np.vstack([take(d, d["keep"]) for d in ds])
    return _drho((S, -1.0), (B, 1.0), F, keep, n_boot, rng, level)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", required=True, type=Path)
    ap.add_argument("--level", type=float, required=True, help="the Gate 1 level (gate1_decision.json)")
    ap.add_argument("--out", type=Path, default=Path("gate2_result"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    r = main(a.experiments, a.level, a.out, a.boot)
    print(json.dumps({k: r[k] for k in ("H2_splits", "gate2_pass") if k in r}, indent=1), r.get("claim"))
