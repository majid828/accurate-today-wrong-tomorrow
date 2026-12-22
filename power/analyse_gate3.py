"""Gate 3 (plan, Phase 5): the stress score in electricity demand, at seed, zoo and architecture level.

    python -m power.analyse_gate3 --seeds es_seeds.json --zoo es_zoo.json \
        [--seeds-regions hr_seeds.json --zoo-regions hr_zoo.json] --level 0.95 --out gate3_result/

Each experiment file is a zoo experiment on the Power adapter (extreme_seasons or held_out_regions), trained,
evaluated and through the battery (and baselines and mcdropout for the seed sets).

Pairs: authority x shifted scenario (extreme seasons: the test summer and the test winter; held-out regions:
the held-out authorities). OOD accuracy: test NSE of demand over baseline; validation: validation NSE.
Levels: seed (the 20-seed LSTM set), zoo (the 50 models) and architecture (the 10 configurations: mean
violations and median NSE over seeds). Equally accurate set and statistics as Gate 1 (within 0.02 validation
NSE of the best, crossed bootstrap over units and authorities, mid-ranks).
Informativeness: from the battery tables of the first 10 seeds of the extreme-seasons seed set
(power/ist_power.informative); the families kept enter every score of the domain.
Held-out regions: the held-out authorities have no training hours, so validation NSE, violations and the
training-data baselines are the model's values over the training authorities (as CAMELS-US humid_arid).

Rule: H2 holds at a level if delta rho (S vs validation) >= 0.2 with the interval above 0. Gate 3 passes if H2
holds on extreme seasons at architecture or zoo level, and also at seed level when the seed spread is large
(H1 rule: median across-seed SD of OOD NSE >= 0.05). Claim A in electricity needs S_heat (T3 and T6) to beat
validation NSE too (interval above 0) at a level where H2 holds; with fewer than two of T3 and T6 kept it is
"not testable". Held-out regions (S is non-mimicking by construction) corroborates and is reported.
Baselines (seed level, extreme seasons, each against S, Holm): input gradient, temperature-sensitivity
plausibility (distance of the model's +1 C sensitivity of mean demand from the change-point estimate),
MC-dropout spread, ensemble deviation and ALine-D.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic"))
sys.path.insert(0, str(ROOT / "synthetic" / "gate1_pipeline"))
import oc_simulation as OC                                    # noqa: E402
from analyse_gate1 import rank_mean                           # noqa: E402
from secondary_gate1 import delta_rho, holm                   # noqa: E402

from power import ist_power as IP                              # noqa: E402

FAMS = ("T3", "T6", "T7", "T8")


def _cfgs(exp):
    return {json.loads(Path(p).read_text())["name"]: json.loads(Path(p).read_text())
            for p in Path(exp["configs"]).read_text().split() if p.strip()}


def battery_tables(exp, ad) -> dict:
    out = {}
    for f in sorted((Path(exp["out"]) / "battery").glob("*.csv")):
        df = pd.read_csv(f, dtype={"basin": str})
        out[df["run"].iloc[0]] = IP.violations(df)
    return out


def table(exp, ad, kept) -> pd.DataFrame:
    """Per run and authority: validation NSE, test NSE per scenario, family violations; plus config info."""
    cfgs = _cfgs(exp)
    o = pd.read_csv(Path(exp["out"]) / "outcomes.csv", dtype={"basin": str})
    w = o[o["scenario"] != "hist"].pivot_table(index=["run", "basin"], columns="scenario", values="test_nse").reset_index()
    v = o[o["scenario"] == "hist"][["run", "basin", "val_nse"]]
    bt = battery_tables(exp, ad)
    fam = pd.concat([IP.family_means(t, by=("run", "basin"), exclude=ad.exclusions()) for t in bt.values()], ignore_index=True)
    t = w.merge(v, on=["run", "basin"], how="left").merge(fam, on=["run", "basin"], how="left")
    for k in ("family", "size", "seed"):
        t[k] = t["run"].map(lambda r: cfgs[r][k])
    t["config"] = t["family"] + "_" + t["size"]
    return t


def arrays(t: pd.DataFrame, unit: str, shifts: list[str], spatial: bool, kept: list[str]) -> dict:
    tb = sorted(t.dropna(subset=shifts, how="all")["basin"].unique())
    units = sorted(t[unit].unique())
    g = t.groupby(["basin", unit])
    agg_o = "median" if unit == "config" else "mean"
    piv = lambda col, how: g[col].agg(how).unstack(unit).reindex(index=tb, columns=units).values
    F = np.stack([piv(s, agg_o) for s in shifts], 1)
    if spatial:                    # model-level values over the training authorities
        tr = t[t["val_nse"].notna()]
        val1 = tr.groupby(unit)["val_nse"].median().reindex(units).values
        val = np.repeat(val1[None], len(tb), 0)
        V = {f: np.repeat(tr.groupby(unit)[f].mean().reindex(units).values[None], len(tb), 0) for f in kept if f in tr}
    else:
        val = piv("val_nse", agg_o)
        V = {f: piv(f, "mean") for f in kept if f in t}
    d = dict(basins=tb, units=units, val=val, F=F, V=V, shifts=shifts)
    d["keep"] = OC.kept_mask(val)
    return d


def level(d, kept, n_boot, rng, lev) -> dict:
    K = tuple(range(d["F"].shape[1]))
    out = {"units": len(d["units"]), "authorities": len(d["basins"])}
    S = rank_mean(d["V"], [f for f in kept if f in IP.SCORE_FAMILIES["S"] and f in d["V"]])
    out["S_vs_val"] = delta_rho((S, -1.0), (d["val"], 1.0), d["F"], d["keep"], n_boot, rng, lev, K)
    heat = [f for f in kept if f in IP.SCORE_FAMILIES["S_heat"]]
    if len(heat) >= 2:
        Sh = rank_mean(d["V"], [f for f in heat if f in d["V"]])
        out["S_heat_vs_val"] = delta_rho((Sh, -1.0), (d["val"], 1.0), d["F"], d["keep"], n_boot, rng, lev, K)
    else:
        out["S_heat_vs_val"] = "not testable"
    r = out["S_vs_val"]
    out["H2"] = bool(r["est"] >= 0.2 and r["ci"][0] > 0)
    out["S"] = S
    return out


def seed_spread(t: pd.DataFrame, shifts) -> float:
    sd = t.groupby("basin")[list(shifts)].std(ddof=1)
    return float(np.nanmedian(sd.values))


def baselines(exp, ad, d, t) -> dict:
    out = Path(exp["out"])
    tb, units = d["basins"], d["units"]
    cfg = _cfgs(exp)
    seed_of = {r: c["seed"] for r, c in cfg.items()}
    res = {}
    bdir = out / "baselines"
    if any(bdir.glob("*.csv")):
        b = pd.concat([pd.read_csv(f, dtype={"basin": str}) for f in bdir.glob("*.csv")]).assign(seed=lambda x: x["run"].map(seed_of))
        res["input_gradient"] = -b.pivot_table(index="basin", columns="seed", values="grad_norm").reindex(index=tb, columns=units).values
        const = pd.read_csv(Path(ad.constraints) / f"const_{ad.split}.csv", index_col=0)
        sites = ad.record().sites
        obs = dict(zip(sites, const["sens_obs"].values))
        b = b.assign(dist=np.abs(b["sens_t_model"] - b["basin"].map(obs)) / b["basin"].map(obs).abs().clip(lower=1e-3))
        res["temperature_sensitivity"] = -b.pivot_table(index="basin", columns="seed", values="dist").reindex(index=tb, columns=units).values
    mdir = out / "mcdropout"
    if any(mdir.glob("*.csv")):
        m = pd.concat([pd.read_csv(f, dtype={"basin": str}) for f in mdir.glob("*.csv")]).assign(seed=lambda x: x["run"].map(seed_of))
        m = m[m["scenario"] != "hist"].groupby(["basin", "seed"])["mc_rel_sd"].mean().reset_index()
        res["mc_dropout"] = -m.pivot_table(index="basin", columns="seed", values="mc_rel_sd").reindex(index=tb, columns=units).values
    sims = _sims(exp, ad, d, seed_of)
    if sims:
        res.update(sims)
    return res


def _sims(exp, ad, d, seed_of) -> dict:
    from zoo.aline import aline_d
    out = Path(exp["out"])
    runs = {seed_of[r]: r for r in seed_of}
    if not all((out / "sims" / f"{runs[s]}.npz").exists() for s in d["units"]):
        return {}
    Z = {s: np.load(out / "sims" / f"{runs[s]}.npz", allow_pickle=False) for s in d["units"]}
    first = Z[d["units"][0]]
    basins = list(first["basins"])
    rec = ad.record()
    va = rec.obs("valid")
    C, N = len(d["basins"]), len(d["units"])
    dev, al = np.zeros((C, N)), np.zeros((C, N))
    for c, b in enumerate(d["basins"]):
        j = basins.index(b)
        dv, av = [], []
        for sc in d["shifts"]:
            Y = np.stack([Z[s][sc][:, j] for s in d["units"]])
            med = np.nanmedian(Y[d["keep"][c]], 0)
            dv.append(np.sqrt(np.nanmean((Y - med) ** 2, 1)) / max(np.nanstd(med), 1e-9))
            Vp = np.stack([Z[s]["valid"][:, j] for s in d["units"]])
            av.append(aline_d(Vp, Y, va[:, rec.sites.index(b)]))
        dev[c], al[c] = np.mean(dv, 0), np.nanmean(av, 0)
    return {"ensemble_deviation": -dev, "aline": al}


def experiment(path, kept, n_boot, rng, lev, unit) -> tuple[dict, dict, pd.DataFrame, object]:
    from zoo import adapters
    exp = json.loads(Path(path).read_text())
    ad = adapters.load(exp)
    t = table(exp, ad, kept)
    shifts = [c for c in ("summer", "winter", "held_out_regions") if c in t.columns]
    spatial = ad.split == "held_out_regions"
    d = arrays(t, unit, shifts, spatial, kept)
    return exp, d, t, ad


def main(seeds: Path, zoo: Path | None, seeds_regions: Path | None, zoo_regions: Path | None, lev: float,
         out_dir: Path, n_boot: int = 2000, seed: int = 2031) -> dict:
    from zoo import adapters
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = json.loads(Path(seeds).read_text())
    ad = adapters.load(exp)
    bt = battery_tables(exp, ad)
    seed_of = {r: c["seed"] for r, c in _cfgs(exp).items()}
    first = sorted(bt, key=lambda r: seed_of.get(r, 1e9))
    info = IP.informative(bt, first)
    kept = info["kept"]
    result = dict(level=lev, informativeness=info, extreme_seasons={}, held_out_regions={})
    # extreme seasons
    e, d, t, ad = experiment(seeds, kept, n_boot, rng, lev, "seed")
    r = level(d, kept, n_boot, rng, lev)
    spread = seed_spread(t, d["shifts"])
    r["seed_spread"], r["spread_large"] = spread, bool(spread >= 0.05)
    S = r.pop("S")
    comps = {name: delta_rho((S, -1.0), (B, 1.0), d["F"], d["keep"], n_boot, rng, lev, tuple(range(d["F"].shape[1])))
             for name, B in baselines(e, ad, d, t).items()}
    adj = holm({k: v["p"] for k, v in comps.items()}) if comps else {}
    for k in comps:
        comps[k]["p_holm"] = adj[k]
    r["baselines"] = comps
    result["extreme_seasons"]["seed"] = r
    if zoo:
        for unit in ("run", "config"):
            e, d, t, _ = experiment(zoo, kept, n_boot, rng, lev, unit)
            rr = level(d, kept, n_boot, rng, lev); rr.pop("S")
            result["extreme_seasons"]["zoo" if unit == "run" else "architecture"] = rr
    for p, key in ((seeds_regions, "seed"), (zoo_regions, None)):
        if not p:
            continue
        for unit in (("seed",) if key else ("run", "config")):
            e, d, t, _ = experiment(p, kept, n_boot, rng, lev, unit)
            rr = level(d, kept, n_boot, rng, lev); rr.pop("S")
            result["held_out_regions"][{"seed": "seed", "run": "zoo", "config": "architecture"}[unit]] = rr
    es = result["extreme_seasons"]
    upper = [k for k in ("zoo", "architecture") if es.get(k, {}).get("H2")]
    seed_ok = (not es["seed"]["spread_large"]) or es["seed"]["H2"]
    result["gate3_pass"] = bool(upper) and seed_ok
    heat = [es[k]["S_heat_vs_val"] for k in upper]
    if len([f for f in kept if f in IP.SCORE_FAMILIES["S_heat"]]) < 2:
        result["claim"] = "not testable"
    elif not result["gate3_pass"]:                  # a claim is read only at a passing level (DECISIONS 5)
        result["claim"] = None
    else:
        result["claim"] = "A" if any(h["est"] > 0 and h["ci"][0] > 0 for h in heat if isinstance(h, dict)) else "B"
    (out_dir / "gate3_decision.json").write_text(json.dumps(result, indent=2, default=float))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", required=True, type=Path)
    ap.add_argument("--zoo", type=Path)
    ap.add_argument("--seeds-regions", type=Path)
    ap.add_argument("--zoo-regions", type=Path)
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    r = main(a.seeds, a.zoo, a.seeds_regions, a.zoo_regions, a.level, a.out, a.n_boot)
    print(json.dumps({k: r[k] for k in ("gate3_pass", "claim", "informativeness")}, indent=2, default=float))
