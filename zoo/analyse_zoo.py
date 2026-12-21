"""Architecture- and zoo-level tests of the stress score, and the ensemble-level test H1b (Phase 3a).

    python -m zoo.analyse_zoo --experiment exp.json [--level 0.95] [--boot 2000]

Reads the experiment's outcomes.csv, battery/, decomp/ and sims/ (zoo/jobs.py) and its run configs.
Every comparison uses the Gate 1 machinery (within-pair Spearman correlations, oriented so that larger is
better, averaged over catchment-shift pairs; crossed bootstrap over models and catchments, 2,000
replicates, mid-ranks), with these comparison sets:

  zoo level           all trained models of the zoo (50). Equally accurate: within 0.02 validation NSE of
                      the best model of the catchment (all models if fewer than 10). S, S_P and S_nm are
                      rank-means across these models.
  architecture level  the 10 configurations (family x size). A configuration's violation of a family is
                      the mean over its seeds; its validation and future NSE are the medians over seeds.
  ensemble level      H1b: each configuration's all-seed ensemble (the mean flow of its seeds). S_ens is
                      the rank-mean of the ensemble's own (shared) violations (decomp/), compared with the
                      ensemble's validation NSE as a predictor of the ensemble's future NSE; the deep-ensemble
                      disagreement (minus the mean across-seed SD of the future flow over its mean) is a
                      baseline that uses future inputs.
Claim A or B at each level from S_nm pooled over the claim shifts (S1 and S2 by default), as at Gate 1.
The experiment file may name its shifts and their S_nm families ("snm") and the claim shifts
("claim_shifts"), as the CAMELS-US splits do.
Writes zoo_result.json and zoo_pairs.csv in the experiment's out folder.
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
import ist                                                    # noqa: E402
import oc_simulation as OC                                    # noqa: E402
from analyse_gate1 import SCORES, family_violations, rank_mean   # noqa: E402
from secondary_gate1 import delta_rho                         # noqa: E402

SHIFTS = ("S1", "S2", "S3")
FAMS = sorted({f for v in SCORES.values() for f in v})
# S_nm families per shift (synthetic default); an experiment can give its own as "snm": {shift: [families]}
# and the shifts that decide claim A as "claim_shifts"
SNM_DEFAULT = {s: SCORES[f"Snm_{s}"] for s in SHIFTS}


def shift_spec(exp: dict) -> tuple[list, dict, list]:
    snm = exp.get("snm", SNM_DEFAULT)
    shifts = list(snm)
    return shifts, snm, exp.get("claim_shifts", [s for s in shifts if s in ("S1", "S2")] or shifts)


def model_table(exp: dict) -> pd.DataFrame:
    out = Path(exp["out"])
    cfgs = {json.loads(Path(p).read_text())["name"]: json.loads(Path(p).read_text())
            for p in Path(exp["configs"]).read_text().split() if p.strip()}
    o = pd.read_csv(out / "outcomes.csv", dtype={"basin": str})
    fam = family_violations(out / "battery")
    w = o.pivot_table(index=["run", "basin"], columns="scenario", values="test_nse").reset_index()
    v = o[o["scenario"] == "hist"][["run", "basin", "val_nse"]]
    t = w.merge(v, on=["run", "basin"]).merge(fam, on=["run", "basin"], how="left")
    t["family"] = t["run"].map(lambda r: cfgs[r]["family"])
    t["size"] = t["run"].map(lambda r: cfgs[r]["size"])
    t["seed"] = t["run"].map(lambda r: cfgs[r]["seed"])
    t["config"] = t["family"] + "_" + t["size"]
    return t


def arrays(t: pd.DataFrame, unit: str, agg_v="mean", agg_o="median", shifts=SHIFTS) -> dict:
    """(C, N) and (C, K, N) arrays with catchments as rows and `unit` (run or config) as columns."""
    g = t.groupby(["basin", unit])
    basins = sorted(t["basin"].unique())
    units = sorted(t[unit].unique())
    piv = lambda s, how: g[s].agg(how).unstack(unit).reindex(index=basins, columns=units).values
    d = dict(basins=basins, units=units, val=piv("val_nse", agg_o),
             F=np.stack([piv(s, agg_o) for s in shifts], 1), shifts=list(shifts),
             V={f: piv(f, agg_v) for f in FAMS if f in t})
    return d


def scores(d: dict, snm: dict = SNM_DEFAULT) -> dict:
    S = rank_mean(d["V"], SCORES["S"])
    SP = rank_mean(d["V"], SCORES["SP"])
    Snm = np.stack([rank_mean(d["V"], snm[s]) for s in d["shifts"]], 1)
    return dict(S=S, SP=SP, Snm=Snm)


def level_result(d: dict, keep: np.ndarray, n_boot: int, rng, lev: float, snm: dict = SNM_DEFAULT,
                 claim_shifts=("S1", "S2")) -> dict:
    sc = scores(d, snm)
    cs = tuple(d["shifts"].index(s) for s in claim_shifts if s in d["shifts"])
    F = d["F"]
    ok = ~np.isnan(F).any(1).any(0) & ~np.isnan(d["val"]).any(0)
    if not ok.all():                                       # units missing anywhere are left out
        d = dict(d, val=d["val"][:, ok], F=F[:, :, ok]); keep = keep[:, ok]
        sc = {k: v[..., ok] for k, v in sc.items()}
    out = {"units": int(ok.sum())}
    out["S_vs_val"] = delta_rho((sc["S"], -1.0), (d["val"], 1.0), d["F"], keep, n_boot, rng, lev)
    out["S_vs_val_claim_shifts"] = delta_rho((sc["S"], -1.0), (d["val"], 1.0), d["F"], keep, n_boot, rng, lev, cs)
    out["Snm_vs_val_claim_shifts"] = delta_rho((sc["Snm"], -1.0), (d["val"], 1.0), d["F"], keep, n_boot, rng, lev, cs)
    out["SP_vs_val"] = delta_rho((sc["SP"], -1.0), (d["val"], 1.0), d["F"], keep, n_boot, rng, lev)
    out["shifts"], out["claim_shifts"] = d["shifts"], list(claim_shifts)
    c = out["Snm_vs_val_claim_shifts"]
    out["claim"] = "A" if (c["est"] > 0 and c["ci"][0] > 0) else "B"
    return out


def ensemble_level(exp: dict, t: pd.DataFrame, n_boot: int, rng, lev: float, shifts=SHIFTS) -> dict:
    """H1b: ensembles of each configuration's seeds."""
    out_dir = Path(exp["out"])
    dec = []
    for f in sorted((out_dir / "decomp").glob("*.csv")):
        e = pd.read_csv(f, dtype={"basin": str})
        e = e[e["test"].isin(ist.FAMILY)]
        v = ist.violations(e, t1_bound=1.001)
        fm = ist.family_means(v.assign(model=e["group"].iloc[0]), by=("model", "catchment"))
        fm["basin"] = e.groupby("catchment")["basin"].first().reindex(fm["catchment"]).values
        dec.append(fm)
    if not dec:
        return {"error": "no decomposition tables"}
    dec = pd.concat(dec).rename(columns={"model": "config"})
    basins, configs = sorted(t["basin"].unique()), sorted(dec["config"].unique())
    # ensemble flows from the members' saved simulations
    sims = {}
    for run in t["run"].unique():
        z = np.load(out_dir / "sims" / f"{run}.npz", allow_pickle=False)
        sims[run] = {k: z[k] for k in z.files}
    C, N = len(basins), len(configs)
    val = np.full((C, N), np.nan); F = np.full((C, len(shifts), N), np.nan); dis = np.full((C, len(shifts), N), np.nan)
    from zoo import adapters
    from zoo.train import nse
    sc = adapters.load(exp).scenarios()
    rec = sc["hist"]
    per = adapters.load(exp).outcome_period
    v_obs = rec.obs("valid")
    t_obs = {s: sc[s].obs(per) for s in shifts}
    for j, cfg in enumerate(configs):
        runs = sorted(t.loc[t["config"] == cfg, "run"].unique())
        for i, b in enumerate(basins):
            col = [list(sims[r]["basins"]).index(b) for r in runs]
            vm = np.mean([sims[r]["valid"][:, c] for r, c in zip(runs, col)], 0)
            val[i, j] = nse(vm, v_obs[:, rec.sites.index(b)])
            for k, s in enumerate(shifts):
                Y = np.stack([sims[r][s][:, c] for r, c in zip(runs, col)])
                F[i, k, j] = nse(Y.mean(0), t_obs[s][:, sc[s].sites.index(b)])
                dis[i, k, j] = np.nanmean(Y.std(0, ddof=1)) / max(np.nanmean(Y), 1e-9)
    V = {}
    for f in FAMS:
        if f in dec:
            V[f] = dec.pivot_table(index="basin", columns="config", values=f).reindex(index=basins, columns=configs).values
    S_ens = rank_mean(V, SCORES["S"])
    keep = np.ones((C, N), bool)
    res = dict(configs=configs,
               S_ens_vs_val=delta_rho((S_ens, -1.0), (val, 1.0), F, keep, n_boot, rng, lev),
               S_ens_vs_disagreement=delta_rho((S_ens, -1.0), (-dis, 1.0), F, keep, n_boot, rng, lev))
    return res


def main(exp_path: Path, level: float = 0.95, n_boot: int = 2000, seed: int = 2029) -> dict:
    exp = json.loads(Path(exp_path).read_text())
    rng = np.random.default_rng(seed)
    shifts, snm, claim_shifts = shift_spec(exp)
    t = model_table(exp)
    result = {"level": level, "models": int(t["run"].nunique()), "catchments": int(t["basin"].nunique())}
    dz = arrays(t, "run", "mean", "first", shifts)
    result["zoo"] = level_result(dz, OC.kept_mask(dz["val"]), n_boot, rng, level, snm, claim_shifts)
    da = arrays(t, "config", "mean", "median", shifts)
    result["architecture"] = level_result(da, np.ones_like(da["val"], bool), n_boot, rng, level, snm, claim_shifts)
    result["ensemble_H1b"] = ensemble_level(exp, t, n_boot, rng, level, shifts)
    per_family = t.groupby("family")[["val_nse", *shifts]].median()
    result["median_nse_by_family"] = per_family.round(4).to_dict(orient="index")
    out = Path(exp["out"])
    (out / "zoo_result.json").write_text(json.dumps(result, indent=2, default=float))
    t.to_csv(out / "zoo_models.csv", index=False)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--level", type=float, default=0.95, help="the Gate 1 level (gate1_decision.json)")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    r = main(a.experiment, a.level, a.boot)
    for lev in ("zoo", "architecture"):
        x = r[lev]["S_vs_val"]
        print(f"{lev}: delta rho {x['est']:.3f}, CI {x['ci']}, claim {r[lev]['claim']}")
