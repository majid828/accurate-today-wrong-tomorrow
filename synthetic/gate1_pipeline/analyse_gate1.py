"""Gate 1 analysis: stress scores from the battery tables, then the registered decision rule.

    python analyse_gate1.py --outcomes gate1_outcomes.csv --battery battery/ --oc ../results/oc_full_summary.csv --out gate1_result/

Inputs are the outputs of evaluate_shifts.py (one row per run, basin and scenario) and run_battery.py (one
table per run). Every rule here is the one in DECISIONS.md, fixed before any stage-A model was trained:

* Scored tests: T1 with the physical bound (returned fraction <= 1.001), T3_end, T4, T6_snowfree, T7
  (snow-free and snowy) and T8, with the tolerances of stress_tests.DEFAULT_TOL. T3_growth, T3_tail and T6
  failed the validity check on the true generator and are not scored.
* Stress score S: per catchment, each family's mean violation is ranked across the seeds of one
  configuration (mid-ranks, fewest violations = rank 1) and the ranks are averaged over families.
  S_P leaves out T7. S_nm, per shift: S1 leaves out T6 and T7; S2 leaves out T8 and uses T3 and T4 on the
  small pulses only; S3 uses all of S.
* Equally accurate: seeds within 0.02 validation NSE of the best, per configuration and catchment (all
  seeds if fewer than 10 qualify). Within-pair Spearman correlations with future NSE, oriented so that
  larger is better; crossed bootstrap over seeds and catchments, 2,000 replicates.
* Decision (oc_simulation.decide): regional configuration A (64 units), confirmed by B (128 units).
  Claim A if S_nm beats validation NSE with its interval above 0, pooled over the S1 and S2 pairs.
* Interval level: 95% if the full-size simulation's coverage at this seed count is at least 0.93 in every
  setting, otherwise the smaller of 97.5% and 99% that reaches 0.95; its false-pass rate must be <= 0.05.

Local models and the half-noise runs are analysed with the same rule and reported; they do not decide.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import oc_simulation as OC     # noqa: E402
import stress_tests as ST      # noqa: E402

RUN_RE = re.compile(r"^(?P<prefix>gate1(?:-[a-z]+)?)_(?:(?P<regional>regional)|local_(?P<basin>[A-Za-z0-9]+))"
                    r"_(?P<cfg>[AB])_seed(?P<seed>\d+)(?:_|$)")
SHIFTS = ("S1", "S2", "S3")
STAGE_A_SEEDS = 40
N_BOOT = 2000
BOOT_SEED = 2027

# family of each scored test; "T3s" and "T4s" are the same tests on the small pulses only
TEST_FAMILY = {"T1": "T1", "T3_end": "T3", "T4": "T4", "T6_snowfree": "T6", "T7_snowfree": "T7",
               "T7_snowy": "T7", "T8": "T8"}
SCORES = {
    "S": ["T1", "T3", "T4", "T6", "T7", "T8"],
    "SP": ["T1", "T3", "T4", "T6", "T8"],
    "Snm_S1": ["T1", "T3", "T4", "T8"],
    "Snm_S2": ["T1", "T3s", "T4s", "T6", "T7"],
    "Snm_S3": ["T1", "T3", "T4", "T6", "T7", "T8"],
}


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def parse_run(name: str) -> dict | None:
    m = RUN_RE.match(name)
    if not m:
        return None
    return dict(prefix=m["prefix"], setting="regional" if m["regional"] else "local", cfg=m["cfg"],
                seed=int(m["seed"]), local_basin=m["basin"])


def family_violations(battery_dir: Path) -> pd.DataFrame:
    """Mean violation per run, basin and family, plus the mean raw T1 returned fraction (for H1)."""
    out = []
    for f in sorted(Path(battery_dir).glob("*.csv")):
        df = pd.read_csv(f, usecols=["run", "basin", "catchment", "test", "size", "value"])
        df = df[df["test"].isin(TEST_FAMILY)]
        v = ST.violations(df, None, t1_bound=ST.T1_BOUND)
        v["family"] = v["test"].map(TEST_FAMILY)
        small = v[v["test"].isin(["T3_end", "T4"]) & (v["size"] == "small")].copy()
        small["family"] = small["family"] + "s"
        allv = pd.concat([v, small])
        agg = allv.groupby(["run", "basin", "family"])["violation"].mean().unstack("family")
        agg["T1_returned"] = v[v["test"] == "T1"].groupby(["run", "basin"])["value"].mean()
        out.append(agg.reset_index())
    if not out:
        raise FileNotFoundError(f"no battery tables in {battery_dir}")
    return pd.concat(out, ignore_index=True)


def group_arrays(outcomes: pd.DataFrame, fam: pd.DataFrame, prefix: str, setting: str, cfg: str):
    """Arrays for one configuration: val (C, N), F (C, K, N) and the family violations (C, N) each,
    over the seeds that are complete in every catchment. Returns None if there is nothing."""
    o = outcomes[(outcomes["prefix"] == prefix) & (outcomes["setting"] == setting) & (outcomes["cfg"] == cfg)]
    if o.empty:
        return None
    if setting == "local":
        o = o[o["basin"] == o["local_basin"]]
    basins = sorted(o["basin"].unique())
    seeds_all = sorted(o["seed"].unique())
    run_of = o.groupby(["basin", "seed"])["run"].first()
    f = fam.set_index(["run", "basin"])
    val = o[o["scenario"] == "hist"].pivot_table(index="basin", columns="seed", values="val_nse").reindex(
        index=basins, columns=seeds_all)
    F = np.stack([o[o["scenario"] == s].pivot_table(index="basin", columns="seed", values="test_nse").reindex(
        index=basins, columns=seeds_all).values for s in SHIFTS], axis=1)
    cols = sorted({c for v in SCORES.values() for c in v}) + ["T1_returned"]
    V = {c: np.full((len(basins), len(seeds_all)), np.nan) for c in cols}
    for (b, s), run in run_of.items():
        if (run, b) in f.index:
            row = f.loc[(run, b)]
            for c in cols:
                if c in row.index:
                    V[c][basins.index(b), seeds_all.index(s)] = row[c]
    # a seed enters only if it has validation NSE, all three outcomes and a battery in every catchment
    have_batt = ~np.isnan(V["T1"]) | ~np.isnan(V["T4"])
    ok = (~np.isnan(val.values) & ~np.isnan(F).any(1) & have_batt).all(0)
    keep = np.where(ok)[0]
    seeds = [seeds_all[i] for i in keep]
    return dict(basins=basins, seeds=seeds, dropped=[seeds_all[i] for i in np.where(~ok)[0]],
                val=val.values[:, keep], F=F[:, :, keep], V={c: x[:, keep] for c, x in V.items()},
                run_of=run_of)


def rank_mean(V: dict, families: list[str]) -> np.ndarray:
    """Per catchment, mid-rank each family's violations across seeds (1 = fewest) and average the ranks.
    A family with no placements in a catchment is left out of that catchment's mean."""
    ranks = []
    for fname in families:
        X = V[fname]
        R = np.full_like(X, np.nan)
        for c in range(X.shape[0]):
            if not np.isnan(X[c]).all():
                R[c] = rankdata(X[c])
        ranks.append(R)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.stack(ranks), axis=0)


def choose_level(oc: pd.DataFrame | None, n_seeds_stage_a: int, level: float | None) -> tuple[float, dict]:
    if level is not None:
        return level, {"rule": "given on the command line"}
    if oc is None:
        raise ValueError("give --oc (the full-size simulation) or --level")
    o = oc[oc["N"] == n_seeds_stage_a]
    if o.empty:
        raise ValueError(f"the simulation has no rows for N = {n_seeds_stage_a}")
    cov = o.groupby("level")["coverage"].min()
    fp = o[o["delta"] == 0].groupby("level")["final_pass"].max()
    if cov.get(0.95, 0.0) >= 0.93:
        lev = 0.95
    else:
        ok = [l for l in (0.975, 0.99) if cov.get(l, 0.0) >= 0.95]
        lev = ok[0] if ok else 0.99
    info = {"rule": "95% if min coverage >= 0.93, else smallest of 97.5%/99% with coverage >= 0.95",
            "min_coverage": {str(k): float(v) for k, v in cov.items()},
            "max_false_pass_delta0": {str(k): float(v) for k, v in fp.items()},
            "replicates_per_setting": int(o["reps"].iloc[0])}
    if fp.get(lev, 1.0) > 0.05:
        raise ValueError(f"false-pass rate {fp.get(lev)} above 0.05 at level {lev}: the rule cannot be used")
    return lev, info


# --------------------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------------------
def analyse_group(g: dict, n_boot: int, rng) -> dict:
    S = rank_mean(g["V"], SCORES["S"])
    SP = rank_mean(g["V"], SCORES["SP"])
    Snm = np.stack([rank_mean(g["V"], SCORES[f"Snm_{s}"]) for s in SHIFTS], axis=1)     # (C, K, N)
    data = dict(val=g["val"], S=S, Snm=Snm, F=g["F"])
    res = OC.analyse(data, n_boot, rng)
    resP = OC.analyse(dict(data, S=SP), n_boot, rng)
    keep = OC.kept_mask(g["val"])
    r = OC.pair_rhos(data, keep, np.ones((1, len(g["seeds"]))))
    rP = OC.pair_rhos(dict(data, S=SP), keep, np.ones((1, len(g["seeds"]))))
    pairs = []
    for c, b in enumerate(g["basins"]):
        for k, s in enumerate(SHIFTS):
            pairs.append(dict(basin=b, shift=s, n_kept=int(keep[c].sum()), rho_val=r["val"][0, c, k],
                              rho_S=r["S"][0, c, k], rho_Snm=r["Snm"][0, c, k], rho_SP=rP["S"][0, c, k]))
    # H1: spread across all seeds of future NSE, and of the water returned by a small pulse
    sd_future = np.nanstd(g["F"], axis=2, ddof=1)                                         # (C, K)
    t1 = g["V"]["T1_returned"]
    with np.errstate(invalid="ignore", divide="ignore"):
        cv_t1 = np.nanstd(t1, axis=1, ddof=1) / np.abs(np.nanmean(t1, axis=1))
    h1 = dict(median_sd_future_nse=float(np.nanmedian(sd_future)), median_cv_returned_water=float(np.nanmedian(cv_t1)))
    scores = dict(S=S, SP=SP, Snm=Snm)
    return dict(res=res, resP=resP, pairs=pd.DataFrame(pairs), h1=h1, scores=scores)


def summary(res: dict, resP: dict, lev: float) -> dict:
    out = dict(delta_rho=float(res["est"]), ci=[float(res[f"lo_all_{lev}"]), float(res[f"hi_all_{lev}"])],
               share_pairs_S_better=float(res["frac"]), mean_kept_seeds=float(res["n_kept"]),
               claimA_delta_rho_Snm_S1S2=float(res["est_nm12"]),
               claimA_ci=[float(res[f"lo_nm12_{lev}"]), float(res[f"hi_nm12_{lev}"])],
               delta_rho_S_S1S2=float(res["est_s12"]),
               delta_rho_SP=float(resP["est"]), ci_SP=[float(resP[f"lo_all_{lev}"]), float(resP[f"hi_all_{lev}"])])
    return out


def main(outcomes_csv: Path, battery_dir: Path, out_dir: Path, oc_csv: Path | None = None,
         level: float | None = None, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    outcomes = pd.read_csv(outcomes_csv)
    meta = pd.DataFrame([parse_run(r) or {} for r in outcomes["run"]], index=outcomes.index)
    bad = outcomes["run"][meta["prefix"].isna()].unique()
    outcomes = pd.concat([outcomes, meta], axis=1).dropna(subset=["prefix"])
    fam = family_violations(battery_dir)
    oc = pd.read_csv(oc_csv) if oc_csv else None
    if oc is not None and "coverage" not in oc.columns:       # the replicate table: summarise it here
        oc = OC.summary_table(oc)
    rng = np.random.default_rng(seed)
    result = {"unparsed_runs": list(map(str, bad)), "groups": {}}
    all_pairs, all_scores = [], []
    groups = {}
    for (prefix, setting, cfg), _ in outcomes.groupby(["prefix", "setting", "cfg"]):
        g = group_arrays(outcomes, fam, prefix, setting, cfg)
        if g is None or len(g["seeds"]) < 3:
            continue
        groups[(prefix, setting, cfg)] = g
    # the interval level comes from the stage-A seed count of the deciding configuration
    main_key = ("gate1", "regional", "A")
    if main_key not in groups:
        raise ValueError("no complete runs for the deciding configuration (gate1, regional, A)")
    n_main = len(groups[main_key]["seeds"])
    lev, lev_info = choose_level(oc, min(n_main, STAGE_A_SEEDS), level)
    result["level"], result["level_choice"] = lev, lev_info
    analysed = {}
    for key, g in groups.items():
        a = analyse_group(g, n_boot, rng)
        analysed[key] = a
        name = "_".join(key)
        result["groups"][name] = dict(seeds=len(g["seeds"]), max_seed=int(max(g["seeds"])), dropped_seeds=g["dropped"],
                                      catchments=len(g["basins"]), **summary(a["res"], a["resP"], lev), **a["h1"])
        p = a["pairs"].assign(group=name)
        all_pairs.append(p)
        for c, b in enumerate(g["basins"]):
            for i, s in enumerate(g["seeds"]):
                row = dict(group=name, basin=b, seed=s, run=g["run_of"].get((b, s)), val_nse=g["val"][c, i],
                           S=a["scores"]["S"][c, i], SP=a["scores"]["SP"][c, i])
                for k, sh in enumerate(SHIFTS):
                    row[f"Snm_{sh}"] = a["scores"]["Snm"][c, k, i]
                    row[f"nse_{sh}"] = g["F"][c, k, i]
                for col, x in g["V"].items():
                    row[f"viol_{col}" if col != "T1_returned" else col] = x[c, i]
                all_scores.append(row)
    # the decision
    decisions = {}
    for prefix, setting in {(k[0], k[1]) for k in groups}:
        kA, kB = (prefix, setting, "A"), (prefix, setting, "B")
        if kA in analysed and kB in analysed:
            d = OC.decide(analysed[kA]["res"], analysed[kB]["res"], lev)
            stage = "A" if groups[kA]["seeds"][-1] <= STAGE_A_SEEDS else "A+B"
            if d == "inconclusive" and stage == "A":
                verdict = "inconclusive: run stage B once, then rerun this script on all runs"
            elif d == "inconclusive":
                verdict = "inconclusive after stage B: Gate 1 not passed"
            else:
                verdict = d
            claim = "A" if analysed[kA]["res"][f"lo_nm12_{lev}"] > 0 and analysed[kA]["res"]["est_nm12"] > 0 else "B"
            decisions["_".join((prefix, setting))] = dict(
                rule_outcome=d, stage=stage, verdict=verdict, claim=claim if d == "pass" else None,
                deciding=(prefix, setting) == ("gate1", "regional"))
    result["decisions"] = decisions
    result["not_computed_here"] = ["secondary baselines (water-balance error, input-gradient norm, elasticity, "
                                   "distance from the seed median)", "ensembles of five (stress, accuracy, random)"]
    pd.concat(all_pairs).to_csv(out_dir / "gate1_pairs.csv", index=False)
    pd.DataFrame(all_scores).to_csv(out_dir / "gate1_scores.csv", index=False)
    (out_dir / "gate1_decision.json").write_text(json.dumps(result, indent=2, default=float))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outcomes", required=True, type=Path)
    ap.add_argument("--battery", required=True, type=Path)
    ap.add_argument("--out", default=Path("gate1_result"), type=Path)
    ap.add_argument("--oc", type=Path, help="oc_full.csv summary (oc_results-style), for the interval level")
    ap.add_argument("--level", type=float, help="override the level (not the registered rule)")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    r = main(a.outcomes, a.battery, a.out, a.oc, a.level, a.boot)
    main_d = r["decisions"].get("gate1_regional", {})
    g = r["groups"].get("gate1_regional_A", {})
    print(f"level {r['level']}; regional A: delta rho {g.get('delta_rho'):.3f}, CI {g.get('ci')}, "
          f"share of pairs {g.get('share_pairs_S_better'):.2f}; verdict: {main_d.get('verdict')}, claim {main_d.get('claim')}")
