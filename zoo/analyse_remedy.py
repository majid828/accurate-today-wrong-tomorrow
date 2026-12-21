"""Phase 4 outcomes (H5) for one experiment: the remedy against no penalty, the controls and the comparators.

    python -m zoo.analyse_remedy --experiment exp.json --choices configs_final/choices.json --out remedy_result/

Needs the experiment's runs trained and evaluated (zoo.queue train / evaluate). Arms come from the run
configs: family, remedy kind, multiplier, dropped family, augmentation. The final runs (seeds 11-15) make
the arm table; the grid runs (seeds 1-3) give the trade-off curve.

Per run, basin and shifted scenario: OOD error = 1 - test NSE; top-1% error = mean |sim - obs| / mean obs
over the test days whose observed flow is at or above the basin's 99th percentile. Per arm and basin: the
mean and the across-seed SD (ddof 1) over seeds. Per arm: medians over basins. Intervals: 95% bootstrap
over basins (2,000 resamples, seeds fixed), paired between arms.

H5 (plan), on the LSTM:
  reduction    1 - median OOD error (stress) / median OOD error (none) >= 0.10
  validation   mean validation NSE (stress) >= that of none - tolerance (the lambda rule's)
  spread       median across-seed SD of OOD error (stress) / that of none <= 0.75
  controls     median OOD error below each of jacobian, weight_decay and response, interval of the
               difference above zero
  extremes     median over basins of top-1% error (stress - none) <= tolerance, upper bound included
               (the extremes split carries this test)
  cost         median training time (stress) / that of none <= 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FINAL = (11, 12, 13, 14, 15)
CONTROLS = ("jacobian", "weight_decay", "response")


def arms(exp: dict) -> pd.DataFrame:
    rows = []
    for p in Path(exp["configs"]).read_text().split():
        c = json.loads(Path(p).read_text())
        rem = c.get("remedy", {})
        kind = "augment" if c.get("augment") else rem.get("kind", "none")
        drop = (rem.get("drop") or [None])[0]
        label = c["family"] if c["family"] in ("mclstm", "hybrid") else f"{c['family']}/{kind}" + (f"-no{drop}" if drop else "")
        rows.append(dict(run=c["name"], family=c["family"], kind=kind, mult=float(rem.get("mult", 0.0)), drop=drop,
                         seed=int(c["seed"]), arm=label))
    return pd.DataFrame(rows)


def run_seconds(run_dir: Path, run: str) -> float:
    m = Path(run_dir) / run / "metrics.csv"
    return float(pd.read_csv(m)["seconds"].sum()) if m.exists() else np.nan


def top1_errors(exp: dict, runs: list[str], scenarios: dict) -> pd.DataFrame:
    out = Path(exp["out"])
    rows = []
    for run in runs:
        f = out / "sims" / f"{run}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        basins = list(z["basins"])
        for sc, rec in scenarios.items():
            if sc == "hist" or sc not in z.files:
                continue
            obs = rec.obs("test")
            sim = z[sc]
            for j, b in enumerate(basins):
                o, s = obs[:, rec.sites.index(b)], sim[:, j]
                ok = ~(np.isnan(o) | np.isnan(s))
                if ok.sum() < 100:
                    continue
                top = ok & (o >= np.quantile(o[ok], 0.99))
                rows.append(dict(run=run, basin=b, scenario=sc,
                                 top1_error=float(np.mean(np.abs(s[top] - o[top])) / max(np.mean(o[top]), 1e-9))))
    return pd.DataFrame(rows)


def table(o: pd.DataFrame, value: str) -> pd.DataFrame:
    """(basin x seed) per arm and scenario -> per arm/scenario/basin mean and SD over seeds."""
    g = o.groupby(["arm", "scenario", "basin"])[value]
    return pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.count()}).reset_index()


def boot_median_diff(a: pd.Series, b: pd.Series, n_boot: int, rng, ratio: bool = False) -> dict:
    """Median over basins of a minus that of b (or 1 - a/b), with a paired basin bootstrap."""
    j = a.index.intersection(b.index)
    A, B = a.loc[j].values, b.loc[j].values
    est = 1 - np.median(A) / np.median(B) if ratio else np.median(A) - np.median(B)
    idx = rng.integers(len(j), size=(n_boot, len(j)))
    bs = 1 - np.median(A[idx], 1) / np.median(B[idx], 1) if ratio else np.median(A[idx], 1) - np.median(B[idx], 1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(est=float(est), ci=[float(lo), float(hi)], basins=int(len(j)))


def main(exp_path: Path, choices: Path | None, out_dir: Path, n_boot: int = 2000, seed: int = 0,
         final_seeds=FINAL) -> dict:
    from zoo import adapters
    exp = json.loads(Path(exp_path).read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    a = arms(exp)
    o = pd.read_csv(Path(exp["out"]) / "outcomes.csv", dtype={"basin": str}).merge(a, on="run")
    shifted = sorted(set(o["scenario"]) - {"hist"}) or ["hist"]
    o = o[o["scenario"].isin(shifted)].assign(ood_error=lambda d: 1 - d["test_nse"])
    ch = json.loads(Path(choices).read_text()) if choices else {}
    # trade-off curve (grid runs)
    grid = o[~o["seed"].isin(final_seeds)]
    curve = (grid.groupby(["family", "kind", "mult", "scenario"])
             .agg(val_nse=("val_nse", "median"), ood_error=("ood_error", "median"), runs=("run", "nunique")).reset_index())
    curve.to_csv(out_dir / "tradeoff.csv", index=False)
    # arm table (final runs)
    fin = o[o["seed"].isin(final_seeds)]
    ad = adapters.load(exp)
    t1 = top1_errors(exp, sorted(fin["run"].unique()), ad.scenarios())
    if len(t1):
        fin = fin.merge(t1, on=["run", "basin", "scenario"], how="left")
    else:
        fin = fin.assign(top1_error=np.nan)
    secs = {r: run_seconds(Path(exp["run_dir"]), r) for r in fin["run"].unique()}
    fin = fin.assign(seconds=fin["run"].map(secs))
    err, top = table(fin, "ood_error"), table(fin, "top1_error")
    val = fin.groupby(["arm", "run"])["val_nse"].median().groupby("arm").mean()
    cost = fin.groupby(["arm", "run"])["seconds"].first().groupby("arm").median()
    rows = []
    for (arm, sc), g in err.groupby(["arm", "scenario"]):
        tg = top[(top["arm"] == arm) & (top["scenario"] == sc)]
        rows.append(dict(arm=arm, scenario=sc, median_ood_error=g["mean"].median(), median_seed_sd=g["sd"].median(),
                         median_top1_error=tg["mean"].median(), val_nse=val.get(arm, np.nan),
                         train_seconds=cost.get(arm, np.nan), basins=len(g)))
    arm_table = pd.DataFrame(rows)
    arm_table.to_csv(out_dir / "arms.csv", index=False)
    get = lambda arm, sc, col="mean", tab=err: tab[(tab["arm"] == arm) & (tab["scenario"] == sc)].set_index("basin")[col]
    result = dict(scenarios=shifted, families={})
    for fam in sorted(a["family"].unique()):
        base, rem = f"{fam}/none", f"{fam}/stress"
        if base not in set(a["arm"]) or rem not in set(a["arm"]):
            continue
        tol = ch.get(f"{fam}/stress", {}).get("tolerance", 0.01)
        res = dict(tolerance=tol, mult=ch.get(f"{fam}/stress", {}).get("mult"), per_scenario={})
        for sc in shifted:
            if get(rem, sc).empty or get(base, sc).empty:
                continue
            r = dict(reduction=boot_median_diff(get(rem, sc), get(base, sc), n_boot, rng, ratio=True))
            sd_r, sd_b = get(rem, sc, "sd").median(), get(base, sc, "sd").median()
            r["spread_ratio"] = float(sd_r / sd_b) if sd_b > 0 else np.nan
            r["controls"] = {k: boot_median_diff(get(f"{fam}/{k}", sc), get(rem, sc), n_boot, rng)
                             for k in CONTROLS if not get(f"{fam}/{k}", sc).empty}
            r["comparators"] = {k: boot_median_diff(get(k, sc), get(rem, sc), n_boot, rng)
                                for k in ("mclstm", "hybrid", f"{fam}/augment", f"{fam}/elasticity")
                                if not get(k, sc).empty}
            ts, tb = get(rem, sc, tab=top), get(base, sc, tab=top)
            if not ts.empty and not tb.empty:
                j = ts.index.intersection(tb.index)
                d = (ts.loc[j] - tb.loc[j]).dropna()
                if len(d):
                    idx = rng.integers(len(d), size=(n_boot, len(d)))
                    bs = np.median(d.values[idx], 1)
                    r["top1_difference"] = dict(est=float(d.median()), upper=float(np.quantile(bs, 0.95)))
            r["ablations"] = {arm: boot_median_diff(get(arm, sc), get(rem, sc), n_boot, rng)
                              for arm in sorted(set(a["arm"])) if arm.startswith(f"{rem}-no") and not get(arm, sc).empty}
            res["per_scenario"][sc] = r
        v_r, v_b = val.get(rem, np.nan), val.get(base, np.nan)
        c_r, c_b = cost.get(rem, np.nan), cost.get(base, np.nan)
        res["validation"] = dict(stress=float(v_r), none=float(v_b), within=bool(v_r >= v_b - tol))
        res["cost_ratio"] = float(c_r / c_b) if c_b else np.nan
        per = res["per_scenario"]
        res["H5"] = dict(
            reduction=all(p["reduction"]["est"] >= 0.10 for p in per.values()) if per else None,
            validation=res["validation"]["within"],
            spread=all(p["spread_ratio"] <= 0.75 for p in per.values()) if per else None,
            controls=all(len(p["controls"]) == len(CONTROLS) and all(c["ci"][0] > 0 for c in p["controls"].values())
                         for p in per.values()) if per else None,
            extremes=all(p.get("top1_difference", {}).get("upper", np.inf) <= tol for p in per.values()) if per else None,
            cost=bool(res["cost_ratio"] <= 2.0))
        result["families"][fam] = res
    (out_dir / "remedy_result.json").write_text(json.dumps(result, indent=2, default=float))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--choices", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    print(json.dumps(main(a.experiment, a.choices, a.out, a.n_boot), indent=2, default=float)[:4000])
