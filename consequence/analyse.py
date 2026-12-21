"""Phase 6: does choosing models by stress score move projected change toward the truth? (H7, A24)

    python -m consequence.analyse synthetic --scores gate1_result/gate1_scores.csv --outcomes gate1_outcomes.csv \
        --out consequence_synthetic/ [--remedy-outcomes remedy/outcomes.csv --remedy-runs RUN ...]
    python -m consequence.analyse hindcast --experiment camels_dsst_seeds.json --out consequence_dsst/ \
        [--remedy-experiment remedy_dsst.json]

Statistics: mean flow, Q5 (the 5th percentile of daily flow, low flow) and Q95 (the 95th, high flow).
Projected change of a statistic for one model at one site (A24): synthetic worlds, its value in the model's
simulation of the test years under the shifted climate minus that under the historical climate, against
the same difference of the noise-free truth; hindcasts (CAMELS-US dsst and prepost), its value in the
simulation of the test years minus the training years, both with observed forcing, against the observed
change. Hindcast pairs count only where the observed change is significant: a 95% block bootstrap over water
years (1,000 resamples within the training and within the test years) excludes 0.

Rules, all from the equally accurate seed set of each site (within 0.02 validation NSE of the best; all if
fewer than 10): stress-top-5 (lowest S), accuracy-top-5 (highest validation NSE), random-5 (1,000 draws:
the null), the ensemble of all equally accurate seeds, the stress-weighted ensemble (linear rank weights,
N + 1 - rank of S) and, where given, the ensemble of remedy-trained models. A rule's change is the mean of its
models' changes. Outcomes per rule and statistic: sign accuracy (share of pairs with the sign of the truth;
pairs with zero truth are left out) and median absolute error of the change (synthetic). H7: in synthetic
worlds, stress-top-5 gets the sign of Q5 change right at least 15 points more often than accuracy-top-5 and
above the 95th percentile of random-5; in hindcasts, more often than accuracy-top-5 with the basin-bootstrap
interval of the difference above 0. Every rule is reported, also where the stress score does not help.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STATS = {"mean": "mean", "Q5": "p05", "Q95": "p95"}
N_RANDOM, TOP = 1000, 5
SHIFTS = ("S1", "S2", "S3")


def kept(val: np.ndarray) -> np.ndarray:
    keep = val >= np.nanmax(val) - 0.02
    if keep.sum() < 10:
        keep[:] = np.isfinite(val)
    return keep


def rule_changes(change: np.ndarray, S: np.ndarray, val: np.ndarray, rng, remedy: float | None = None) -> dict:
    """change, S, val (N,) for one pair -> {rule: change}, plus the random-5 draws."""
    k = np.where(kept(val) & np.isfinite(change) & np.isfinite(S))[0]
    if len(k) < TOP:
        return {}
    c, s, v = change[k], S[k], val[k]
    order_s, order_v = np.argsort(s, kind="stable"), np.argsort(-v, kind="stable")
    rank = np.argsort(np.argsort(s, kind="stable")) + 1
    w = len(k) + 1 - rank
    out = dict(stress_top5=c[order_s[:TOP]].mean(), accuracy_top5=c[order_v[:TOP]].mean(), ensemble=c.mean(),
               stress_weighted=float(np.sum(w * c) / np.sum(w)))
    if remedy is not None and np.isfinite(remedy):
        out["remedy"] = remedy
    out["random5"] = np.array([c[rng.choice(len(k), TOP, replace=False)].mean() for _ in range(N_RANDOM)])
    return out


def score(pairs: list[dict], truth: np.ndarray) -> dict:
    """Sign accuracy and median absolute error per rule; random-5 as a distribution over its draws."""
    ok = np.array([bool(p) for p in pairs]) & np.isfinite(truth) & (truth != 0)
    idx = np.where(ok)[0]
    res = {"pairs": int(len(idx))}
    if not len(idx):
        return res
    rules = [r for r in pairs[idx[0]] if r != "random5"]
    for r in rules:
        est = np.array([pairs[i].get(r, np.nan) for i in idx])
        m = np.isfinite(est)
        res[r] = dict(sign_accuracy=float(np.mean(np.sign(est[m]) == np.sign(truth[idx][m]))),
                      median_abs_error=float(np.median(np.abs(est[m] - truth[idx][m]))), pairs=int(m.sum()))
    R = np.stack([pairs[i]["random5"] for i in idx])               # (pairs, draws)
    acc = (np.sign(R) == np.sign(truth[idx])[:, None]).mean(0)
    res["random5"] = dict(mean=float(acc.mean()), p95=float(np.quantile(acc, 0.95)), p05=float(np.quantile(acc, 0.05)))
    res["stress_minus_accuracy"] = res["stress_top5"]["sign_accuracy"] - res["accuracy_top5"]["sign_accuracy"]
    res["stress_above_random_p95"] = bool(res["stress_top5"]["sign_accuracy"] > res["random5"]["p95"])
    return res


def boot_difference(pairs, truth, n_boot: int, rng) -> dict:
    """Basin bootstrap of the sign-accuracy difference stress-top-5 minus accuracy-top-5."""
    ok = [i for i, p in enumerate(pairs) if p and np.isfinite(truth[i]) and truth[i] != 0]
    if not ok:
        return {}
    hit = lambda r: np.array([np.sign(pairs[i][r]) == np.sign(truth[i]) for i in ok], float)
    d = hit("stress_top5") - hit("accuracy_top5")
    b = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)])
    return dict(est=float(d.mean()), ci=[float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], pairs=len(d))


# --------------------------------------------------------------------------------------------------
# Synthetic worlds (Gate 1 seed sets)
# --------------------------------------------------------------------------------------------------
def remedy_final(runs) -> list[str]:
    """The stress-trained final runs (seeds 11-15, no ablation) among a remedy experiment's run names."""
    return [r for r in runs if "_stress_" in r and "_no" not in r.split("_seed")[0].split("_stress_")[1]
            and int(r.split("_seed")[1][:3]) >= 11]


def synthetic(scores_csv: Path, outcomes_csv: Path, out: Path, remedy_outcomes: Path | None = None,
              remedy_runs: list[str] | None = None, group: str = "gate1_regional_A", seed: int = 2032) -> dict:
    rng = np.random.default_rng(seed)
    sc = pd.read_csv(scores_csv, dtype={"basin": str})
    sc = sc[sc["group"] == group]
    o = pd.read_csv(outcomes_csv, dtype={"basin": str})
    o = o[o["run"].isin(sc["run"])]
    rem = None
    if remedy_outcomes:
        r = pd.read_csv(remedy_outcomes, dtype={"basin": str})
        rem = r[r["run"].isin(remedy_runs or remedy_final(r["run"].unique()))]
    result = {"group": group, "stats": {}}
    for name, col in STATS.items():
        piv = o.pivot_table(index=["basin", "run"], columns="scenario", values=f"sim_{col}")
        tru = o.groupby(["basin", "scenario"])[f"true_{col}"].first().unstack("scenario")
        pairs, truth = [], []
        for b, g in sc.groupby("basin"):
            runs, S, val = g["run"].values, g["S"].values, g["val_nse"].values
            for sh in SHIFTS:
                ch = np.array([piv.loc[(b, r), sh] - piv.loc[(b, r), "hist"] if (b, r) in piv.index else np.nan for r in runs])
                rv = None
                if rem is not None:
                    rr = rem[rem["basin"] == b].pivot_table(index="run", columns="scenario", values=f"sim_{col}")
                    if sh in rr and "hist" in rr:
                        rv = float((rr[sh] - rr["hist"]).mean())
                pairs.append(rule_changes(ch, S, val, rng, rv))
                truth.append(tru.loc[b, sh] - tru.loc[b, "hist"] if b in tru.index else np.nan)
        result["stats"][name] = score(pairs, np.array(truth, float))
    q5 = result["stats"]["Q5"]
    result["H7_synthetic"] = bool(q5.get("stress_minus_accuracy", -1) >= 0.15 and q5.get("stress_above_random_p95", False))
    out.mkdir(parents=True, exist_ok=True)
    (out / "consequence_synthetic.json").write_text(json.dumps(result, indent=2, default=float))
    return result


# --------------------------------------------------------------------------------------------------
# Hindcasts (CAMELS-US seed sets)
# --------------------------------------------------------------------------------------------------
def _stat(x: np.ndarray, col: str) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return np.nan
    return float(np.mean(x)) if col == "mean" else float(np.quantile(x, 0.05 if col == "p05" else 0.95))


def observed_change(obs: np.ndarray, wy: np.ndarray, tr: np.ndarray, te: np.ndarray, col: str, rng,
                    n_boot: int = 1000) -> tuple[float, bool]:
    """Observed change (test minus training years) and whether its 95% block bootstrap excludes 0."""
    est = _stat(obs[te], col) - _stat(obs[tr], col)
    ytr, yte = np.unique(wy[tr]), np.unique(wy[te])
    if not np.isfinite(est) or len(ytr) < 3 or len(yte) < 3:
        return est, False
    by = {y: obs[wy == y] for y in np.unique(wy)}
    trm = {y: tr[wy == y] for y in ytr}
    tem = {y: te[wy == y] for y in yte}
    b = np.empty(n_boot)
    for k in range(n_boot):
        a = np.concatenate([by[y][trm[y]] for y in rng.choice(ytr, len(ytr))])
        c = np.concatenate([by[y][tem[y]] for y in rng.choice(yte, len(yte))])
        b[k] = _stat(c, col) - _stat(a, col)
    lo, hi = np.nanquantile(b, [0.025, 0.975])
    return est, bool(lo > 0 or hi < 0)


def model_changes(exp: dict, ad, runs: list[str], col: str) -> pd.DataFrame:
    """Per run and site: the model's change of the statistic, test minus training years (observed forcing)."""
    out = Path(exp["out"])
    rec = ad.record()
    s_tr, e_tr = rec.periods["train"]
    s_te, e_te = rec.periods["test"]
    trm, tem = rec.mask("train")[s_tr:e_tr], rec.mask("test")[s_te:e_te]
    rows = []
    for run in runs:
        z = np.load(out / "sims" / f"{run}.npz", allow_pickle=False)
        basins = list(z["basins"])
        test_key = [k for k in z.files if k not in ("basins", "epoch", "train", "dates_train", "valid", "dates_valid",
                                                    "dates_test", "hist")][0]
        for j, b in enumerate(basins):
            i = rec.sites.index(b)
            a = _stat(np.where(trm[:, i], z["train"][:, j], np.nan), col)
            c = _stat(np.where(tem[:, i], z[test_key][:, j], np.nan), col)
            rows.append(dict(run=run, basin=b, change=c - a))
    return pd.DataFrame(rows)


def hindcast(exp_path: Path, out: Path, remedy_exp: Path | None = None, n_boot: int = 2000, seed: int = 2033) -> dict:
    from camels import analyse_gate2 as G2
    from zoo import adapters
    rng = np.random.default_rng(seed)
    exp = json.loads(Path(exp_path).read_text())
    ad = adapters.load(exp)
    d = G2.split_arrays(exp, ad)
    o = pd.read_csv(Path(exp["out"]) / "outcomes.csv", dtype={"basin": str})
    run_of = {G2._seed(r): r for r in o["run"].unique()}
    runs = [run_of[s] for s in d["seeds"]]
    rec = ad.record()
    wy = (rec.dates.year + (rec.dates.month >= 10)).values
    rexp = json.loads(Path(remedy_exp).read_text()) if remedy_exp else None
    result = {"split": ad.split, "stats": {}}
    for name, col in STATS.items():
        mc = model_changes(exp, ad, runs, col).pivot_table(index="basin", columns="run", values="change")
        rc = None
        if rexp:
            rruns = [json.loads(Path(p).read_text())["name"] for p in Path(rexp["configs"]).read_text().split()]
            rruns = [r for r in remedy_final(rruns) if (Path(rexp["out"]) / "sims" / f"{r}.npz").exists()]
            if rruns:
                rc = model_changes(rexp, adapters.load(rexp), rruns, col).groupby("basin")["change"].mean()
        pairs, truth = [], []
        for c, b in enumerate(d["basins"]):
            i = rec.sites.index(b)
            est, sig = observed_change(rec.y[:, i].astype(float), wy, rec.mask("train")[:, i], rec.mask("test")[:, i], col, rng)
            ch = mc.reindex(index=[b], columns=runs).values[0] if b in mc.index else np.full(len(runs), np.nan)
            pairs.append(rule_changes(ch, d["S"][c], d["val"][c], rng, None if rc is None else rc.get(b)) if sig else {})
            truth.append(est)
        truth = np.array(truth, float)
        r = score(pairs, truth)
        r["stress_vs_accuracy"] = boot_difference(pairs, truth, n_boot, rng)
        r["significant_basins"] = int(sum(bool(p) for p in pairs))
        result["stats"][name] = r
    q = result["stats"]["Q5"].get("stress_vs_accuracy", {})
    result["H7_hindcast"] = bool(q and q["est"] > 0 and q["ci"][0] > 0)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"consequence_{ad.split}.json").write_text(json.dumps(result, indent=2, default=float))
    return result


# --------------------------------------------------------------------------------------------------
# CMIP6 disagreement (cut-list item 4): the analysis, given projected changes under CMIP6 forcing
# --------------------------------------------------------------------------------------------------
def disagreement(change: np.ndarray, val: np.ndarray, S: np.ndarray, rng, threshold: float = 0.2) -> dict:
    """change, val, S (C, N): per site, the share of equally accurate models projecting the minority sign.
    A site disagrees if that share is at least `threshold`. Reported for the equally accurate set, the
    stress-top-5 and the random-5 null (1,000 draws)."""
    def minority(c):
        c = c[np.isfinite(c) & (c != 0)]
        return min((c > 0).mean(), (c < 0).mean()) if len(c) else np.nan
    full, top, rnd = [], [], []
    for i in range(change.shape[0]):
        k = np.where(kept(val[i]) & np.isfinite(change[i]) & np.isfinite(S[i]))[0]
        if len(k) < TOP:
            continue
        c = change[i, k]
        full.append(minority(c) >= threshold)
        top.append(minority(c[np.argsort(S[i, k])[:TOP]]) >= threshold)
        rnd.append([minority(c[rng.choice(len(k), TOP, replace=False)]) >= threshold for _ in range(N_RANDOM)])
    rnd = np.array(rnd, float).mean(0)
    return dict(sites=len(full), share_equally_accurate=float(np.mean(full)), share_stress_top5=float(np.mean(top)),
                random5_p05=float(np.quantile(rnd, 0.05)), random5_mean=float(rnd.mean()),
                reduces=bool(np.mean(top) < np.quantile(rnd, 0.05)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("--scores", required=True, type=Path); s.add_argument("--outcomes", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path); s.add_argument("--group", default="gate1_regional_A")
    s.add_argument("--remedy-outcomes", type=Path); s.add_argument("--remedy-runs", nargs="*")
    h = sub.add_parser("hindcast")
    h.add_argument("--experiment", required=True, type=Path); h.add_argument("--out", required=True, type=Path)
    h.add_argument("--remedy-experiment", type=Path)
    a = ap.parse_args()
    if a.cmd == "synthetic":
        r = synthetic(a.scores, a.outcomes, a.out, a.remedy_outcomes, a.remedy_runs, a.group)
    else:
        r = hindcast(a.experiment, a.out, a.remedy_experiment)
    print(json.dumps(r, indent=1, default=float)[:3000])
