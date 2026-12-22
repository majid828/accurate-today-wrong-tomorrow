"""Gate 1 secondary analyses (DECISIONS.md, section 6). They are reported; they do not change the decision.

    python secondary_gate1.py --primary gate1_result/ --outcomes gate1_outcomes.csv --battery battery/ \
        --baselines baselines/ --sims sims/ --decomp decomp/ --phase0 /path/to/phase0_data --out gate1_secondary/

Inputs: the primary analysis (analyse_gate1.py: gate1_scores.csv and gate1_decision.json, for the scores,
the seed sets and the interval level), and the tables of evaluate_shifts.py, run_battery.py,
run_baselines.py and decompose.py. For each configuration (regional and local, A and B, each noise level):

1. S against each secondary baseline, the same within-pair correlations and crossed bootstrap as the primary
   rule, with every baseline oriented so that larger is better:
     water balance      -|relative error of total flow over the training years|
     input gradient     -mean input-gradient norm
     elasticity         -distance between the model's and the observed precipitation elasticity and
                        temperature sensitivity of mean flow (each difference over the observed estimate's
                        standard error)
     ensemble deviation -RMSE between the model's future-period flow and the median of the equally
                        accurate seeds, over the SD of that median (uses unlabelled future inputs)
   and S_P against validation NSE.
2. Compute-matched selections among the equally accurate seeds, per catchment-shift pair: future NSE of
   the mean flow of the stress top 5 (lowest S, ties to higher validation NSE), the accuracy top 5
   (highest validation NSE, ties to lower S), 1,000 random fives and all equally accurate seeds.
3. Violation decomposition: per test family, the shared part (the violation of the all-seed ensemble, from
   decompose.py) and the seed-specific part (mean member violation at the same placements minus it).
   1-3 form one Holm family per configuration (two-sided bootstrap p-values; one-sided for 3).
4. H1 spread per shift; secondary outcomes (KGE, RMSE, error in the projected change of mean flow and of
   the 5th percentile of daily flow, against the noise-free truth), a second Holm family; a mixed model
   (OOD error ~ S + ID error + shift, random intercept per catchment); selection regret (top 1 and top 5)
   and AUROC for catastrophic failure (historical-period test NSE minus future NSE above 0.2).
Writes secondary.json, comparisons.csv, selections.csv and decomposition.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import oc_simulation as OC                     # noqa: E402
import stress_tests as ST                      # noqa: E402
from analyse_gate1 import TEST_FAMILY, parse_run   # noqa: E402
from generator import TRAIN                    # noqa: E402

SHIFTS = ("S1", "S2", "S3")
N_BOOT = 2000
BOOT_SEED = 2028
N_RANDOM5 = 1000
TOP = 5
CATASTROPHE = 0.2
BASELINES = ("water_balance", "input_gradient", "elasticity", "ensemble_deviation")
OUTCOMES2 = ("kge", "rmse", "change_mean", "change_p05")


# --------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------
def holm(p: dict) -> dict:
    """Holm-adjusted p-values for a family {name: p}; NaN entries are left out."""
    items = sorted(((v, k) for k, v in p.items() if v is not None and not np.isnan(v)))
    m, out, run = len(items), {k: np.nan for k in p}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def boot_p(v: np.ndarray, one_sided: bool = False) -> float:
    """Bootstrap p-value against 0: two-sided (default) or for 'greater than 0'."""
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan
    if one_sided:
        return float(max(np.mean(v <= 0), 1.0 / len(v)))
    return float(min(1.0, 2 * max(min(np.mean(v <= 0), np.mean(v >= 0)), 1.0 / len(v))))


def interval(v: np.ndarray, lev: float) -> list[float]:
    a = (1 - lev) / 2
    return [float(x) for x in np.nanquantile(v, [a, 1 - a])] if np.isfinite(v).any() else [np.nan, np.nan]


def oriented_rhos(X: np.ndarray, sign: float, F: np.ndarray, keep: np.ndarray, W_seed: np.ndarray) -> np.ndarray:
    """Within-pair Spearman correlation (mid-ranks, bootstrap multiplicities as weights) of a score X, (C, N)
    or (C, K, N), with the outcome F (C, K, N), times sign; (B, C, K)."""
    C, K, N = F.shape
    Wc = (W_seed[:, None, :] * keep[None]).astype(np.float32)
    W = np.repeat(Wc, K, axis=1)
    rF = OC._midranks(F.reshape(C * K, N), W)
    Xr = X.reshape(C * K, N) if X.ndim == 3 else np.repeat(X, K, axis=0)
    return (sign * OC._wcorr(OC._midranks(Xr, W), rF, W)).reshape(-1, C, K)


def delta_rho(a: tuple, b: tuple, F: np.ndarray, keep: np.ndarray, n_boot: int, rng, lev: float,
              shifts=(0, 1, 2)) -> dict:
    """Mean over pairs of rho(a) - rho(b), a and b = (score, sign), with the crossed bootstrap of the primary
    rule. Seeds with a missing value of either score are left out of the pairs where it is missing."""
    (Xa, sa), (Xb, sb) = a, b
    C, K, N = F.shape
    miss = np.zeros((C, N), bool)
    for X in (Xa, Xb):
        m = np.isnan(X)
        miss |= m.any(1) if X.ndim == 3 else m
    kp = keep & ~miss
    Xa, Xb = np.nan_to_num(Xa), np.nan_to_num(Xb)
    one = np.ones((1, N))
    d0 = oriented_rhos(Xa, sa, F, kp, one) - oriented_rhos(Xb, sb, F, kp, one)
    est = OC.summarise(d0, np.ones((1, C)), shifts)[0]
    dd = d0[0][:, list(shifts)]
    boots = []
    for s in range(0, n_boot, 250):
        nb = min(250, n_boot - s)
        Ws = rng.multinomial(N, np.full(N, 1.0 / N), size=nb).astype(np.float32)
        Wcat = rng.multinomial(C, np.full(C, 1.0 / C), size=nb).astype(np.float32)
        d = oriented_rhos(Xa, sa, F, kp, Ws) - oriented_rhos(Xb, sb, F, kp, Ws)
        boots.append(OC.summarise(d, Wcat, shifts))
    v = np.concatenate(boots) if boots else np.array([np.nan])
    return dict(est=float(est), ci=interval(v, lev), p=boot_p(v),
                share_pairs=float(np.nanmean(np.where(np.isnan(dd), np.nan, dd > 0))))


def cat_boot(x: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """Bootstrap over catchments of the mean of a per-catchment statistic x (C,), NaNs left out."""
    ok = ~np.isnan(x)
    x = x[ok]
    if len(x) == 0:
        return np.full(n_boot, np.nan)
    W = rng.multinomial(len(x), np.full(len(x), 1.0 / len(x)), size=n_boot)
    return (W * x).sum(1) / W.sum(1)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve of score for the positive label (mid-ranks for ties)."""
    ok = ~(np.isnan(score) | np.isnan(label))
    s, y = score[ok], label[ok].astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def noise_of_group(group: str) -> str:
    prefix = group.split("_")[0]
    return "primary" if prefix == "gate1" else prefix.split("-", 1)[1]


def load_groups(scores: pd.DataFrame, outcomes: pd.DataFrame) -> dict:
    """Per configuration: catchments, seeds, run names and every array of the analyses."""
    o = outcomes.set_index(["run", "basin", "scenario"])
    o = o[~o.index.duplicated()]
    groups = {}
    for name, g in scores.groupby("group"):
        basins = sorted(g["basin"].unique())
        seeds = sorted(g["seed"].unique())
        piv = lambda col: g.pivot_table(index="basin", columns="seed", values=col, aggfunc="first").reindex(
            index=basins, columns=seeds).values
        runs = g.pivot(index="basin", columns="seed", values="run").reindex(index=basins, columns=seeds).values
        C, N = runs.shape

        def oc(col, sc):
            if col not in o.columns:
                return np.full((C, N), np.nan)
            idx = pd.MultiIndex.from_arrays([runs.ravel(), np.repeat(basins, N), np.full(C * N, sc)])
            return o[col].reindex(idx).values.reshape(C, N).astype(float)

        d = dict(basins=basins, seeds=seeds, runs=runs, val=piv("val_nse"), S=piv("S"), SP=piv("SP"),
                 Snm=np.stack([piv(f"Snm_{s}") for s in SHIFTS], 1), F=np.stack([piv(f"nse_{s}") for s in SHIFTS], 1),
                 hist_nse=oc("test_nse", "hist"), wb=oc("train_wb_error", "hist"),
                 T1_returned=piv("T1_returned") if "T1_returned" in g else np.full((C, N), np.nan))
        d["kge"] = np.stack([oc("test_kge", s) for s in SHIFTS], 1)
        d["rmse"] = np.stack([oc("test_rmse", s) for s in SHIFTS], 1)
        for stat in ("mean", "p05"):
            h_sim, h_true = oc(f"sim_{stat}", "hist"), oc(f"true_{stat}", "hist")
            errs = []
            for s in SHIFTS:
                with np.errstate(invalid="ignore", divide="ignore"):
                    errs.append(np.abs((oc(f"sim_{stat}", s) - h_sim) - (oc(f"true_{stat}", s) - h_true)) / h_true)
            d[f"change_{stat}"] = np.stack(errs, 1)
        d["keep"] = OC.kept_mask(d["val"])
        groups[name] = d
    return groups


def observed_elasticities(ds_dir: Path, basins: list[str]) -> pd.DataFrame:
    """Precipitation elasticity and temperature sensitivity of mean flow from interannual variability of
    the observed (noisy) record: water years Oct 1983 - Sep 2004 (the training years), regression of
    (Q_y - mean Q) / mean Q on (P_y - mean P) / mean P and T_y - mean T, with OLS standard errors."""
    import xarray as xr
    rows = []
    for b in basins:
        with xr.open_dataset(Path(ds_dir) / "time_series" / f"{b}.nc") as d:
            df = pd.DataFrame({"P": d["prcp"].values, "T": d["tmean"].values, "Q": d["qobs"].values},
                              index=pd.DatetimeIndex(d["date"].values))
        df = df.loc["1983-10-01":TRAIN[1]]
        wy = df.index.year + (df.index.month >= 10)
        a = df.groupby(wy).mean()
        x1 = (a["P"] - a["P"].mean()) / a["P"].mean()
        x2 = a["T"] - a["T"].mean()
        y = (a["Q"] - a["Q"].mean()) / a["Q"].mean()
        X = np.column_stack([np.ones(len(a)), x1, x2])
        beta, *_ = np.linalg.lstsq(X, y.values, rcond=None)
        res = y.values - X @ beta
        s2 = res @ res / max(len(a) - 3, 1)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        rows.append(dict(basin=b, eps_p_obs=beta[1], sens_t_obs=beta[2], se_eps_p=se[1], se_sens_t=se[2],
                         n_years=len(a)))
    return pd.DataFrame(rows).set_index("basin")


def baseline_arrays(g: dict, base: pd.DataFrame | None, obs_el: pd.DataFrame | None) -> dict:
    C, N = g["runs"].shape
    out = {"water_balance": -np.abs(g["wb"])}
    if base is not None:
        b = base.set_index(["run", "basin"])
        b = b[~b.index.duplicated()]
        idx = pd.MultiIndex.from_arrays([g["runs"].ravel(), np.repeat(g["basins"], N)])
        get = lambda c: b[c].reindex(idx).values.reshape(C, N).astype(float)
        out["input_gradient"] = -get("grad_norm")
        if obs_el is not None:
            e = obs_el.reindex(g["basins"])
            dist = np.sqrt(((get("eps_p_model") - e["eps_p_obs"].values[:, None]) / e["se_eps_p"].values[:, None]) ** 2
                           + ((get("sens_t_model") - e["sens_t_obs"].values[:, None]) / e["se_sens_t"].values[:, None]) ** 2)
            out["elasticity"] = -dist
    return out


def load_sims(sims_dir: Path, run: str) -> dict | None:
    f = Path(sims_dir) / f"{run}.npz"
    if not f.exists():
        return None
    with np.load(f, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def future_arrays(g: dict, sims_dir: Path, ds_root: Path) -> dict:
    """Per shift and catchment: the seeds' daily future flows (N, days) and the observed future flow."""
    import xarray as xr
    C, N = g["runs"].shape
    cache = {}
    out = {s: [None] * C for s in SHIFTS}
    obs = {s: [None] * C for s in SHIFTS}
    for c, basin in enumerate(g["basins"]):
        for s in SHIFTS:
            rows, dates = [], None
            for i in range(N):
                run = g["runs"][c, i]
                if run not in cache:
                    cache.clear() if len(cache) > 64 else None
                    cache[run] = load_sims(sims_dir, run)
                z = cache[run]
                if z is None or s not in z:
                    rows.append(None); continue
                j = list(z["basins"]).index(basin) if basin in z["basins"] else None
                rows.append(None if j is None else z[s][:, j].astype(float))
                dates = z["dates_test"] if dates is None else dates
            if dates is None:
                continue
            T = len(dates)
            out[s][c] = np.stack([r if r is not None else np.full(T, np.nan) for r in rows])
            with xr.open_dataset(Path(ds_root) / s / "time_series" / f"{basin}.nc") as d:
                obs[s][c] = d["qobs"].sel(date=pd.DatetimeIndex(dates)).values.astype(float)
    return dict(sims=out, obs=obs)


# --------------------------------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------------------------------
def ensemble_deviation(g: dict, fut: dict) -> np.ndarray:
    """(C, K, N): RMSE between each seed's future flow and the median of the equally accurate seeds,
    over the SD of that median; larger = further from the seed median."""
    C, N = g["runs"].shape
    D = np.full((C, len(SHIFTS), N), np.nan)
    for k, s in enumerate(SHIFTS):
        for c in range(C):
            Y = fut["sims"][s][c]
            if Y is None:
                continue
            med = np.nanmedian(Y[g["keep"][c]], axis=0)
            sd = np.nanstd(med)
            with np.errstate(invalid="ignore"):
                D[c, k] = np.sqrt(np.nanmean((Y - med[None]) ** 2, axis=1)) / sd
    return D


def _order(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    return np.lexsort((secondary, primary))          # sort by primary, ties by secondary


def selections(g: dict, fut: dict, rng, n_random: int = N_RANDOM5, top: int = TOP) -> pd.DataFrame:
    """Future NSE of the mean flow of each selection, per catchment-shift pair (among equally accurate seeds).
    Random fives use the identity SSE(mean of a set) = 1' G_set 1 / |set|^2 with G the residual Gram matrix."""
    rows = []
    for c, basin in enumerate(g["basins"]):
        idx = np.where(g["keep"][c])[0]
        for k, s in enumerate(SHIFTS):
            Y, o = fut["sims"][s][c], fut["obs"][s][c]
            if Y is None or len(idx) < top:
                continue
            Yk = Y[idx]
            ok = ~np.isnan(o) & ~np.isnan(Yk).any(0)
            E = Yk[:, ok] - o[ok][None]
            G = E @ E.T
            sst = np.sum((o[ok] - o[ok].mean()) ** 2)
            nse_of = lambda sel: 1.0 - G[np.ix_(sel, sel)].sum() / len(sel) ** 2 / sst
            S, val = g["S"][c, idx], g["val"][c, idx]
            st = _order(S, -val)[:top]
            ac = _order(-val, S)[:top]
            rnd = np.array([nse_of(rng.choice(len(idx), top, replace=False)) for _ in range(n_random)])
            n_st = nse_of(st)
            rows.append(dict(basin=basin, shift=s, n_kept=len(idx), nse_stress5=n_st, nse_accuracy5=nse_of(ac),
                             nse_all=nse_of(np.arange(len(idx))), nse_random5_mean=float(rnd.mean()),
                             nse_random5_median=float(np.median(rnd)),
                             stress5_percentile=float(np.mean(rnd < n_st) + 0.5 * np.mean(rnd == n_st))))
    return pd.DataFrame(rows)


def decomposition(group_runs: dict, decomp_dir: Path, battery_dir: Path) -> pd.DataFrame:
    """Per decomposition group, catchment and test family: mean member violation, shared part (ensemble) and
    seed-specific part, at the ensemble's placements."""
    rows = []
    for f in sorted(Path(decomp_dir).glob("*.csv")):
        e = pd.read_csv(f)
        e = e[e["test"].isin(TEST_FAMILY)]
        if e.empty:
            continue
        group = e["group"].iloc[0]
        ev = ST.violations(e, None, t1_bound=ST.T1_BOUND)
        key = ["catchment", "t0", "test", "size"]
        members = []
        for run in group_runs.get(group, []):
            bf = Path(battery_dir) / f"{run}.csv"
            if bf.exists():
                b = pd.read_csv(bf, usecols=key + ["value"])
                b = b.merge(ev[key], on=key)
                members.append(ST.violations(b, None, t1_bound=ST.T1_BOUND).assign(run=run))
        if not members:
            continue
        m = pd.concat(members)
        mm = m.groupby(key)["violation"].mean().rename("member_mean")
        both = ev.set_index(key)[["violation", "basin"]].rename(columns={"violation": "shared"}).join(mm, how="inner")
        both = both.reset_index()
        both["family"] = both["test"].map(TEST_FAMILY)
        agg = both.groupby(["basin", "family"])[["member_mean", "shared"]].mean().reset_index()
        agg["seed_specific"] = agg["member_mean"] - agg["shared"]
        agg.insert(0, "group", group)
        agg["n_members"] = int(e["n_members"].iloc[0]) if "n_members" in e else np.nan
        rows.append(agg)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def config_of_decomp(group: str) -> str:
    """decompose.py group -> configuration name of the scores table (local catchments pooled)."""
    parts = group.split("_")
    return f"{parts[0]}_regional_{parts[-1]}" if parts[1] == "regional" else f"{parts[0]}_local_{parts[-1]}"


def regret_auroc(g: dict, rng, n_boot: int, lev: float) -> dict:
    C, K, N = g["F"].shape
    r1 = {"S": np.full((C, K), np.nan), "val": np.full((C, K), np.nan)}
    r5 = {"S": np.full((C, K), np.nan), "val": np.full((C, K), np.nan)}
    for c in range(C):
        idx = np.where(g["keep"][c])[0]
        if len(idx) < TOP:
            continue
        S, val = g["S"][c, idx], g["val"][c, idx]
        for k in range(K):
            f = g["F"][c, k, idx]
            best1, best5 = np.max(f), np.mean(np.sort(f)[-TOP:])
            for name, order in (("S", _order(S, -val)), ("val", _order(-val, S))):
                r1[name][c, k] = best1 - f[order[0]]
                r5[name][c, k] = best5 - np.mean(f[order[:TOP]])
    out = {}
    for name, r in (("top1", r1), ("top5", r5)):
        diff = np.nanmean(r["val"] - r["S"], axis=1)        # > 0: choosing by S loses less
        v = cat_boot(diff, n_boot, rng)
        out[f"regret_{name}"] = dict(S=float(np.nanmean(r["S"])), val=float(np.nanmean(r["val"])),
                                     val_minus_S=float(np.nanmean(diff)), ci=interval(v, lev), p=boot_p(v))
    # AUROC for catastrophic failure, pooled over kept seeds of all pairs
    keep3 = np.repeat(g["keep"][:, None, :], K, 1)
    label = ((g["hist_nse"][:, None, :] - g["F"]) > CATASTROPHE).astype(float)
    label[~keep3] = np.nan
    s_score = np.repeat(g["S"][:, None, :], K, 1)
    v_rank = np.stack([rankdata(-g["val"][c]) for c in range(C)])        # within catchment: high = low NSE
    v_score = np.repeat(v_rank[:, None, :], K, 1)
    a_s, a_v = auroc(s_score.ravel(), label.ravel()), auroc(v_score.ravel(), label.ravel())
    boots = []
    for _ in range(n_boot):
        w = rng.integers(0, C, C)
        boots.append(auroc(s_score[w].ravel(), label[w].ravel()) - auroc(v_score[w].ravel(), label[w].ravel()))
    v = np.array(boots)
    out["auroc_catastrophe"] = dict(S=a_s, val=a_v, S_minus_val=a_s - a_v if np.isfinite(a_s + a_v) else np.nan,
                                    ci=interval(v, lev), p=boot_p(v), positives=int(np.nansum(label)),
                                    cases=int(np.sum(~np.isnan(label))))
    return out


def mixed_model(g: dict) -> dict:
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return {"error": "statsmodels is not installed (pip install statsmodels)"}
    n_cat, K, N = g["F"].shape          # not "C": patsy would take a local C for its C() in the formula
    rows = []
    for c in range(n_cat):
        for k in range(K):
            for i in np.where(g["keep"][c])[0]:
                rows.append(dict(basin=g["basins"][c], shift=SHIFTS[k], ood_err=1 - g["F"][c, k, i],
                                 id_err=1 - g["val"][c, i], S=g["S"][c, i]))
    df = pd.DataFrame(rows).dropna()
    df["S_z"] = (df["S"] - df["S"].mean()) / df["S"].std()
    try:
        fit = smf.mixedlm("ood_err ~ S_z + id_err + C(shift)", df, groups=df["basin"]).fit(reml=True)
    except Exception as e:                      # noqa: BLE001  (report, do not stop the other analyses)
        return {"error": f"{type(e).__name__}: {e}"}
    ci = fit.conf_int()
    return dict(n=len(df), coef_S_per_sd=float(fit.params["S_z"]), ci_S=[float(x) for x in ci.loc["S_z"]],
                p_S=float(fit.pvalues["S_z"]), coef_id_err=float(fit.params["id_err"]),
                ci_id_err=[float(x) for x in ci.loc["id_err"]], p_id_err=float(fit.pvalues["id_err"]))


def analyse_config(name: str, g: dict, base, obs_el, sims_dir, ds_root, decomp: pd.DataFrame,
                   lev: float, n_boot: int, rng) -> tuple[dict, list, pd.DataFrame]:
    F, keep = g["F"], g["keep"]
    comps, family = [], {}
    Sx = (g["S"], -1.0)
    bl = baseline_arrays(g, base, obs_el)
    fut = future_arrays(g, sims_dir, ds_root) if sims_dir else None
    if fut is not None:
        bl["ensemble_deviation"] = -ensemble_deviation(g, fut)
    for b in BASELINES:
        if b in bl and np.isfinite(bl[b]).any():
            r = delta_rho(Sx, (bl[b], 1.0), F, keep, n_boot, rng, lev)
            comps.append(dict(group=name, family="secondary", comparison=f"S vs {b}", **r))
            family[f"S vs {b}"] = r["p"]
    r = delta_rho((g["SP"], -1.0), (g["val"], 1.0), F, keep, n_boot, rng, lev)
    comps.append(dict(group=name, family="secondary", comparison="S_P vs validation NSE", **r))
    family["S_P vs validation NSE"] = r["p"]
    out = {}
    # 2. compute-matched selections
    sel = pd.DataFrame()
    if fut is not None:
        sel = selections(g, fut, rng)
        if not sel.empty:
            sel.insert(0, "group", name)
            for label, x in (("stress5 - accuracy5", (sel["nse_stress5"] - sel["nse_accuracy5"])),
                             ("stress5 percentile among random fives - 0.5", sel["stress5_percentile"] - 0.5),
                             ("stress5 - all-seed ensemble", sel["nse_stress5"] - sel["nse_all"])):
                per_c = x.groupby(sel["basin"]).mean().values
                v = cat_boot(per_c, n_boot, rng)
                comps.append(dict(group=name, family="secondary", comparison=f"selection: {label}",
                                  est=float(np.mean(per_c)), ci=interval(v, lev), p=boot_p(v)))
                family[f"selection: {label}"] = boot_p(v)
            out["selections_mean_nse"] = {c: float(sel[c].mean()) for c in
                                          ("nse_stress5", "nse_accuracy5", "nse_random5_mean", "nse_all")}
    # 3. decomposition
    dsub = decomp[decomp["group"].map(config_of_decomp) == name] if not decomp.empty else decomp
    if not dsub.empty:
        per_c = dsub.groupby("basin")[["member_mean", "shared", "seed_specific"]].sum()
        for part in ("shared", "seed_specific"):
            v = cat_boot(per_c[part].values, n_boot, rng)
            comps.append(dict(group=name, family="secondary", comparison=f"decomposition: {part} part > 0",
                              est=float(per_c[part].mean()), ci=interval(v, lev), p=boot_p(v, one_sided=True)))
            family[f"decomposition: {part} part > 0"] = boot_p(v, one_sided=True)
        fam = dsub.groupby("family")[["member_mean", "shared", "seed_specific"]].mean()
        with np.errstate(invalid="ignore", divide="ignore"):
            fam["shared_share"] = fam["shared"] / fam["member_mean"]
        out["decomposition_by_family"] = fam.round(6).to_dict(orient="index")
        tot = dsub[["member_mean", "shared"]].sum()
        out["decomposition_shared_share"] = float(tot["shared"] / tot["member_mean"]) if tot["member_mean"] > 0 else np.nan
    adj = holm(family)
    for c in comps:
        c["p_holm"] = adj.get(c["comparison"], np.nan)
    # 4. secondary outcomes, H1 per shift, mixed model, regret and AUROC
    fam2 = {}
    for oname in OUTCOMES2:
        Y = g[oname]
        if not np.isfinite(Y).any():
            continue
        Yo = Y if oname == "kge" else -Y                      # larger = better
        Yo = np.where(np.isnan(Yo), np.nanmin(Yo) - 1.0, Yo)   # a missing outcome ranks last
        r = delta_rho(Sx, (g["val"], 1.0), Yo, keep, n_boot, rng, lev)
        comps.append(dict(group=name, family="secondary outcomes", comparison=f"S vs validation NSE, outcome {oname}", **r))
        fam2[f"S vs validation NSE, outcome {oname}"] = r["p"]
    adj2 = holm(fam2)
    for c in comps:
        if c["family"] == "secondary outcomes":
            c["p_holm"] = adj2.get(c["comparison"], np.nan)
    sd = np.nanstd(F, axis=2, ddof=1)
    out["h1_median_sd_future_nse_by_shift"] = {s: float(np.nanmedian(sd[:, k])) for k, s in enumerate(SHIFTS)}
    out["mixed_model"] = mixed_model(g)
    out.update(regret_auroc(g, rng, n_boot, lev))
    out["seeds"], out["catchments"] = len(g["seeds"]), len(g["basins"])
    out["mean_equally_accurate_seeds"] = float(keep.sum(1).mean())
    return out, comps, sel


def main(primary: Path, outcomes_csv: Path, out_dir: Path, battery_dir: Path | None = None,
         baselines_dir: Path | None = None, sims_dir: Path | None = None, decomp_dir: Path | None = None,
         phase0: Path | None = None, n_boot: int = N_BOOT, seed: int = BOOT_SEED, groups: list[str] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scores = pd.read_csv(Path(primary) / "gate1_scores.csv")
    decision = json.loads((Path(primary) / "gate1_decision.json").read_text())
    lev = float(decision.get("level", 0.95))
    outcomes = pd.read_csv(outcomes_csv)
    G = load_groups(scores, outcomes)
    base = None
    if baselines_dir and any(Path(baselines_dir).glob("*.csv")):
        base = pd.concat([pd.read_csv(f) for f in sorted(Path(baselines_dir).glob("*.csv"))], ignore_index=True)
    group_runs = {}
    for run in outcomes["run"].unique():
        m = parse_run(run)
        if m:
            mid = "regional" if m["setting"] == "regional" else f"local_{m['local_basin']}"
            group_runs.setdefault(f"{m['prefix']}_{mid}_{m['cfg']}", []).append(run)
    decomp = decomposition(group_runs, decomp_dir, battery_dir) if decomp_dir and battery_dir else pd.DataFrame()
    result, all_comps, all_sel = {"level": lev, "groups": {}}, [], []
    obs_cache = {}
    for name, g in G.items():
        if groups and name not in groups:
            continue
        noise = noise_of_group(name)
        obs_el = None
        if phase0 is not None:
            if noise not in obs_cache:
                ds = Path(phase0) / noise / "hist"
                obs_cache[noise] = observed_elasticities(ds, sorted(scores["basin"].unique()))
            obs_el = obs_cache[noise]
        ds_root = Path(phase0) / noise if phase0 else None
        res, comps, sel = analyse_config(name, g, base, obs_el, sims_dir if ds_root else None, ds_root, decomp,
                                         lev, n_boot, rng)
        result["groups"][name] = res
        all_comps += comps
        if not sel.empty:
            all_sel.append(sel)
    pd.DataFrame(all_comps).to_csv(out_dir / "comparisons.csv", index=False)
    if all_sel:
        pd.concat(all_sel).to_csv(out_dir / "selections.csv", index=False)
    if not decomp.empty:
        decomp.to_csv(out_dir / "decomposition.csv", index=False)
    (out_dir / "secondary.json").write_text(json.dumps(result, indent=2, default=float))
    return dict(result=result, comparisons=pd.DataFrame(all_comps))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--primary", required=True, type=Path, help="output folder of analyse_gate1.py")
    ap.add_argument("--outcomes", required=True, type=Path)
    ap.add_argument("--battery", type=Path)
    ap.add_argument("--baselines", type=Path)
    ap.add_argument("--sims", type=Path)
    ap.add_argument("--decomp", type=Path)
    ap.add_argument("--phase0", type=Path)
    ap.add_argument("--out", default=Path("gate1_secondary"), type=Path)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    r = main(a.primary, a.outcomes, a.out, a.battery, a.baselines, a.sims, a.decomp, a.phase0, a.boot)
    c = r["comparisons"]
    if not c.empty:
        print(c[["group", "comparison", "est", "p", "p_holm"]].to_string(index=False))
