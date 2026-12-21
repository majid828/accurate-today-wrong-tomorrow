"""Operating characteristics of the Gate 1 decision rule (Phase 0, Appendix A of the plan).

The simulation draws seed-level validation NSE, stress score and future NSE for about 100 catchments x
3 shifts, with seed effects shared across catchments (regional models), applies the equally-accurate
filter and the full Gate 1 rule (point estimate, crossed-bootstrap interval, 60% rule, confirmation by
configuration B, one second stage with twice the seeds), and records how often the rule passes,
fails or is inconclusive at a known true effect.

Data model, per catchment c and seed i: a one-factor model around each seed's robustness G.
    every standard normal below = sqrt(icc) * seed-shared part + sqrt(1 - icc) * catchment-specific part
    V  = r_vg G + sqrt(1 - r_vg^2) E_V     validation NSE = 0.80 + val_sd * V
    S' = r_sg G + sqrt(1 - r_sg^2) E_S     stress score S = -S' (lower is better)
    S_nm' = r_ng G + sqrt(1 - r_ng^2) E_N  non-mimicking score; r_ng gives it the same correlation with
                                           future NSE as validation NSE (the null for claim A)
    future NSE score F[c, k, i] = sqrt(w) G[c, i] + sqrt(1 - w) H[c, k, i], w = 0.7, for shifts k = 1..3
    V, S' and S_nm' are correlated only through G.
r_vg and r_sg are calibrated so that the expected within-pair Spearman correlations, computed on the
equally accurate seeds as the rule does, equal the targets rho(val) and rho(val) + delta.

Run here at reduced size; on the HPC:
    python oc_simulation.py --reps 500 --boot 1000 --workers 32 --seeds 20 40 --out results/oc_full.csv
(writes results/oc_full.csv, results/oc_full_summary.csv and results/oc_full_calibration.csv)
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

LEVELS = (0.95, 0.975, 0.99)
C_DEFAULT, K = 100, 3


# --------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------
W_SHARED = 0.7      # share of future-NSE variance common to the three shifts of a catchment


def _shared(rng, C, N, icc, extra=()):
    """Standard normals with a seed-shared part (same for every catchment) of variance icc."""
    return (np.sqrt(icc) * rng.standard_normal((1, *extra, N))
            + np.sqrt(1 - icc) * rng.standard_normal((C, *extra, N)))


def draw(rng, C, N, r_vg, r_sg, r_ng, icc, w=W_SHARED, val_sd=0.01):
    """One factor model: each seed's robustness G drives validation NSE (V), the stress score (S'),
    the non-mimicking score (S_nm) and future NSE (F); every term has a seed-shared part."""
    G = _shared(rng, C, N, icc)
    V = r_vg * G + np.sqrt(1 - r_vg ** 2) * _shared(rng, C, N, icc)
    Sp = r_sg * G + np.sqrt(1 - r_sg ** 2) * _shared(rng, C, N, icc)
    Sn = r_ng * G + np.sqrt(1 - r_ng ** 2) * _shared(rng, C, N, icc)
    F = np.sqrt(w) * G[:, None, :] + np.sqrt(1 - w) * _shared(rng, C, N, icc, (K,))
    return dict(val=0.80 + val_sd * V, S=-Sp, Snm=-Sn, F=F)


def kept_mask(val, thr=0.02, min_keep=10):
    keep = val >= val.max(1, keepdims=True) - thr
    few = keep.sum(1) < min_keep
    keep[few] = True
    return keep


def concat(a, b):
    return {k: np.concatenate([a[k], b[k]], axis=-1) for k in a}


# --------------------------------------------------------------------------------------------------
# Weighted Spearman with mid-ranks (bootstrap multiplicities as weights)
# --------------------------------------------------------------------------------------------------
def _midranks(X, W):
    """X (P, N) values; W (B, P, N) integer weights. Mid-ranks of the expanded sample, (B, P, N)."""
    order = np.argsort(X, axis=1)
    o = np.broadcast_to(order[None], W.shape)
    Ws = np.take_along_axis(W, o, axis=2)
    cum = np.cumsum(Ws, axis=2)
    rs = cum - (Ws - 1) / 2.0
    r = np.empty_like(rs)
    np.put_along_axis(r, o, rs, axis=2)
    return r


def _wcorr(rx, ry, W):
    sw = W.sum(2)
    mx = (W * rx).sum(2) / sw
    my = (W * ry).sum(2) / sw
    dx, dy = rx - mx[..., None], ry - my[..., None]
    cov = (W * dx * dy).sum(2)
    vx, vy = (W * dx * dx).sum(2), (W * dy * dy).sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = cov / np.sqrt(vx * vy)
    rho[(W > 0).sum(2) < 3] = np.nan
    return rho


def pair_rhos(data, keep, W_seed):
    """Oriented within-pair Spearman correlations for val, S and S_nm against future NSE.
    W_seed (B, N) seed multiplicities; returns dict of (B, C, K) arrays."""
    C, N = data["val"].shape
    B = W_seed.shape[0]
    Wc = (W_seed[:, None, :] * keep[None]).astype(np.float32)          # (B, C, N)
    W = np.repeat(Wc, K, axis=1)                                         # (B, C*K, N), pair = c*K + k
    F = data["F"].reshape(C * K, N)
    rF = _midranks(F, W)
    out = {}
    for name, sign in (("val", 1.0), ("S", -1.0), ("Snm", -1.0)):
        X = data[name]
        # a score may differ by shift (C, K, N), as S_nm does on real data, or not (C, N)
        X = X.reshape(C * K, N) if X.ndim == 3 else np.repeat(X, K, axis=0)
        out[name] = (sign * _wcorr(_midranks(X, W), rF, W)).reshape(B, C, K)
    return out


def summarise(d, Wcat, shifts=(0, 1, 2)):
    """d (B, C, K) pair differences; Wcat (B, C) catchment multiplicities -> (B,) means."""
    m = np.nanmean(d[:, :, list(shifts)], axis=2)
    ok = ~np.isnan(m)
    w = Wcat * ok
    return np.nansum(np.where(ok, m, 0.0) * w, 1) / w.sum(1)


def analyse(data, n_boot, rng):
    """Point estimates, 60% rule and percentile intervals for one configuration."""
    C, N = data["val"].shape
    keep = kept_mask(data["val"])
    one = np.ones((1, N))
    r0 = pair_rhos(data, keep, one)
    ones_c = np.ones((1, C))
    est = summarise(r0["S"] - r0["val"], ones_c)[0]
    est_nm12 = summarise(r0["Snm"] - r0["val"], ones_c, (0, 1))[0]
    est_s12 = summarise(r0["S"] - r0["val"], ones_c, (0, 1))[0]
    dd = (r0["S"] - r0["val"])[0]
    frac = np.nanmean(np.where(np.isnan(dd), np.nan, dd > 0))     # pairs without a correlation don't count
    boots = {"all": [], "nm12": [], "s12": []}
    for s in range(0, n_boot, 250):
        b = min(250, n_boot - s)
        Ws = rng.multinomial(N, np.full(N, 1.0 / N), size=b).astype(np.float32)
        Wcat = rng.multinomial(C, np.full(C, 1.0 / C), size=b).astype(np.float32)
        r = pair_rhos(data, keep, Ws)
        boots["all"].append(summarise(r["S"] - r["val"], Wcat))
        boots["nm12"].append(summarise(r["Snm"] - r["val"], Wcat, (0, 1)))
        boots["s12"].append(summarise(r["S"] - r["val"], Wcat, (0, 1)))
    out = dict(est=est, est_nm12=est_nm12, est_s12=est_s12, frac=frac, n_kept=keep.sum(1).mean())
    if n_boot == 0:
        return out
    for key, vals in boots.items():
        v = np.concatenate(vals)
        for lev in LEVELS:
            a = (1 - lev) / 2
            out[f"lo_{key}_{lev}"], out[f"hi_{key}_{lev}"] = np.nanquantile(v, [a, 1 - a])
    return out


def decide(A, B, lev):
    lo = A[f"lo_all_{lev}"]
    if lo <= 0 or A["est"] < 0.1:
        return "fail"
    if A["est"] >= 0.2 and A["frac"] >= 0.6 and B["est"] > 0 and B[f"lo_all_{lev}"] > 0:
        return "pass"
    return "inconclusive"


# --------------------------------------------------------------------------------------------------
# Calibration of the latent correlations to the target Spearman correlations
# --------------------------------------------------------------------------------------------------
def expected_rhos(r_vg, r_sg, N, C=4000, seed=0, w=W_SHARED):
    """Expected oriented Spearman correlations of val and S with future NSE on the kept seeds."""
    rng = np.random.default_rng(seed)
    dat = draw(rng, C, N, r_vg, r_sg, 0.0, icc=0.0, w=w)
    keep = kept_mask(dat["val"])
    W = keep[None].astype(float)
    rF = _midranks(dat["F"][:, 0, :], W)
    return [float(np.nanmean(_wcorr(_midranks(dat["val"], W), rF, W))),
            float(np.nanmean(-_wcorr(_midranks(dat["S"], W), rF, W)))]


def calibrate(target_val, delta, N, w=W_SHARED):
    """Find r_vg, r_sg (and r_ng = value giving the val target without selection) by bisection."""
    rmax = 0.999

    def solve(f, target, lo=-rmax, hi=rmax):
        for _ in range(30):
            mid = (lo + hi) / 2
            if f(mid) < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    r_vg = solve(lambda r: expected_rhos(r, 0.0, N, w=w)[0], target_val, 0.0 if target_val >= 0 else -rmax, rmax)
    r_sg = solve(lambda r: expected_rhos(r_vg, r, N, w=w)[1], target_val + delta, -rmax, rmax)
    r_ng = solve(lambda r: expected_rhos(r_vg, r, N, w=w)[1], target_val, -rmax, rmax)
    return r_vg, r_sg, r_ng


# --------------------------------------------------------------------------------------------------
# One setting
# --------------------------------------------------------------------------------------------------
def run_setting(args):
    delta, rho_val, icc, N, reps, n_boot, seed, cal = args
    r_vg, r_sg, r_ng = cal
    rng = np.random.default_rng(seed)
    # the estimand at this N: mean pair difference without bootstrap, over many datasets (icc = 0)
    truth = np.mean([analyse(draw(rng, C_DEFAULT, N, r_vg, r_sg, r_ng, 0.0), 0, rng)["est"] for _ in range(20)])
    rows = []
    for rep in range(reps):
        datA = draw(rng, C_DEFAULT, N, r_vg, r_sg, r_ng, icc)
        datB = draw(rng, C_DEFAULT, N, r_vg, r_sg, r_ng, icc)
        A = analyse(datA, n_boot, rng)
        Bc = analyse(datB, n_boot, rng)
        row = dict(delta=delta, rho_val=rho_val, icc=icc, N=N, rep=rep, truth=truth, est=A["est"],
                   frac=A["frac"], n_kept=A["n_kept"])
        stage2 = None
        for lev in LEVELS:
            dA = decide(A, Bc, lev)
            row[f"A_{lev}"] = dA
            row[f"cover_{lev}"] = A[f"lo_all_{lev}"] <= truth <= A[f"hi_all_{lev}"]
            row[f"claimA_null_{lev}"] = A[f"lo_nm12_{lev}"] > 0          # S_nm no better than val
            row[f"claimA_power_{lev}"] = A[f"lo_s12_{lev}"] > 0          # S_nm as good as S
            if dA == "inconclusive":
                if stage2 is None:
                    # second stage: N new seeds for each configuration, pooled with the stage-A seeds
                    A2 = analyse(concat(datA, draw(rng, C_DEFAULT, N, r_vg, r_sg, r_ng, icc)), n_boot, rng)
                    B2 = analyse(concat(datB, draw(rng, C_DEFAULT, N, r_vg, r_sg, r_ng, icc)), n_boot, rng)
                    stage2 = (A2, B2)
                d2 = decide(stage2[0], stage2[1], lev)
                row[f"final_{lev}"] = "pass" if d2 == "pass" else ("fail" if d2 == "fail" else "inconclusive")
            else:
                row[f"final_{lev}"] = dA
        rows.append(row)
    return rows


def settings(deltas=(0.0, 0.1, 0.2, 0.3), rho_vals=(0.0, 0.3), iccs=(0.2, 0.5), Ns=(20, 40)):
    return list(itertools.product(deltas, rho_vals, iccs, Ns))


def summary_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Operating characteristics per setting and interval level from the replicate table: pass,
    inconclusive and fail rates at stage A and after both stages, coverage and the claim-A rates."""
    keys = ["delta", "rho_val", "icc", "N"]
    rows = []
    for k, g in raw.groupby(keys):
        for lev in LEVELS:
            r = dict(zip(keys, k), level=lev, reps=len(g), truth=g["truth"].iloc[0], est_mean=g["est"].mean(),
                     n_kept=g["n_kept"].mean())
            for s in ("pass", "inconclusive", "fail"):
                r[f"A_{s}"] = (g[f"A_{lev}"] == s).mean()
                r[f"final_{s}"] = (g[f"final_{lev}"] == s).mean()
            r["coverage"] = g[f"cover_{lev}"].mean()
            r["claimA_null_reject"] = g[f"claimA_null_{lev}"].mean()
            r["claimA_power"] = g[f"claimA_power_{lev}"].mean()
            rows.append(r)
    return pd.DataFrame(rows)


def main(reps, n_boot, workers, out, seed=2027, Ns=(20, 40), deltas=(0.0, 0.1, 0.2, 0.3)):
    t = time.time()
    grid = settings(deltas=deltas, Ns=Ns)
    cal = {}
    for delta, rv, icc, N in grid:
        if (delta, rv, N) not in cal:
            cal[(delta, rv, N)] = calibrate(rv, delta, N)
    print(f"calibrated {len(cal)} targets in {time.time() - t:.0f} s")
    jobs = [(d, rv, icc, N, reps, n_boot, seed + 1000 * N + i, cal[(d, rv, N)])
            for i, (d, rv, icc, N) in enumerate(grid)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            res = p.map(run_setting, jobs)
    else:
        res = [run_setting(j) for j in jobs]
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(out, index=False)
    summary_table(df).to_csv(str(out).replace(".csv", "_summary.csv"), index=False)   # read by analyse_gate1.py
    pd.DataFrame([dict(delta=k[0], rho_val=k[1], N=k[2], r_vg=v[0], r_sg=v[1], r_ng=v[2])
                  for k, v in cal.items()]).to_csv(str(out).replace(".csv", "_calibration.csv"), index=False)
    print(f"done in {time.time() - t:.0f} s -> {out}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/oc_full.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[20, 40])
    a = ap.parse_args()
    main(a.reps, a.boot, a.workers, a.out, Ns=tuple(a.seeds))
