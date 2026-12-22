"""Operating characteristics of the Gate 2 and Gate 3 rules with their real pair counts (plan A32, step 10).

Uses the data model, calibration and correlation code of oc_simulation.py (registered for Gate 1, not changed
here) with any number of shifts per site:

Gate 2 (CAMELS-US): 4 splits, each C = 531 basins x 1 shift and N = 40 seeds (independent draws, the same true
  delta rho in every split). Per split: point estimate, one-sided crossed-bootstrap p-value of delta rho <= 0;
  Holm over the 4 splits; H2 in a split if the estimate is >= 0.2 and the adjusted p is below (1 - level) / 2;
  the gate passes with H2 in at least 2 splits. (humid_arid scores at model level in reality; simulated
  like the others.)
Gate 3 (electricity): C authorities x 2 seasons (C from the data vetting: power_hourly.npz.json), levels zoo
  (N = 50), architecture (N = 10) and seed (N = 20), independent draws. H2 at a level if the estimate is >= 0.2
  and the two-sided interval at `level` is above 0; pass if H2 at zoo or architecture level and, when the seed
  spread is large, at seed level too (both reported).
Rates over `reps` replicates per setting: true delta rho in {0, 0.1, 0.2, 0.3}, rho(val) in {0, 0.3},
seed-shared variance share icc in {0.2, 0.5}, interval level in {0.95, 0.975, 0.99}.

    python oc_gates23.py gate2 --reps 200 --boot 1000 --workers 32 --out results/oc_gate2.csv
    python oc_gates23.py gate3 --authorities 52 --reps 200 --boot 1000 --workers 32 --out results/oc_gate3.csv
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd

import oc_simulation as OC

LEVELS = OC.LEVELS


def draw_k(rng, C, N, K, r_vg, r_sg, icc, w=OC.W_SHARED, val_sd=0.01):
    G = OC._shared(rng, C, N, icc)
    V = r_vg * G + np.sqrt(1 - r_vg ** 2) * OC._shared(rng, C, N, icc)
    Sp = r_sg * G + np.sqrt(1 - r_sg ** 2) * OC._shared(rng, C, N, icc)
    F = np.sqrt(w) * G[:, None, :] + np.sqrt(1 - w) * OC._shared(rng, C, N, icc, (K,))
    return dict(val=0.80 + val_sd * V, S=-Sp, F=F)


def delta_pairs(data, keep, W_seed):
    """(B, C, K) within-pair rho(S) - rho(val), oriented, with seed multiplicities W_seed (B, N)."""
    C, N = data["val"].shape
    K = data["F"].shape[1]
    Wc = (W_seed[:, None, :] * keep[None]).astype(np.float32)
    W = np.repeat(Wc, K, axis=1)
    rF = OC._midranks(data["F"].reshape(C * K, N), W)
    r = {}
    for name, sign in (("val", 1.0), ("S", -1.0)):
        X = np.repeat(data[name], K, axis=0)
        r[name] = (sign * OC._wcorr(OC._midranks(X, W), rF, W)).reshape(-1, C, K)
    return r["S"] - r["val"]


def analyse_k(data, n_boot, rng):
    C, N = data["val"].shape
    K = data["F"].shape[1]
    keep = OC.kept_mask(data["val"])
    sh = tuple(range(K))
    est = OC.summarise(delta_pairs(data, keep, np.ones((1, N))), np.ones((1, C)), sh)[0]
    vals = []
    for s in range(0, n_boot, 250):
        b = min(250, n_boot - s)
        Ws = rng.multinomial(N, np.full(N, 1.0 / N), size=b).astype(np.float32)
        Wc = rng.multinomial(C, np.full(C, 1.0 / C), size=b).astype(np.float32)
        vals.append(OC.summarise(delta_pairs(data, keep, Ws), Wc, sh))
    v = np.concatenate(vals)
    v1 = v[~np.isnan(v)]
    out = dict(est=float(est), p_one=float(max(np.mean(v1 <= 0), 1.0 / len(v1))))   # as boot_p in the real analyses
    for lev in LEVELS:
        a = (1 - lev) / 2
        out[f"lo_{lev}"], out[f"hi_{lev}"] = (float(x) for x in np.nanquantile(v, [a, 1 - a]))
    return out


def _holm(ps):
    order = np.argsort(ps)
    m, run, adj = len(ps), 0.0, np.empty(len(ps))
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        adj[j] = run
    return adj


def gate2_rep(rng, cal, icc, n_boot, C=531, N=40, splits=4):
    res = [analyse_k(draw_k(rng, C, N, 1, cal[0], cal[1], icc), n_boot, rng) for _ in range(splits)]
    adj = _holm(np.array([r["p_one"] for r in res]))
    row = {}
    for lev in LEVELS:
        h2 = [r["est"] >= 0.2 and a < (1 - lev) / 2 for r, a in zip(res, adj)]
        row[f"splits_{lev}"] = int(sum(h2))
        row[f"pass_{lev}"] = sum(h2) >= 2
    row["est_mean"] = float(np.mean([r["est"] for r in res]))
    return row


def gate3_rep(rng, cals, icc, n_boot, C):
    res = {lvl: analyse_k(draw_k(rng, C, n, 2, *cals[lvl], icc), n_boot, rng)
           for lvl, n in (("zoo", 50), ("architecture", 10), ("seed", 20))}
    row = {f"est_{k}": v["est"] for k, v in res.items()}
    for lev in LEVELS:
        h2 = {k: v["est"] >= 0.2 and v[f"lo_{lev}"] > 0 for k, v in res.items()}
        upper = h2["zoo"] or h2["architecture"]
        row[f"pass_{lev}"] = upper                                   # seed spread small
        row[f"pass_with_seed_{lev}"] = upper and h2["seed"]          # seed spread large
        for k in h2:
            row[f"H2_{k}_{lev}"] = h2[k]
    return row


def run(args):
    gate, delta, rv, icc, reps, n_boot, seed, cal, C, first = args
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(first, first + reps):
        r = gate2_rep(rng, cal, icc, n_boot) if gate == "gate2" else gate3_rep(rng, cal, icc, n_boot, C)
        rows.append(dict(gate=gate, delta=delta, rho_val=rv, icc=icc, rep=rep, **r))
    return rows


def main(gate, reps, n_boot, workers, out, C=52, seed=2034, deltas=(0.0, 0.1, 0.2, 0.3), rho_vals=(0.0, 0.3), iccs=(0.2, 0.5),
         chunk=10):
    t = time.time()
    grid = list(itertools.product(deltas, rho_vals, iccs))
    jobs = []
    for i, (d, rv, icc) in enumerate(grid):
        if gate == "gate2":
            cal = OC.calibrate(rv, d, 40)[:2]
        else:
            cal = {lvl: OC.calibrate(rv, d, n)[:2] for lvl, n in (("zoo", 50), ("architecture", 10), ("seed", 20))}
        for k, first in enumerate(range(0, reps, chunk)):          # chunks of replicates, so all workers help
            jobs.append((gate, d, rv, icc, min(chunk, reps - first), n_boot, seed + 1000 * i + k, cal, C, first))
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            res = p.map(run, jobs)
    else:
        res = [run(j) for j in jobs]
    df = pd.DataFrame([r for rows in res for r in rows])
    from pathlib import Path
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    cols = [c for c in df.columns if c.startswith("pass")]
    summ = df.groupby(["delta", "rho_val", "icc"])[cols].mean().reset_index()
    summ.to_csv(str(out).replace(".csv", "_summary.csv"), index=False)
    print(f"{gate}: {len(df)} replicates in {time.time() - t:.0f} s -> {out}")
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gate", choices=["gate2", "gate3"])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--authorities", type=int, default=52, help="gate3: authorities kept by the data vetting")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(main(a.gate, a.reps, a.boot, a.workers, a.out, C=a.authorities).to_string())
