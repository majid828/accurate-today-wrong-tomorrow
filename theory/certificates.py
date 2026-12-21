"""Experiment E3 (A33): local failure certificates of trained nonlinear models, checked against a searched
worst case.

    python -m theory.certificates --run <run folder> --kind nh|zoo --phase0 ~/phase0_data --out cert/<run>.csv \
        [--placements 200] [--evals 1000] [--device cuda:0]

For a placement (catchment c, day t*), perturbations delta >= 0 of the rain on the K = 30 days up to t*,
bounded by u_bar (the catchment's median wet-day amount), change the prediction for t*. The error of
that perturbation response is |model response - true response| at t*, the truth being the noise-free
generator restarted from its own state. Its maximum over admissible delta is the local worst case W.

1. Linearised kernels: the model's response at t* to a pulse alpha = u_bar on each of the K days,
   h_hat(tau) = r_alpha(tau) / alpha, and to 2 alpha (linearity check: the certificate is issued only if
   ||r_2alpha - 2 r_alpha||_1 <= 0.1 ||2 r_alpha||_1).
2. Certificate C = max(C_sign, C_cons), from the model alone (Lemma 1, restricted to the window):
   C_sign = u_bar * sum(max(-h_hat, 0))        valid because the true rain response is non-negative;
   C_cons = u_bar * max(0, sum(h_hat) - 1)     valid because a pulse returns at most its own water.
3. Searched worst case W_search: CMA-ES (pycma) over delta in [0, u_bar]^K, `evals` evaluations, started
   from the worst-case input of the linearised kernels (Proposition 1 with the truth's own linearised
   kernel) plus the corners 0 and u_bar. W_search <= W_true, so C <= W_search confirms the certificate;
   C > W_search is reported as inconclusive. C / W_search overstates the true tightness.
Writes one row per placement: qualifies, C_sign, C_cons, C, W_search, confirmed, tightness.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
sys.path.insert(0, str(ROOT / "synthetic" / "gate1_pipeline"))

K = 30
LIN_TOL = 0.1


class _Point:
    """Evaluate a model's prediction for day t* at catchment c under rain perturbations on the K days up
    to t*, many perturbations at once (one column each)."""

    def __init__(self, model, inputs: dict, rain: str, c: int, t_star: int, warmup: int):
        self.model, self.rain, self.c, self.t = model, rain, c, t_star
        self.w = warmup
        self.base = {k: v[t_star - warmup:t_star + 1, c].astype(float) for k, v in inputs.items()}

    def __call__(self, deltas: np.ndarray) -> np.ndarray:           # deltas (B, K) -> (B,)
        B = len(deltas)
        X = {k: np.repeat(v[:, None], B, 1) for k, v in self.base.items()}
        X[self.rain][-K:] += deltas.T
        out = self.model.simulate(np.full(B, self.c), np.full(B, self.t), X)
        return out[-1]


class _TruthPoint:
    """The noise-free generator from its stored state K days before t*, same perturbations."""

    def __init__(self, truth, forcing: dict, c: int, t_star: int):
        self.truth, self.c, self.t0 = truth, c, t_star - K + 1
        self.base = {k: forcing[k][self.t0:t_star + 1, c].astype(float) for k in ("P", "T", "Re")}

    def __call__(self, deltas: np.ndarray) -> np.ndarray:
        B = len(deltas)
        P = np.repeat(self.base["P"][:, None], B, 1) + deltas.T
        T = np.repeat(self.base["T"][:, None], B, 1)
        Re = np.repeat(self.base["Re"][:, None], B, 1)
        return self.truth.simulate(np.full(B, self.c), np.full(B, self.t0), P, T, Re)[-1]


def kernels(f, u_bar: float):
    """Responses at t* to single pulses of u_bar and 2 u_bar on each of the K days (tau = 0 is t*)."""
    E = np.eye(K)[::-1]                                  # row tau: pulse on day t* - tau
    y = f(np.vstack([np.zeros((1, K)), u_bar * E, 2 * u_bar * E]))
    base = y[0]
    return (y[1:K + 1] - base), (y[K + 1:] - base)       # r_alpha(tau), r_2alpha(tau)


def certificate(r1: np.ndarray, r2: np.ndarray, u_bar: float) -> dict:
    h_hat = r1 / u_bar
    lin = np.abs(r2 - 2 * r1).sum() <= LIN_TOL * np.abs(2 * r1).sum()
    c_sign = u_bar * np.maximum(-h_hat, 0).sum()
    c_cons = u_bar * max(0.0, h_hat.sum() - 1.0)
    return dict(qualifies=bool(lin), C_sign=float(c_sign), C_cons=float(c_cons), C=float(max(c_sign, c_cons)),
                gain_hat=float(h_hat.sum()))


def search(fm, ft, u_bar: float, h_model: np.ndarray, h_true: np.ndarray, evals: int, seed: int) -> float:
    import cma
    base_m, base_t = fm(np.zeros((1, K)))[0], ft(np.zeros((1, K)))[0]

    def err(D):
        D = np.clip(D, 0.0, u_bar)
        return np.abs((fm(D) - base_m) - (ft(D) - base_t))
    dh = h_true - h_model                                 # linearised difference, tau order
    starts = [np.where(dh[::-1] > 0, u_bar, 0.0), np.where(dh[::-1] < 0, u_bar, 0.0),
              np.full(K, u_bar), np.full(K, 0.5 * u_bar)]
    e0 = err(np.vstack(starts))
    best = float(e0.max())
    x0 = starts[int(e0.argmax())]
    es = cma.CMAEvolutionStrategy(np.clip(x0, 0.05 * u_bar, 0.95 * u_bar), u_bar / 3,
                                  {"bounds": [0.0, u_bar], "maxfevals": evals - len(starts), "seed": seed,
                                   "verbose": -9})
    while not es.stop():
        X = np.array(es.ask())
        e = err(X)
        best = max(best, float(e.max()))
        es.tell(list(X), list(-e))
    return best


def run(model, inputs: dict, rain: str, truth, forcing: dict, const: pd.DataFrame, places: list[tuple[int, int]],
        evals: int = 1000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for i, (c, t) in enumerate(places):
        u_bar = float(const.loc[c, "alpha_small"])
        fm = _Point(model, inputs, rain, c, t, model.warmup)
        ft = _TruthPoint(truth, forcing, c, t)
        r1, r2 = kernels(fm, u_bar)
        q1, _ = kernels(ft, u_bar)
        cert = certificate(r1, r2, u_bar)
        row = dict(catchment=c, t_star=t, u_bar=u_bar, **cert, gain_true=float(q1.sum() / u_bar))
        if cert["qualifies"]:
            W = search(fm, ft, u_bar, r1 / u_bar, q1 / u_bar, evals, seed + i)
            row.update(W_search=W, confirmed=bool(cert["C"] <= W + 1e-9),
                       tightness=float(cert["C"] / W) if W > 0 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def pick_places(pl_t1: list, n: int, seed: int = 2027, catchments=None) -> list[tuple[int, int]]:
    """n placements drawn at random (fixed seed) from the T1 (snow-free) placements of the catchments."""
    allp = [(c, int(t)) for c, p in enumerate(pl_t1) if (catchments is None or c in catchments) for t in p if t >= K]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(allp), min(n, len(allp)), replace=False)
    return [allp[i] for i in sorted(idx)]


def summary(df: pd.DataFrame) -> dict:
    q = df[df["qualifies"]]
    return dict(placements=len(df), qualifying_share=float(df["qualifies"].mean()),
                confirmed_share=float(q["confirmed"].mean()) if len(q) else np.nan,
                inconclusive_share=float((~q["confirmed"]).mean()) if len(q) else np.nan,
                nonzero_certificate_share=float((q["C"] > 0).mean()) if len(q) else np.nan,
                median_tightness_nonzero=float(q.loc[q["C"] > 0, "tightness"].median()) if (q["C"] > 0).any() else np.nan)


def main(run_dir: Path, kind: str, phase0: Path, out: Path, n: int = 200, evals: int = 1000, device: str = "cpu",
         noise: str = "primary"):
    import pickle
    import generator as G
    from stress_tests import HBVTruth
    res = G.build(None)
    truth = HBVTruth(res["cats"], res["truth"]["hist"]["states"])
    forcing = res["truth"]["hist"]
    basins = (phase0 / "basins_all.txt").read_text().split()
    const = pd.read_csv(phase0 / f"const_{noise}.csv", index_col=0)
    with open(phase0 / f"placements_{noise}.pkl", "rb") as f:
        pl = pickle.load(f)
    if kind == "nh":
        import ist
        from nh_wrapper import NHModel, inputs_from_dataset
        raw = inputs_from_dataset(phase0 / noise / "hist", basins=basins)
        inputs = {"P": raw["P"], "T": raw["T"], "Re": raw["Re"]}
        m = NHModel(run_dir, basins=basins, device=device, cache_size=0)
        model, rain = ist.LegacyModel(m), "P"
        trained = m.trained
    else:
        from zoo.adapters import Synthetic
        from zoo.wrapper import ZooModel
        inputs, _, _, ch, _ = Synthetic(str(phase0), noise).battery_setup()
        model, rain = ZooModel(run_dir, sites=basins, device=device, cache_size=0), ch.rain
        trained = model.trained
    cats = {i for i, b in enumerate(basins) if b in trained}
    places = pick_places(pl["T1"], n, catchments=cats)
    df = run(model, inputs, rain, truth, forcing, const, places, evals)
    df.insert(0, "run", Path(run_dir).name)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(summary(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--kind", choices=["nh", "zoo"], required=True)
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--placements", type=int, default=200)
    ap.add_argument("--evals", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    main(a.run, a.kind, a.phase0, a.out, a.placements, a.evals, a.device)
