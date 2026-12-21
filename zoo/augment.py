"""Phase 4 comparator: training on extra, process-model-made extreme storms.

    python -m zoo.augment --exp exp.json [--device cuda:0]    # calibrate SHM per site, once per experiment

For every site, SHM (zoo/conceptual.py) is calibrated on the training days (random search, 4,000 draws,
KGE). The augmented copy of the site has the same inputs, except that rain on every training day above
the site's 95th percentile of wet training days is multiplied by a factor drawn uniformly from [1.5, 3]
(fixed seed), so that it holds storms beyond the observed range. Its target on training days is the
observed flow plus SHM's response to the added rain (SHM flow with the amplified rain minus SHM flow
with the observed rain), never below zero; elsewhere it is missing, so the copy adds training windows
only. Copies keep their site's attributes; the normalisation is that of the original data, so the
augmented arm sees inputs on the same scale as every other arm.

This is our construction (a process-model delta augmentation in the spirit of pre-training on process-
model output, Read et al. 2019); Baste et al. (2025) show the LSTM's extrapolation limit, which motivates
it, but did not train on synthetic extremes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from zoo import conceptual as C
from zoo.data import Record, Scaler

Q_STORM, F_LO, F_HI = 0.95, 1.5, 3.0


def params_path(exp: dict) -> Path:
    return Path(exp["out"]) / "augment_shm.json"


def _series(rec: Record, roles: dict):
    P = rec.X[..., rec.channels.index(roles["rain"])].astype(float)
    T = rec.X[..., [rec.channels.index(k) for k in roles["temps"]]].mean(-1).astype(float)
    R = rec.X[..., rec.channels.index(roles["radiation"])].astype(float) * float(roles.get("radiation_to_mj", 1.0))
    return P, T, R


def calibrate(exp: dict, roles: dict, device: str = "cpu", n: int = 4000) -> dict:
    from zoo import adapters
    from zoo.train import load_record
    ad = adapters.load(exp)
    rec = load_record(ad.loader_spec())
    P, T, R = _series(rec, roles)
    tr = rec.mask("train")
    out = {}
    for i, site in enumerate(rec.sites):
        if not tr[:, i].any():
            continue
        par, k = C.calibrate(P[:, i], T[:, i], R[:, i], rec.y[:, i].astype(float), tr[:, i], n=n, seed=i, device=device)
        out[site] = dict(params=par, kge=k)
    params_path(exp).parent.mkdir(parents=True, exist_ok=True)
    params_path(exp).write_text(json.dumps(out, indent=1))
    return dict(sites=len(out), median_kge=float(np.median([v["kge"] for v in out.values()])))


def record(cfg: dict, rec: Record | None = None) -> tuple[Record, Scaler]:
    """The training record with one augmented copy per calibrated site, and the original data's scaler."""
    from zoo.train import load_record
    exp = json.loads(Path(cfg["exp"]).read_text())
    rec = rec if rec is not None else load_record(cfg["data"])
    roles = cfg["roles"]
    shm = json.loads(params_path(exp).read_text())
    P, T, R = _series(rec, roles)
    tr = rec.mask("train")
    rng = np.random.default_rng(12345)
    ri = rec.channels.index(roles["rain"])
    names, Xs, ys, As = [], [], [], []
    for i, site in enumerate(rec.sites):
        if site not in shm:
            continue
        p = P[:, i]
        wet = p[tr[:, i] & (p > 1.0)]
        storm = tr[:, i] & (p > np.quantile(wet, Q_STORM))
        p2 = p.copy()
        p2[storm] = p[storm] * rng.uniform(F_LO, F_HI, storm.sum())
        par = shm[site]["params"]
        dq = C.simulate(p2, T[:, i], R[:, i], par) - C.simulate(p, T[:, i], R[:, i], par)
        y2 = np.where(tr[:, i], np.maximum(rec.y[:, i] + dq, 0.0), np.nan).astype(np.float32)
        X2 = rec.X[:, i].copy()
        X2[:, ri] = p2
        names.append(f"{site}__aug"); Xs.append(X2); ys.append(y2)
        As.append(None if rec.A is None else rec.A[i])
    scaler = Scaler.fit(rec)
    X = np.concatenate([rec.X, np.stack(Xs, 1)], 1)
    y = np.concatenate([rec.y, np.stack(ys, 1)], 1)
    A = None if rec.A is None else np.concatenate([rec.A, np.stack(As, 0)], 0)
    masks = {}
    for k, m in rec.masks.items():
        extra = np.zeros((m.shape[0], len(names)), bool)
        if k == "train":
            extra = np.stack([tr[:, rec.sites.index(n[:-5])] for n in names], 1)
        masks[k] = np.concatenate([m, extra], 1)
    out = Record(list(rec.sites) + names, rec.dates, rec.channels, X, y, A, rec.attr_names, dict(rec.periods),
                 {}, masks)
    if "valid" not in rec.masks:                     # period-wide masks: keep the copies out of validation
        v = out.mask("valid").copy(); v[:, len(rec.sites):] = False
        out.set_mask("valid", v)
        if "test" in rec.periods and "test" not in rec.masks:
            te = out.mask("test").copy(); te[:, len(rec.sites):] = False
            out.set_mask("test", te)
    sd = np.concatenate([scaler.site_std, np.nanstd(np.where(masks.get("train", out.mask("train"))[:, len(rec.sites):],
                                                             y[:, len(rec.sites):], np.nan), axis=0).astype(np.float32)])
    scaler.site_std = sd
    return out, scaler


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, type=Path)
    ap.add_argument("--roles", required=True, help='JSON, e.g. {"rain": "prcp", "temps": ["tmean"], "radiation": "srad"}')
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    print(json.dumps(calibrate(json.loads(a.exp.read_text()), json.loads(a.roles), a.device, a.n), indent=2))
