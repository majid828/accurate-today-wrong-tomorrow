"""The conceptual model behind two Phase 4 comparators: the hybrid model and the extreme augmentation.

SHM is NeuralHydrology's version of the SHM bucket model (Ehret et al. 2020), the conceptual part of its
HybridModel: snow (degree day), a fast-flow threshold, an unsaturated zone with a beta function, and
interflow and baseflow reservoirs, with NeuralHydrology's parameter ranges and initial states. Two changes:
potential evaporation is computed inside from temperature and radiation (Oudin et al. 2005), and a ninth
parameter scales it (pet_scale, 0.5-3), because neither data set has a PET channel and the radiation
channels differ (extraterrestrial radiation in MJ m-2 d-1 for the synthetic worlds, Daymet daylight
shortwave in W m-2 for CAMELS-US). The same equations run with parameters that change every step (the
hybrid model, where an LSTM sets them) or are fixed per site (calibrated, for the augmentation).

    q = shm_run(P, T, R, params)              # torch, (B, L) inputs, params {name: (B, L) or (B, 1)}
    best = calibrate(P, T, R, Q, mask, n=4000) # random search per site on training days (KGE)
"""
from __future__ import annotations

import numpy as np
import torch

RANGES = {"dd": (0.0, 10.0), "f_thr": (10.0, 60.0), "sumax": (20.0, 700.0), "beta": (1.0, 6.0),
          "perc": (0.0, 1.0), "kf": (1.0, 20.0), "ki": (1.0, 100.0), "kb": (10.0, 1000.0),
          "pet_scale": (0.5, 3.0)}
NAMES = tuple(RANGES)
INITIAL = {"ss": 0.0, "sf": 1.0, "su": 5.0, "si": 10.0, "sb": 15.0}
KLU = 0.90                                   # land-use correction of ET, as NeuralHydrology


def pet_oudin(T: torch.Tensor, R_mj: torch.Tensor) -> torch.Tensor:
    """Oudin et al. (2005) potential evaporation (mm/d) from air temperature (C) and radiation (MJ m-2 d-1)."""
    return torch.where(T + 5.0 > 0.0, R_mj / 2.45 * (T + 5.0) / 100.0, torch.zeros_like(T))


def from_unit(u: torch.Tensor, name: str) -> torch.Tensor:
    lo, hi = RANGES[name]
    return lo + (hi - lo) * u


def shm_run(P: torch.Tensor, T: torch.Tensor, R_mj: torch.Tensor, par: dict, states: dict | None = None,
            return_states: bool = False):
    """Run SHM over L steps for B sequences. P, T, R_mj (B, L); par[name] (B, L) or (B, 1) in physical units.
    Returns the outflow (B, L) in mm/d (and the final states)."""
    B, L = P.shape
    g = lambda k, j: par[k][:, j] if par[k].shape[1] > 1 else par[k][:, 0]
    zero = torch.zeros(B, device=P.device, dtype=P.dtype)
    st = {k: (states[k] if states is not None else torch.full((B,), v, device=P.device, dtype=P.dtype))
          for k, v in INITIAL.items()}
    ss, sf, su, si, sb = st["ss"], st["sf"], st["su"], st["si"], st["sb"]
    frozen = T < 0.0
    liquid = torch.where(frozen, torch.zeros_like(P), P)
    snow = torch.where(frozen, P, torch.zeros_like(P))
    pet0 = pet_oudin(T, R_mj)
    out = []
    for j in range(L):
        dd, f_thr, sumax, beta = g("dd", j), g("f_thr", j), g("sumax", j), g("beta", j)
        perc, kf, ki, kb, ps = g("perc", j), g("kf", j), g("ki", j), g("kb", j), g("pet_scale", j)
        melt = torch.where(frozen[:, j], zero, T[:, j] * dd)
        qs = torch.minimum(ss, melt)
        ss = ss - qs + snow[:, j]
        qsp = qs + liquid[:, j]
        qf_in = torch.clamp(qsp - f_thr, min=0.0)
        qu_in = torch.minimum(qsp, f_thr)
        sf = sf + qf_in
        qf = sf / kf
        sf = sf - qf
        psi = (su / sumax).clamp(min=0.0) ** beta
        su_t = su + qu_in * (1 - psi)
        su = torch.minimum(su_t, sumax)
        qu = qu_in * psi + torch.clamp(su_t - sumax, min=0.0)
        kth = torch.where(su <= 0.8 * sumax, su / sumax, torch.ones_like(su))
        su = torch.clamp(su - pet0[:, j] * ps * KLU * kth, min=0.0)
        si = si + qu * perc
        qi = si / ki
        si = si - qi
        sb = sb + qu * (1.0 - perc)
        qb = sb / kb
        sb = sb - qb
        out.append(qf + qi + qb)
    q = torch.stack(out, 1)
    if return_states:
        return q, dict(ss=ss, sf=sf, su=su, si=si, sb=sb)
    return q


def _kge(sim: torch.Tensor, obs: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """KGE of each row of sim (n, L) against obs (L,) over the steps in ok."""
    s, o = sim[:, ok], obs[ok]
    ms, mo = s.mean(1), o.mean()
    ss, so = s.std(1), o.std()
    r = ((s - ms[:, None]) * (o - mo)).mean(1) / (ss * so + 1e-9)
    return 1 - torch.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (ms / mo - 1) ** 2)


@torch.no_grad()
def calibrate(P: np.ndarray, T: np.ndarray, R_mj: np.ndarray, Q: np.ndarray, mask: np.ndarray, n: int = 4000,
              seed: int = 0, device: str = "cpu", spinup: int = 365, chunk: int = 2000) -> tuple[dict, float]:
    """Fixed SHM parameters for one site by random search (n uniform draws in the ranges) on KGE over the
    training steps (mask), after a spin-up year. P, T, R_mj, Q: (L,) raw daily series of the whole record."""
    rng = np.random.default_rng(seed)
    U = rng.random((n, len(NAMES))).astype(np.float32)
    dev = torch.device(device)
    Pt, Tt, Rt = (torch.from_numpy(np.nan_to_num(a).astype(np.float32)).to(dev) for a in (P, T, R_mj))
    Qt = torch.from_numpy(np.nan_to_num(Q, nan=0.0).astype(np.float32)).to(dev)
    ok = torch.from_numpy(mask & ~np.isnan(Q)).to(dev)
    ok[:spinup] = False
    best, best_k = None, -np.inf
    for s in range(0, n, chunk):
        u = torch.from_numpy(U[s:s + chunk]).to(dev)
        m = len(u)
        par = {k: from_unit(u[:, i:i + 1], k) for i, k in enumerate(NAMES)}
        q = shm_run(Pt.expand(m, -1), Tt.expand(m, -1), Rt.expand(m, -1), par)
        k = _kge(q, Qt, ok)
        k = torch.nan_to_num(k, nan=-np.inf)
        i = int(torch.argmax(k))
        if float(k[i]) > best_k:
            best_k, best = float(k[i]), {name: float(par[name][i, 0]) for name in NAMES}
    return best, best_k


def simulate(P: np.ndarray, T: np.ndarray, R_mj: np.ndarray, par: dict, device: str = "cpu") -> np.ndarray:
    """Fixed-parameter SHM flow (L,) for one site, from the standard initial states."""
    dev = torch.device(device)
    f = lambda a: torch.from_numpy(np.nan_to_num(a).astype(np.float32)).to(dev)[None]
    p = {k: torch.tensor([[v]], dtype=torch.float32, device=dev) for k, v in par.items()}
    with torch.no_grad():
        return shm_run(f(P), f(T), f(R_mj), p)[0].cpu().numpy()
