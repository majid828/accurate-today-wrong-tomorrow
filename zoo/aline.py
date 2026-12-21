"""Agreement-on-the-line (Baek et al. 2022), regression form, as a label-free baseline (ALine-D).

For one catchment and a set of models with predictions on in-distribution (ID, validation) and
out-of-distribution (OOD, test) inputs, and ID observations only:

  accuracy  NNSE = 1 / (2 - NSE) in (0, 1], the bounded form of NSE (so a probit transform exists)
  agreement for two models, the NNSE of one model's prediction taken as the other's target, averaged over
            both directions
  line      OLS of probit(agreement OOD) on probit(agreement ID) over all pairs: slope a, bias b
  ALine-D   per pair: (x_i + x_j) / 2 = a (probit(acc_ID_i) + probit(acc_ID_j)) / 2 + b
                                        + [probit(agr_OOD_ij) - (a probit(agr_ID_ij) + b)],
            solved for x = probit(estimated OOD accuracy) by least squares over pairs
Returns the estimated OOD NSE of each model (larger = better). Uses unlabelled OOD inputs, which the stress
score does not.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _nse(sim, obs):
    ok = ~(np.isnan(sim) | np.isnan(obs))
    o, s = obs[ok], sim[ok]
    den = np.sum((o - o.mean()) ** 2)
    return 1 - np.sum((s - o) ** 2) / den if den > 0 and ok.sum() > 1 else np.nan


def nnse(sim, obs):
    v = _nse(sim, obs)
    return 1.0 / (2.0 - v) if np.isfinite(v) else np.nan


def _probit(p):
    return norm.ppf(np.clip(p, 1e-4, 1 - 1e-4))


def aline_d(pred_id: np.ndarray, pred_ood: np.ndarray, obs_id: np.ndarray) -> np.ndarray:
    """pred_id (N, T_id), pred_ood (N, T_ood), obs_id (T_id,) -> estimated OOD NSE per model (N,)."""
    N = len(pred_id)
    acc = np.array([nnse(p, obs_id) for p in pred_id])
    i, j = np.triu_indices(N, 1)
    agr = lambda P: np.array([(nnse(P[a], P[b]) + nnse(P[b], P[a])) / 2 for a, b in zip(i, j)])
    gi, go = _probit(agr(pred_id)), _probit(agr(pred_ood))
    ok = np.isfinite(gi) & np.isfinite(go)
    if ok.sum() < 2 or not np.isfinite(acc).all():
        return np.full(N, np.nan)
    a, b = np.polyfit(gi[ok], go[ok], 1)
    pa = _probit(acc)
    rhs = a * (pa[i] + pa[j]) / 2 + b + (go - (a * gi + b))
    M = np.zeros((len(i), N))
    M[np.arange(len(i)), i] = 0.5
    M[np.arange(len(i)), j] = 0.5
    x, *_ = np.linalg.lstsq(M[ok], rhs[ok], rcond=None)
    est_nnse = norm.cdf(x)
    return 2.0 - 1.0 / est_nnse                      # back to NSE
