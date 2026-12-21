"""Experiment E2, the linear suite (H3): why accuracy is blind, in the exact linear setting of Proposition 2.

    python -m theory.linear_suite --out theory_results/ [--models 200] [--seed 2027]

Truth: a causal FIR system h (gamma-shaped, 365 lags, gain 0.6). Training input: mean mu plus fluctuations
whose spectrum is cut off above a frequency f_c (band-limited, as rainfall seen through a finite record is
poor in some bands). Models: FIR filters of the same length fitted by gradient descent on the training
data from random initial weights (one model per seed) with observation noise, so they agree where the
training input has energy and differ where it has none: equally accurate models.

Shifted input: mean mu' and a spectrum with energy at every frequency. For each model, Proposition 2 gives
its out-of-distribution mean squared error exactly as

    gain term       mu'^2 * DeltaH(0)^2
    in-support      (1 / 2 pi) * integral of |DeltaH|^2 S'_u over frequencies where the training spectral
                    density is at least 1% of its maximum
    off-support     the same integral over the other frequencies

and a long simulation checks the sum. Among the equally accurate models (validation NSE within 0.02 of
the best), each term's share of the variance of the OOD error is Cov(term, error) / Var(error) (the
shares add to 1). H3 holds if the off-support share is at least 0.5. Also reported: the gain term's
share and its Spearman correlation with the T1 violation max(0, sum(h_hat) - sum(h)).
Writes linear_suite.csv (one row per model) and linear_suite.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.stats import spearmanr

LAGS = 365
N_FFT = 8192


def truth_kernel(lags: int = LAGS, gain: float = 0.6, shape: float = 2.0, scale: float = 10.0) -> np.ndarray:
    k = np.arange(lags, dtype=float)
    h = k ** (shape - 1) * np.exp(-k / scale)
    return gain * h / h.sum()


def band_limited(n: int, rng, f_c: float, mu: float, sd: float) -> np.ndarray:
    """mean mu plus Gaussian noise with a flat spectrum below f_c cycles per step and none above."""
    z = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    z[f > f_c] = 0.0
    x = np.fft.irfft(z, n)
    return mu + sd * x / x.std()


def shifted_input(n: int, rng, mu: float, sd: float, ar: float = 0.6) -> np.ndarray:
    """mean mu plus AR(1) noise (energy at every frequency)."""
    e = rng.standard_normal(n)
    x = lfilter([1.0], [1.0, -ar], e)
    return mu + sd * x / x.std()


def ar1_spectrum(omega: np.ndarray, ar: float, var: float) -> np.ndarray:
    """Spectral density (two-sided, per radian, integrating to the variance over [-pi, pi]/(2pi)) of an
    AR(1) process with the given marginal variance."""
    s2 = var * (1 - ar ** 2)
    return s2 / np.abs(1 - ar * np.exp(-1j * omega)) ** 2


def conv(h: np.ndarray, u: np.ndarray) -> np.ndarray:
    return lfilter(h, [1.0], u)


def design(u: np.ndarray, lags: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(u, lags)[:, ::-1]           # row t: u[t], u[t-1], ..., u[t-lags+1]


def fit_models(u, y, n_models, rng, lags=LAGS, iters=400, init_sd=0.02):
    """FIR models by gradient descent on the mean squared error from random initial weights."""
    X = design(u, lags)
    yy = y[lags - 1:]
    R = X.T @ X / len(X)
    r = X.T @ yy / len(X)
    eta = 1.0 / np.linalg.eigvalsh(R).max()
    H = rng.normal(0, init_sd, (n_models, lags))
    for _ in range(iters):
        H -= eta * (H @ R - r)
    return H


def spectral_terms(dh: np.ndarray, mu_s: float, S_shift: np.ndarray, S_train: np.ndarray, omega: np.ndarray) -> dict:
    """Proposition 2 for each row of dh (models x lags) on the grid omega in [0, pi] (one-sided, doubled)."""
    DH = np.fft.rfft(dh, n=N_FFT, axis=1)                    # DeltaH(omega_k)
    w = np.full(len(omega), 2.0); w[0] = w[-1] = 1.0          # one-sided grid of a two-sided integral
    dw = np.pi / (len(omega) - 1)
    integrand = np.abs(DH) ** 2 * S_shift[None] * w[None] * dw / (2 * np.pi)
    supp = S_train >= 0.01 * S_train.max()
    return dict(gain=mu_s ** 2 * dh.sum(1) ** 2, in_support=integrand[:, supp].sum(1),
                off_support=integrand[:, ~supp].sum(1), support_share=float(supp.mean()))


def nse(sim, obs):
    return 1 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)


def main(out: Path, n_models: int = 200, seed: int = 2027, n_train: int = 8000, f_c: float = 0.05,
         mu: float = 3.0, sd: float = 2.0, mu_shift: float = 2.55, sd_shift: float = 2.0, ar: float = 0.6,
         noise: float = 0.05) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    h = truth_kernel()
    u = band_limited(n_train + 2000, rng, f_c, mu, sd)
    y = conv(h, u)
    y_obs = y + noise * y.std() * rng.standard_normal(len(y))
    H = fit_models(u[:n_train], y_obs[:n_train], n_models, rng)
    # validation on held-out in-distribution data
    uv, yv = u[n_train:], y[n_train:]
    Xv = design(uv, LAGS)
    val = np.array([nse(Xv @ hh, yv[LAGS - 1:]) for hh in H])
    keep = val >= val.max() - 0.02
    if keep.sum() < 10:
        keep[:] = True
    # spectra: training spectrum estimated from the training input (periodogram, smoothed); shifted known
    omega = np.linspace(0, np.pi, N_FFT // 2 + 1)
    f = omega / (2 * np.pi)
    S_train = np.where(f <= f_c, 1.0, 0.0) * sd ** 2 / (2 * f_c)       # flat below f_c, as constructed
    S_shift = ar1_spectrum(omega, ar, sd_shift ** 2)
    dh = h[None] - H
    T = spectral_terms(dh, mu_shift, S_shift, S_train, omega)
    total = T["gain"] + T["in_support"] + T["off_support"]
    # check the decomposition against a long simulation
    us = shifted_input(400_000, np.random.default_rng(seed + 1), mu_shift, sd_shift, ar)
    ys = conv(h, us)
    emp = np.array([np.mean((ys[LAGS:] - conv(hh, us)[LAGS:]) ** 2) for hh in H[:10]])
    rel = float(np.max(np.abs(emp - total[:10]) / emp))
    k = keep
    var = np.var(total[k], ddof=1)          # the same normalisation as np.cov
    share = {t: float(np.cov(T[t][k], total[k])[0, 1] / var) for t in ("gain", "in_support", "off_support")}
    t1 = np.maximum(0.0, H.sum(1) - h.sum())
    rho_gain_t1 = spearmanr(T["gain"][k], t1[k]).correlation if t1[k].std() > 0 else float("nan")
    res = dict(models=n_models, equally_accurate=int(k.sum()), validation_nse_range=[float(val[k].min()), float(val.max())],
               support_share_of_frequencies=T["support_share"], decomposition_max_relative_error=rel,
               variance_share=share, H3_off_support_share_at_least_half=bool(share["off_support"] >= 0.5),
               spearman_gain_term_vs_T1_violation=float(rho_gain_t1),
               settings=dict(seed=seed, n_train=n_train, f_c=f_c, mu=mu, sd=sd, mu_shift=mu_shift, sd_shift=sd_shift,
                             ar=ar, noise=noise, lags=LAGS))
    import pandas as pd
    pd.DataFrame(dict(model=np.arange(n_models), validation_nse=val, equally_accurate=keep, ood_mse=total,
                      gain=T["gain"], in_support=T["in_support"], off_support=T["off_support"],
                      t1_violation=t1, gain_hat=H.sum(1))).to_csv(out / "linear_suite.csv", index=False)
    (out / "linear_suite.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("theory_results"))
    ap.add_argument("--models", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    print(json.dumps(main(a.out, a.models, a.seed), indent=2))
