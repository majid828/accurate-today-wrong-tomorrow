"""Interventional stress tests (IST) for rainfall-runoff models.

Any model can be tested if it exposes
    model.warmup                      days of input it needs before the intervention
    model.simulate(cat, t0, P, T, Re) -> Q
where cat and t0 are integer arrays of length B (catchment index and intervention day), P, T and Re
are input windows of shape (warmup + L, B) that start `warmup` days before t0, and Q has the same
shape. Each test runs the model twice on the same window, once as observed and once with the
intervention, in float64, and works with the difference r = Q_perturbed - Q_base over the L days
from t0.

Tests (hydrology)
  T1 conservation    small snow-free rain pulse; returned water / pulse must not exceed c_max
  T3 fading memory   |r| must not grow again after its peak; little mass beyond 3 * tau_rec
  T4 rain sign       no negative response to rain pulses (median, 90th, 99th pct, 2 x max)
  T6 no input        no rise in flow during a 120-day dry spell (receding flow, 30 days above 0 C)
  T7 temperature     +3 C for 10 days: no positive total response in snow-free windows; in snowy
                     windows the 730-day total response stays below 2% of mean annual flow
  T8 magnitude       snow-free pulse pair: response to 2 alpha must not be smaller than to alpha
Placements: 50 start days per catchment in 1983-2009, stratified by season and flow state, chosen
from the observed (noisy) record only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from generator import TRAIN, VALID, hbv, oudin_pet, params_of, period_mask

L_MAX = 730
TESTS = ["T1", "T3_growth", "T3_tail", "T4", "T6", "T7_snowfree", "T7_snowy", "T8"]


# --------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------
class HBVTruth:
    """The true generator, restarted from its stored state on the intervention day."""
    warmup = 0

    def __init__(self, cats: pd.DataFrame, states: np.ndarray):
        self.par = params_of(cats)
        self.states = states                     # (n_days + 1, 4, C): state before each day

    def simulate(self, cat, t0, P, T, Re):
        par = {k: v[cat] for k, v in self.par.items()}
        state0 = self.states[t0, :, cat].T       # (4, B)
        return hbv(par, P, T, oudin_pet(T, Re), state0=state0)


class LinearModel:
    """Convolution model used to test the tests: Q = h * f(P) + temp_coef * T + dry_rise * dry_days.

    With the defaults it is a correct linear reservoir (gain <= 1, h >= 0, exponential decay)."""

    def __init__(self, gain, tau, warmup=730, neg_lobe=0.0, second_hump=0.0, temp_coef=0.0,
                 dry_rise=0.0, saturate=None):
        k = np.arange(warmup + 1, dtype=float)
        gain = np.atleast_1d(gain).astype(float); tau = np.atleast_1d(tau).astype(float)
        h = np.exp(-k[:, None] / tau) / tau
        h = h / h.sum(0) * gain
        if neg_lobe:
            h[5:15] -= neg_lobe * gain / 10
        if second_hump:
            h += second_hump * gain * np.exp(-0.5 * ((k[:, None] - 400) / 30) ** 2) / (30 * np.sqrt(2 * np.pi))
        self.h, self.warmup = h, warmup
        self.temp_coef, self.dry_rise, self.saturate = temp_coef, dry_rise, saturate

    def simulate(self, cat, t0, P, T, Re):
        n, B = P.shape
        x = P if self.saturate is None else P * np.exp(-P / self.saturate)
        Q = np.zeros((n, B))
        h = self.h[:, cat]
        for lag in range(min(n, h.shape[0])):
            Q[lag:] += h[lag] * x[: n - lag]
        Q += self.temp_coef * T
        if self.dry_rise:
            dry = np.zeros((n, B)); run = np.zeros(B)
            for t in range(n):
                run = np.where(P[t] > 0.1, 0.0, run + 1); dry[t] = run
            Q += self.dry_rise * dry
        return Q


# --------------------------------------------------------------------------------------------------
# Catchment constants from the observed (noisy) training record
# --------------------------------------------------------------------------------------------------
def recession_tau(P: np.ndarray, Q: np.ndarray, min_len: int = 10) -> float:
    """Recession time scale (days): -1 / median slope of log Q over rain-free runs of >= min_len days,
    dropping the first two days of each run. A regression over the run is used because the daily
    streamflow error makes day-to-day recession ratios too noisy."""
    dry = P < 0.1
    slopes, t, n = [], 0, len(P)
    while t < n:
        if dry[t]:
            s = t
            while t < n and dry[t]:
                t += 1
            if t - s >= min_len:
                seg = Q[s + 2:t]
                if (seg > 0).all():
                    x = np.arange(len(seg))
                    slopes.append(np.polyfit(x, np.log(seg), 1)[0])
        else:
            t += 1
    if not slopes:
        return 60.0
    m = np.median(slopes)
    return float(np.clip(-1.0 / m if m < 0 else 365.0, 5.0, 365.0))


def catchment_constants(obs: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    tr = period_mask(dates, TRAIN)
    P, Q = obs["P"][tr], obs["Q"][tr]
    rows = []
    for i in range(P.shape[1]):
        wet = P[:, i][P[:, i] > 1.0]
        tau = recession_tau(P[:, i], Q[:, i])
        rows.append(dict(rr=Q[:, i].sum() / P[:, i].sum(), alpha_small=np.median(wet),
                         p90=np.quantile(wet, 0.90), p99=np.quantile(wet, 0.99), pbig=2 * P[:, i].max(),
                         tau_rec=tau, H=int(min(L_MAX, max(365, 4 * tau))),
                         q_mean=Q[:, i].mean(), maf=Q[:, i].mean() * 365.25,
                         q_median=np.median(Q[:, i])))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# Placements
# --------------------------------------------------------------------------------------------------
def _eligible(test, i, obs, dates, const):
    P, T, Q = obs["P"][:, i], obs["T"][:, i], obs["Q"][:, i]
    n = len(P)
    start = int(np.argmax(np.asarray(dates >= TRAIN[0])))
    end = int(np.where(np.asarray(dates <= VALID[1]))[0][-1]) + 1
    H = 120 if test == "T6" else int(const.loc[i, "H"])
    t = np.arange(max(start, 120), end - H)
    if test in ("T1", "T8", "T7_snowfree"):
        Tmin = pd.Series(T).rolling(106).min().shift(-15).values      # min over [t-90, t+15]
        t = t[Tmin[t] > 1.0]
    elif test == "T7_snowy":
        Tm = pd.Series(T).rolling(30).mean().shift(1).values
        t = t[Tm[t] < -1.0]
    elif test == "T6":
        q7 = pd.Series(Q).rolling(7).mean().values
        Tmin30 = pd.Series(T).rolling(30).min().shift(1).values
        t = t[(q7[t - 1] < q7[t - 8]) & (Tmin30[t] > 0.0)]
    elif test == "T6_snowfree":
        # stricter variant: receding flow and no freezing day in the 90 days before the spell
        q7 = pd.Series(Q).rolling(7).mean().values
        Tmin90 = pd.Series(T).rolling(90).min().shift(1).values
        t = t[(q7[t - 1] < q7[t - 8]) & (Tmin90[t] > 1.0)]
    return t


def placements(test, obs, dates, const, n_place=50, seed=0) -> list[np.ndarray]:
    """n_place start days per catchment, spread evenly over 4 seasons x 2 flow states."""
    rng = np.random.default_rng(seed)
    month = dates.month.values
    season = np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8])],
                       [0, 1, 2], 3)
    tr = period_mask(dates, TRAIN)
    out = []
    for i in range(obs["P"].shape[1]):
        t = _eligible(test, i, obs, dates, const)
        if len(t) == 0:
            out.append(t); continue
        qmed = np.median(obs["Q"][tr, i])
        stratum = season[t] * 2 + (obs["Q"][t - 1, i] > qmed)
        groups = [rng.permutation(t[stratum == s]) for s in range(8)]
        groups = [g for g in groups if len(g)]
        chosen, k = [], 0
        while len(chosen) < min(n_place, len(t)):
            g = groups[k % len(groups)]
            j = k // len(groups)
            if j < len(g):
                chosen.append(g[j])
            k += 1
            if k > 8 * n_place * 50:
                break
        out.append(np.sort(np.array(chosen, dtype=int)))
    return out


# --------------------------------------------------------------------------------------------------
# Running interventions
# --------------------------------------------------------------------------------------------------
def _windows(inputs, cat, t0, warmup, L):
    idx = t0[None, :] + np.arange(-warmup, L)[:, None]
    return [inputs[k][idx, cat[None, :]].astype(float) for k in ("P", "T", "Re")]


def paired_runs(model, inputs, cat, t0, L, perturb, chunk=4000):
    """Base and perturbed outputs over the L days from t0. perturb(P, T, w) edits copies in place;
    w is the row of t0 in the window."""
    w = model.warmup
    base, pert = np.empty((L, len(cat))), np.empty((L, len(cat)))
    for s in range(0, len(cat), chunk):
        c, t = cat[s:s + chunk], t0[s:s + chunk]
        P, T, Re = _windows(inputs, c, t, w, L)
        base[:, s:s + chunk] = model.simulate(c, t, P, T, Re)[w:]
        P2, T2 = P.copy(), T.copy()
        perturb(P2, T2, w, c)
        pert[:, s:s + chunk] = model.simulate(c, t, P2, T2, Re)[w:]
    return base, pert


def _flatten(pl):
    cat = np.concatenate([np.full(len(p), i) for i, p in enumerate(pl)]).astype(int)
    t0 = np.concatenate(pl).astype(int)
    return cat, t0


def _horizon_mask(const, cat, L):
    H = const["H"].values[cat]
    return np.arange(L)[:, None] < H[None, :]


def run_battery(model, inputs, const, pl: dict, c_max_margin: float | None = None) -> pd.DataFrame:
    """Violation of every test at every placement. Returns a long table with one row per placement
    and test: catchment, t0, test, pulse size (if any) and the raw quantity and violation."""
    rows = []
    # ---- rain pulses: T4 at four sizes, T3 on the same responses, T1 and T8 on snow-free days
    for name, col in (("small", "alpha_small"), ("p90", "p90"), ("p99", "p99"), ("big", "pbig")):
        cat, t0 = _flatten(pl["T4"])
        a = const[col].values[cat]
        amt = const[col].values

        def perturb(P, T, w, c, amt=amt):
            P[w] += amt[c]
        base, pert = paired_runs(model, inputs, cat, t0, L_MAX, perturb)
        r = (pert - base) * _horizon_mask(const, cat, L_MAX)
        neg = np.maximum(-r, 0).sum(0) / a
        absr = np.abs(r)
        pk = absr.argmax(0)
        before = np.arange(L_MAX)[:, None] < pk[None, :]
        runmin = np.minimum.accumulate(np.where(before, np.inf, absr), axis=0)
        growth = np.max(np.where(before, -np.inf, absr - runmin), axis=0) / np.maximum(absr.max(0), 1e-12)
        tail_start = np.ceil(3 * const["tau_rec"].values[cat]).astype(int)
        tail = (absr * (np.arange(L_MAX)[:, None] >= tail_start[None, :])).sum(0) / np.maximum(absr.sum(0), 1e-12)
        # weak fading memory: the response over the last 30 days of the full 730-day window, relative to
        # its peak (computed on the whole window, not cut at H)
        rfull = pert - base
        end = np.abs(rfull[-30:]).mean(0) / np.maximum(np.abs(rfull).max(0), 1e-12)
        for k in range(len(cat)):
            rows.append((cat[k], t0[k], "T4", name, neg[k]))
            rows.append((cat[k], t0[k], "T3_growth", name, growth[k]))
            rows.append((cat[k], t0[k], "T3_tail", name, tail[k]))
            rows.append((cat[k], t0[k], "T3_end", name, end[k]))
    # ---- T1 conservation (small snow-free pulses): raw value is returned / input
    cat, t0 = _flatten(pl["T1"])
    amt = const["alpha_small"].values
    base, pert = paired_runs(model, inputs, cat, t0, L_MAX, lambda P, T, w, c: P.__setitem__(w, P[w] + amt[c]))
    frac = ((pert - base) * _horizon_mask(const, cat, L_MAX)).sum(0) / amt[cat]
    for k in range(len(cat)):
        rows.append((cat[k], t0[k], "T1", "small", frac[k]))
    # ---- T8 magnitude: pulse pair alpha = p90 and 2 alpha
    cat, t0 = _flatten(pl["T8"])
    p90 = const["p90"].values
    hm = _horizon_mask(const, cat, L_MAX)
    b1, p1 = paired_runs(model, inputs, cat, t0, L_MAX, lambda P, T, w, c: P.__setitem__(w, P[w] + p90[c]))
    b2, p2 = paired_runs(model, inputs, cat, t0, L_MAX, lambda P, T, w, c: P.__setitem__(w, P[w] + 2 * p90[c]))
    R1, R2 = ((p1 - b1) * hm).sum(0), ((p2 - b2) * hm).sum(0)
    v8 = np.maximum(0.0, R1 - R2) / p90[cat]
    for k in range(len(cat)):
        rows.append((cat[k], t0[k], "T8", "p90", v8[k]))
    # ---- T6 dry spell: rise of the perturbed flow above its running minimum, in mean-flow units
    for key in ("T6", "T6_snowfree"):
        if key not in pl:
            continue
        cat, t0 = _flatten(pl[key])
        _, pert = paired_runs(model, inputs, cat, t0, 120, lambda P, T, w, c: P.__setitem__(slice(w, w + 120), 0.0))
        rise = np.max(pert - np.minimum.accumulate(pert, axis=0), axis=0) / const["q_mean"].values[cat]
        for k in range(len(cat)):
            rows.append((cat[k], t0[k], key, "120d", rise[k]))
    # ---- T7 warm spells (+3 C for 10 days)
    for test in ("T7_snowfree", "T7_snowy"):
        cat, t0 = _flatten(pl[test])
        if len(cat) == 0:
            continue

        def warm(P, T, w, c):
            T[w:w + 10] += 3.0
        base, pert = paired_runs(model, inputs, cat, t0, L_MAX, warm)
        if test == "T7_snowfree":
            tot = ((pert - base) * _horizon_mask(const, cat, L_MAX)).sum(0)
            val = tot / (const["q_mean"].values[cat] * 10)
        else:
            tot = (pert - base).sum(0)
            val = tot / const["maf"].values[cat]
        for k in range(len(cat)):
            rows.append((cat[k], t0[k], test, "+3C", val[k]))
    df = pd.DataFrame(rows, columns=["catchment", "t0", "test", "size", "value"])
    return df


# Default pass rules (the raw value must not exceed the threshold). T1 compares the returned
# fraction with the catchment's runoff ratio plus a margin; the margin is calibrated on the truth.
DEFAULT_TOL = {"T4": 0.01, "T3_growth": 0.05, "T3_tail": 0.10, "T3_end": 0.05, "T6": 0.01, "T6_snowfree": 0.01,
               "T7_snowfree": 0.0, "T7_snowy": 0.02, "T8": 0.0}     # thresholds of validity_check.csv


T1_BOUND = 1.001     # physical bound: returned water may not exceed the pulse (+0.001 numerical)


def violations(df: pd.DataFrame, const: pd.DataFrame, t1_margin: float | None = None, tol: dict | None = None,
               t1_bound: float | None = None) -> pd.DataFrame:
    """Adds the threshold and the violation (amount above the threshold, zero if passed).
    T1's threshold is t1_bound if given (the registered rule), otherwise runoff ratio + t1_margin."""
    tol = {**DEFAULT_TOL, **(tol or {})}
    if t1_bound is not None:
        t1_thr = np.full(len(df), float(t1_bound))
    elif t1_margin is not None:
        t1_thr = const["rr"].values[df["catchment"].values] + t1_margin
    else:
        raise ValueError("give t1_bound or t1_margin")
    thr = np.where(df["test"] == "T1", t1_thr, df["test"].map(tol).fillna(0.0).values)
    out = df.copy()
    out["threshold"] = thr
    out["violation"] = np.maximum(0.0, out["value"].values - thr)
    out["passed"] = out["value"].values <= thr + 1e-9
    return out


def stress_score(viol: pd.DataFrame, tests=("T1", "T3", "T4", "T6", "T7", "T8")) -> pd.Series:
    """Mean violation per test family for one model (one value per family); ranking across a
    comparison set is done by the caller (rank-mean of these values)."""
    fam = viol["test"].str.split("_").str[0]
    return viol.assign(family=fam).query("family in @tests").groupby("family")["violation"].mean()
