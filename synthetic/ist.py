"""Interventional stress tests (IST v6.2) for any learned dynamical model and any set of input channels.

This is the domain-general form of stress_tests.py (which stays as registered for Gate 1). It is used for
the synthetic zoo, CAMELS-US and the remedy (hydrology), and holds the data-derived constraint recipes and
the split-half validity check of the plan (Shared methods). Electricity-demand tests are in ist_power.py.

Model interface
    model.warmup                 steps of input the model needs before the intervention
    model.simulate(cat, t0, X)   X: {channel: array (warmup + L, B)}, windows that start `warmup` steps
                                 before t0; returns the output, (warmup + L, B)
LegacyModel adapts a stress_tests-style model (simulate(cat, t0, P, T, Re)).

Channels name the inputs: `rain` gets pulses and dry spells, every channel in `temp` is shifted by warm
and cold spells (Daymet's tmax and tmin together), and `names` lists every channel in the inputs.
With Channels() (P, T and Re) hydrology_battery reproduces stress_tests.run_battery exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

L_MAX = 730


@dataclass(frozen=True)
class Channels:
    rain: str = "P"
    temp: tuple = ("T",)
    names: tuple = ("P", "T", "Re")


@dataclass
class Periods:
    """Index ranges (into the daily record) of the training and validation years. Placements are drawn
    from train_start to valid_end, as in Gate 1."""
    train: tuple
    valid: tuple
    extra: dict = field(default_factory=dict)


class LegacyModel:
    """A stress_tests-style model (simulate(cat, t0, P, T, Re)) with the IST interface."""

    def __init__(self, model):
        self.model, self.warmup = model, model.warmup

    def simulate(self, cat, t0, X):
        return self.model.simulate(cat, t0, X["P"], X["T"], X["Re"])


def temperature(inputs: dict, ch: Channels) -> np.ndarray:
    """The temperature used for regimes and placement: the mean of the temperature channels."""
    return np.mean([inputs[k] for k in ch.temp], axis=0)


# --------------------------------------------------------------------------------------------------
# Data-derived constants and recipes (training data only)
# --------------------------------------------------------------------------------------------------
def recession_tau(P: np.ndarray, Q: np.ndarray, min_len: int = 10) -> float:
    """Recession time scale (days): -1 / median slope of log Q over rain-free runs of >= min_len days,
    dropping the first two days of each run (as stress_tests.recession_tau)."""
    dry = P < 0.1
    slopes, t, n = [], 0, len(P)
    while t < n:
        if dry[t]:
            s = t
            while t < n and dry[t]:
                t += 1
            if t - s >= min_len:
                seg = Q[s + 2:t]
                if (seg > 0).all() and len(seg) >= 3:
                    slopes.append(np.polyfit(np.arange(len(seg)), np.log(seg), 1)[0])
        else:
            t += 1
    if not slopes:
        return 60.0
    m = np.median(slopes)
    return float(np.clip(-1.0 / m if m < 0 else 365.0, 5.0, 365.0))


def site_constants(P: np.ndarray, Q: np.ndarray, rows: np.ndarray, c_max_margin: float = 0.0) -> pd.DataFrame:
    """Per site, from the rows (days) given: runoff ratio, c_max = runoff ratio x (1 + margin), pulse sizes
    (median wet day, 90th and 99th percentile, twice the maximum), recession time scale, horizon H and flow
    levels. P and Q are (days, sites); NaNs are ignored."""
    out = []
    for i in range(P.shape[1]):
        p, q = P[rows, i], Q[rows, i]
        ok = ~(np.isnan(p) | np.isnan(q))
        wet = p[ok][p[ok] > 1.0]
        tau = recession_tau(np.where(ok, p, 0.0), np.where(ok, q, np.nan))
        rr = q[ok].sum() / p[ok].sum()
        out.append(dict(rr=rr, c_max=rr * (1 + c_max_margin), alpha_small=np.median(wet),
                        p90=np.quantile(wet, 0.90), p99=np.quantile(wet, 0.99), pbig=2 * np.nanmax(p),
                        tau_rec=tau, H=int(min(L_MAX, max(365, 4 * tau))), q_mean=np.nanmean(q),
                        maf=np.nanmean(q) * 365.25, q_median=np.nanmedian(q)))
    return pd.DataFrame(out)


def lagged_response(P: np.ndarray, T: np.ndarray, Q: np.ndarray, rows: np.ndarray, lags: int = 60,
                    ridge: float = 1.0, doy: np.ndarray | None = None) -> dict:
    """Distributed-lag regression of daily flow on the last `lags` days of rain and temperature (ridge,
    standardised, with an annual cycle): a data-derived partial dependence. Returns the cumulative rain
    and temperature responses and the rain kernel's e-folding time (a cross-check of the recession time
    scale, in the spirit of ERRA, not ERRA itself)."""
    idx = rows[rows >= lags]
    Xp = np.stack([P[idx - l] for l in range(lags)], 1)
    Xt = np.stack([T[idx - l] for l in range(lags)], 1)
    cols = [Xp, Xt]
    if doy is not None:
        ang = 2 * np.pi * doy[idx] / 365.25
        cols.append(np.column_stack([np.sin(ang), np.cos(ang)]))
    X = np.column_stack(cols)
    y = Q[idx]
    ok = ~(np.isnan(X).any(1) | np.isnan(y))
    X, y = X[ok], y[ok]
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    beta = np.linalg.solve(Z.T @ Z + ridge * len(y) * 1e-3 * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    b = beta / sd
    bp, bt = b[:lags], b[lags:2 * lags]
    cum = np.cumsum(np.maximum(bp, 0))
    efold = int(np.searchsorted(cum, (1 - np.exp(-1)) * cum[-1])) + 1 if cum[-1] > 0 else np.nan
    return dict(rain_total=float(bp.sum()), temp_total=float(bt.sum()), rain_kernel=bp, efold=efold, n=int(ok.sum()))


def sign_stability(P, T, Q, rows, years, n_boot: int = 500, seed: int = 0, frac: float = 0.95, **kw) -> dict:
    """Sign of the rain and temperature partial dependence (lagged_response) that holds in at least `frac`
    of block-bootstrap resamples over years; 0 = no stable sign (no sign constraint)."""
    rng = np.random.default_rng(seed)
    uy = np.unique(years[rows])
    res = {"rain": [], "temp": []}
    for _ in range(n_boot):
        pick = rng.choice(uy, len(uy), replace=True)
        rb = np.concatenate([rows[years[rows] == y] for y in pick])
        r = lagged_response(P, T, Q, np.sort(rb), **kw)
        res["rain"].append(r["rain_total"]); res["temp"].append(r["temp_total"])
    out = {}
    for k, v in res.items():
        v = np.array(v)
        out[k] = 1 if np.mean(v > 0) >= frac else (-1 if np.mean(v < 0) >= frac else 0)
        out[f"{k}_share_positive"] = float(np.mean(v > 0))
    return out


def snow_free(T: np.ndarray) -> np.ndarray:
    """Snow-free days of one site: minimum temperature over [t - 90, t + 15] above 1 C (regime split)."""
    return pd.Series(T).rolling(106).min().shift(-15).values > 1.0


def dry_runs(P: np.ndarray, rows: np.ndarray, min_len: int = 10) -> list[tuple[int, int]]:
    """Rain-free runs (P < 0.1) of at least min_len days inside rows: (start, end) pairs."""
    sel = np.zeros(len(P), bool)
    sel[rows] = True
    dry = (P < 0.1) & sel
    out, t = [], 0
    while t < len(P):
        if dry[t]:
            s = t
            while t < len(P) and dry[t]:
                t += 1
            if t - s >= min_len:
                out.append((s, t))
        else:
            t += 1
    return out


def split_half_validity(P: np.ndarray, T: np.ndarray, Q: np.ndarray, dates: pd.DatetimeIndex, train_rows: np.ndarray,
                        c_max_margin: float, n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """A20: fit the recipes on odd training years, check them on even ones, per site. Returns one row per
    site with a pass flag per test family:
      T1  held-out runoff ratio <= c_max fitted on the other half
      T3  recession time scales of the two halves within a factor of 2
      T4  stable snow-free rain sign the same in both halves and positive (T8 follows T4)
      T6  observed flow rises over fewer than 5% of held-out snow-free dry runs (>= 10 days)
      T7  stable snow-free temperature sign the same in both halves and not positive
    """
    years = dates.year.values
    tr = np.asarray(train_rows)
    rows = []
    for i in range(P.shape[1]):
        p, t, q = P[:, i], T[:, i], Q[:, i]
        halves = [tr[years[tr] % 2 == 1], tr[years[tr] % 2 == 0]]
        c = [site_constants(p[:, None], q[:, None], h, c_max_margin).iloc[0] for h in halves]
        sf = snow_free(t)
        # regimes first: both signs are estimated in the snow-free regime, where rain reaches the stream as
        # rain (in snowy periods a pulse is stored as snow beyond the lag window and the sign is not stable)
        # the lag window follows the site's memory: three recession time scales, 60 to 180 days
        lags = int(np.clip(round(3 * c[0]["tau_rec"]), 60, 180))
        sgn = [sign_stability(p, t, q, h[sf[h]], years, n_boot=n_boot, seed=seed, lags=lags,
                              doy=dates.day_of_year.values) for h in halves]
        sgn_sf = sgn
        runs = [r for r in dry_runs(p, halves[1][sf[halves[1]]]) if r[1] - r[0] >= 10]
        rises = [q[e - 1] > q[s + 2] * 1.0001 for s, e in runs if not np.isnan(q[s + 2]) and not np.isnan(q[e - 1])]
        rows.append(dict(
            site=i, rr_fit=c[0]["rr"], rr_heldout=c[1]["rr"], c_max_fit=c[0]["c_max"],
            tau_fit=c[0]["tau_rec"], tau_heldout=c[1]["tau_rec"], rain_sign=(sgn[0]["rain"], sgn[1]["rain"]),
            temp_sign_snowfree=(sgn_sf[0]["temp"], sgn_sf[1]["temp"]), dry_runs=len(rises),
            share_rising=float(np.mean(rises)) if rises else np.nan,
            T1=bool(c[1]["rr"] <= c[0]["c_max"]),
            T3=bool(max(c[0]["tau_rec"], c[1]["tau_rec"]) <= 2 * min(c[0]["tau_rec"], c[1]["tau_rec"])),
            T4=bool(sgn[0]["rain"] == sgn[1]["rain"] == 1),
            T6=bool(rises and np.mean(rises) < 0.05),
            T7=bool(sgn_sf[0]["temp"] == sgn_sf[1]["temp"] and sgn_sf[0]["temp"] <= 0)))
        rows[-1]["T8"] = rows[-1]["T4"]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# Placements
# --------------------------------------------------------------------------------------------------
def eligible(test: str, i: int, rain: np.ndarray, temp: np.ndarray, flow: np.ndarray, const: pd.DataFrame,
             start: int, end: int) -> np.ndarray:
    """Start days of a test in site i between start and end (as stress_tests._eligible)."""
    T, Q = temp[:, i], flow[:, i]
    H = 120 if test == "T6" else int(const.loc[i, "H"])      # as registered: T6_snowfree keeps the site's H
    t = np.arange(max(start, 120), end - H)
    if test in ("T1", "T8", "T7_snowfree"):
        Tmin = pd.Series(T).rolling(106).min().shift(-15).values
        t = t[Tmin[t] > 1.0]
    elif test == "T7_snowy":
        Tm = pd.Series(T).rolling(30).mean().shift(1).values
        t = t[Tm[t] < -1.0]
    elif test == "T6":
        q7 = pd.Series(Q).rolling(7).mean().values
        Tmin30 = pd.Series(T).rolling(30).min().shift(1).values
        t = t[(q7[t - 1] < q7[t - 8]) & (Tmin30[t] > 0.0)]
    elif test == "T6_snowfree":
        q7 = pd.Series(Q).rolling(7).mean().values
        Tmin90 = pd.Series(T).rolling(90).min().shift(1).values
        t = t[(q7[t - 1] < q7[t - 8]) & (Tmin90[t] > 1.0)]
    return t


def placements(test: str, rain, temp, flow, dates: pd.DatetimeIndex, const: pd.DataFrame, train_rows: np.ndarray,
               start: int, end: int, n_place: int = 50, seed: int = 0, allowed: np.ndarray | None = None,
               sites=None) -> list[np.ndarray]:
    """n_place start days per site, spread evenly over 4 seasons x 2 flow states (as stress_tests.placements).
    allowed (T, S) bool, if given, restricts start days to each site's own days (its training years);
    sites, if given, limits the sites (others get no placements)."""
    rng = np.random.default_rng(seed)
    month = dates.month.values
    season = np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8])], [0, 1, 2], 3)
    out = []
    for i in range(rain.shape[1]):
        if sites is not None and i not in sites:
            out.append(np.array([], dtype=int)); continue
        t = eligible(test, i, rain, temp, flow, const, start, end)
        if allowed is not None:
            t = t[allowed[t, i]]
        if len(t) == 0:
            out.append(t); continue
        rows_i = train_rows if allowed is None else np.where(allowed[:, i])[0]
        qmed = np.nanmedian(flow[rows_i, i])
        stratum = season[t] * 2 + (flow[t - 1, i] > qmed)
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
def windows(inputs: dict, cat, t0, warmup: int, L: int, names) -> dict:
    idx = t0[None, :] + np.arange(-warmup, L)[:, None]
    return {k: inputs[k][idx, cat[None, :]].astype(float) for k in names}


def paired_runs(model, inputs: dict, cat, t0, L: int, perturb, names, chunk: int = 4000):
    """Base and perturbed outputs over the L steps from t0; perturb(X, w, c) edits copies in place, w is
    the row of t0 in the window."""
    w = model.warmup
    base, pert = np.empty((L, len(cat))), np.empty((L, len(cat)))
    for s in range(0, len(cat), chunk):
        c, t = cat[s:s + chunk], t0[s:s + chunk]
        X = windows(inputs, c, t, w, L, names)
        base[:, s:s + chunk] = model.simulate(c, t, X)[w:]
        X2 = {k: v.copy() for k, v in X.items()}
        perturb(X2, w, c)
        pert[:, s:s + chunk] = model.simulate(c, t, X2)[w:]
    return base, pert


def _flatten(pl):
    cat = np.concatenate([np.full(len(p), i) for i, p in enumerate(pl)]).astype(int)
    return cat, np.concatenate(pl).astype(int)


def _hmask(const, cat, L):
    return np.arange(L)[:, None] < const["H"].values[cat][None, :]


def hydrology_battery(model, inputs: dict, const: pd.DataFrame, pl: dict, ch: Channels = Channels(),
                      responses: dict | None = None) -> pd.DataFrame:
    """Every hydrology test at every placement (one row per placement and test: catchment, t0, test, size,
    value), with the definitions of stress_tests.run_battery. If `responses` is a dict, the T1 and small-pulse
    responses are stored in it (for the linearity check and the theory experiments)."""
    rows = []
    R, names = ch.rain, ch.names

    def add_rain(amount, scale=1.0):
        def f(X, w, c):
            X[R][w] += scale * amount[c]
        return f

    for name, col in (("small", "alpha_small"), ("p90", "p90"), ("p99", "p99"), ("big", "pbig")):
        cat, t0 = _flatten(pl["T4"])
        a = const[col].values[cat]
        base, pert = paired_runs(model, inputs, cat, t0, L_MAX, add_rain(const[col].values), names)
        r = (pert - base) * _hmask(const, cat, L_MAX)
        neg = np.maximum(-r, 0).sum(0) / a
        absr = np.abs(r)
        pk = absr.argmax(0)
        before = np.arange(L_MAX)[:, None] < pk[None, :]
        runmin = np.minimum.accumulate(np.where(before, np.inf, absr), axis=0)
        growth = np.max(np.where(before, -np.inf, absr - runmin), axis=0) / np.maximum(absr.max(0), 1e-12)
        tail_start = np.ceil(3 * const["tau_rec"].values[cat]).astype(int)
        tail = (absr * (np.arange(L_MAX)[:, None] >= tail_start[None, :])).sum(0) / np.maximum(absr.sum(0), 1e-12)
        rfull = pert - base
        end = np.abs(rfull[-30:]).mean(0) / np.maximum(np.abs(rfull).max(0), 1e-12)
        if responses is not None and name == "small":
            responses["T4_small"] = (cat, t0, rfull)
        for k in range(len(cat)):
            rows.append((cat[k], t0[k], "T4", name, neg[k]))
            rows.append((cat[k], t0[k], "T3_growth", name, growth[k]))
            rows.append((cat[k], t0[k], "T3_tail", name, tail[k]))
            rows.append((cat[k], t0[k], "T3_end", name, end[k]))
    cat, t0 = _flatten(pl["T1"])
    amt = const["alpha_small"].values
    base, pert = paired_runs(model, inputs, cat, t0, L_MAX, add_rain(amt), names)
    frac = ((pert - base) * _hmask(const, cat, L_MAX)).sum(0) / amt[cat]
    if responses is not None:
        responses["T1"] = (cat, t0, pert - base)
    for k in range(len(cat)):
        rows.append((cat[k], t0[k], "T1", "small", frac[k]))
    cat, t0 = _flatten(pl["T8"])
    p90 = const["p90"].values
    hm = _hmask(const, cat, L_MAX)
    b1, p1 = paired_runs(model, inputs, cat, t0, L_MAX, add_rain(p90), names)
    b2, p2 = paired_runs(model, inputs, cat, t0, L_MAX, add_rain(p90, 2.0), names)
    v8 = np.maximum(0.0, ((p1 - b1) * hm).sum(0) - ((p2 - b2) * hm).sum(0)) / p90[cat]
    for k in range(len(cat)):
        rows.append((cat[k], t0[k], "T8", "p90", v8[k]))
    for key in ("T6", "T6_snowfree"):
        if key not in pl:
            continue
        cat, t0 = _flatten(pl[key])

        def dry(X, w, c):
            X[R][w:w + 120] = 0.0
        _, pert = paired_runs(model, inputs, cat, t0, 120, dry, names)
        rise = np.max(pert - np.minimum.accumulate(pert, axis=0), axis=0) / const["q_mean"].values[cat]
        for k in range(len(cat)):
            rows.append((cat[k], t0[k], key, "120d", rise[k]))
    for test in ("T7_snowfree", "T7_snowy"):
        cat, t0 = _flatten(pl[test])
        if len(cat) == 0:
            continue

        def warm(X, w, c):
            for k in ch.temp:
                X[k][w:w + 10] += 3.0
        base, pert = paired_runs(model, inputs, cat, t0, L_MAX, warm, names)
        if test == "T7_snowfree":
            val = ((pert - base) * _hmask(const, cat, L_MAX)).sum(0) / (const["q_mean"].values[cat] * 10)
        else:
            val = (pert - base).sum(0) / const["maf"].values[cat]
        for k in range(len(cat)):
            rows.append((cat[k], t0[k], test, "+3C", val[k]))
    return pd.DataFrame(rows, columns=["catchment", "t0", "test", "size", "value"])


# --------------------------------------------------------------------------------------------------
# Violations and scores
# --------------------------------------------------------------------------------------------------
DEFAULT_TOL = {"T4": 0.01, "T3_growth": 0.05, "T3_tail": 0.10, "T3_end": 0.05, "T6": 0.01, "T6_snowfree": 0.01,
               "T7_snowfree": 0.0, "T7_snowy": 0.02, "T8": 0.0}
FAMILY = {"T1": "T1", "T3_end": "T3", "T4": "T4", "T6_snowfree": "T6", "T7_snowfree": "T7", "T7_snowy": "T7",
          "T8": "T8"}
# Paired tests of each shift (Table "Tests that resemble each shift"); S_nm leaves them out. "T3s"/"T4s"
# are T3 and T4 on pulses below the 90th percentile (the small pulses).
SCORES = {
    "S": ["T1", "T3", "T4", "T6", "T7", "T8"],
    "SP": ["T1", "T3", "T4", "T6", "T8"],
    "nm_warming": ["T1", "T3", "T4", "T8"],                  # S1, differential split-sample, humid -> arid
    "nm_extremes": ["T1", "T3s", "T4s", "T6", "T7"],         # S2, CAMELS-US extremes
    "nm_none": ["T1", "T3", "T4", "T6", "T7", "T8"],         # S3 (no paired test)
    "nm_prepost": ["T1", "T3", "T4", "T6", "T8"],            # CAMELS-US pre/post
}


def violations(df: pd.DataFrame, const: pd.DataFrame | None = None, tol: dict | None = None,
               t1_bound: float | None = 1.001, use_c_max: bool = False) -> pd.DataFrame:
    """Threshold and violation (amount above the threshold) per row. T1's threshold is the physical bound
    (Gate 1) or, with use_c_max, the site's data-derived c_max (real data)."""
    tol = {**DEFAULT_TOL, **(tol or {})}
    if use_c_max:
        t1_thr = const["c_max"].values[df["catchment"].values]
    else:
        t1_thr = np.full(len(df), float(t1_bound))
    thr = np.where(df["test"] == "T1", t1_thr, df["test"].map(tol).fillna(0.0).values)
    out = df.copy()
    out["threshold"] = thr
    out["violation"] = np.maximum(0.0, out["value"].values - thr)
    return out


def family_means(v: pd.DataFrame, by=("model", "catchment"), exclude: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean violation per model, site and family (with T3s and T4s on small pulses). exclude: rows
    (catchment, family) dropped by a validity check, so the family leaves that site's score."""
    v = v[v["test"].isin(FAMILY)].copy()
    v["family"] = v["test"].map(FAMILY)
    small = v[v["test"].isin(["T3_end", "T4"]) & (v["size"] == "small")].copy()
    small["family"] = small["family"] + "s"
    allv = pd.concat([v, small])
    if exclude is not None and len(exclude):
        ex = exclude.assign(_x=1)
        allv["base_family"] = allv["family"].str.rstrip("s")
        allv = allv.merge(ex.rename(columns={"family": "base_family"}), on=["catchment", "base_family"], how="left")
        allv = allv[allv["_x"].isna()].drop(columns=["_x", "base_family"])
    return allv.groupby(list(by) + ["family"])["violation"].mean().unstack("family").reset_index()


def rank_score(table: pd.DataFrame, families: list[str], set_col: str = "catchment", model_col: str = "model") -> pd.Series:
    """Rank-mean score: within each site, mid-rank each family's violation across the comparison set
    (1 = fewest) and average the ranks over the families present. Returns one value per row of table."""
    out = pd.Series(np.nan, index=table.index)
    for _, g in table.groupby(set_col):
        ranks = []
        for f in families:
            if f in g and g[f].notna().any():
                ranks.append(g[f].rank(method="average"))
        if ranks:
            out.loc[g.index] = pd.concat(ranks, axis=1).mean(axis=1)
    return out
