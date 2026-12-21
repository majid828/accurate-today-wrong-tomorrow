"""Interventional stress tests for electricity demand (plan, Phase 5), built from training data only.

Constants per authority (training hours only):
  regimes   change-point regression of daily mean demand on daily mean temperature,
            D = a + b_h max(0, T_h - T) + b_c max(0, T - T_c), grid search over T_h (5th-60th percentile of
            daily temperature) and T_c (40th-95th), T_h <= T_c, least squares
  tau       relaxation time (hours): the time constant (6-120 h grid) of the exponentially smoothed
            temperature that, through the heating and cooling terms, best fits the hourly demand anomaly
            (minus its hour-of-week mean), least squares
  H         response horizon for the sums: min(336, 72 + 4 tau) hours
Split-half validity (odd against even training years): a regime is valid if its slope is positive in both
halves and its balance point moves by at most 3 C; T3 if tau agrees within a factor 2; T6 if both regimes
are valid and the mild band (T_h + 2, T_c - 2) is at least 1 C wide. Families that fail are excluded at
that authority (T7 and T8 if neither regime is valid; a single invalid regime gets no placements).

Spells (registered here): +3 and +6 C (heat) or -3 and -6 C (cold) for 72 hours, starting at hours whose
next 72 hours average at least 2 C above T_c (heat) or below T_h (cold); +-2 C for 72 hours in mild windows
(every 24-hour mean temperature from 72 hours before the spell to 24 hours after it inside the mild band
(T_h + 2, T_c - 2), so that the shifted daily means stay between the balance points). 50 start hours per authority and spell kind, spread over the months,
from training hours whose next 336 hours are training hours too. With r the paired response (perturbed
minus unperturbed prediction, demand over baseline) and B the unperturbed sum, over t < H:
  T7_heat / T7_cold    -sum r(+3 / -3) / B               (heat or cold must raise demand)        tol 0
  T8_heat / T8_cold    (sum r(3) - sum r(6)) / B          (the larger spell raises demand more)    tol 0
  T3_decay             mean |r6| over the 24 h from 72 + D, D = min(4 tau, 240), over max |r6|, divided by
                       exp(-D / tau), the decay that relaxation time allows (the response has decayed)  tol 2
  T3_regrow            max over t >= 72 of |r6(t)| - min_{72<=u<=t} |r6(u)|, over max |r6|          tol 0.05
  T6                   max(sum r(+2), sum r(-2)) / B      (no temperature-driven rise when mild)  tol 0.01
Families: T3 (decay, regrow, after heat and cold spells), T6, T7 (heat, cold), T8 (heat, cold). T1 and T4 have
no counterpart. S is the rank-mean over the informative families of T3, T6, T7 and T8; S_heat over T3 and T6
(the non-mimicking score for extreme seasons).
Informativeness: a model violates a family if at least 5% of its placements violate one of its tests; a
family enters the scores only if at least 10% of the first 10 trained models violate it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synthetic"))
import ist                                     # noqa: E402

SPELL, L, MILD = 72, 336, 2.0
SIZES = (3.0, 6.0)
N_PLACE = 50
TOL = {"T3_decay": 2.0, "T3_regrow": 0.05, "T6": 0.01, "T7_heat": 0.0, "T7_cold": 0.0, "T8_heat": 0.0, "T8_cold": 0.0}
FAMILY = {"T3_decay": "T3", "T3_regrow": "T3", "T6": "T6", "T7_heat": "T7", "T7_cold": "T7", "T8_heat": "T8", "T8_cold": "T8"}
SCORE_FAMILIES = {"S": ["T3", "T6", "T7", "T8"], "S_heat": ["T3", "T6"]}
MODEL_SHARE, MODELS_SHARE, FIRST_MODELS = 0.05, 0.10, 10


# --------------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------------
def daily(x: np.ndarray, dates: pd.DatetimeIndex, mask: np.ndarray, min_hours: int = 20) -> pd.Series:
    s = pd.Series(np.where(mask, x, np.nan), index=dates.normalize())
    g = s.groupby(level=0)
    return g.mean()[g.count() >= min_hours]


def change_point(Td: np.ndarray, Dd: np.ndarray, n: int = 23) -> dict:
    ok = np.isfinite(Td) & np.isfinite(Dd)
    T, D = Td[ok], Dd[ok]
    best = None
    for th in np.quantile(T, np.linspace(0.05, 0.60, n)):
        for tc in np.quantile(T, np.linspace(0.40, 0.95, n)):
            if tc < th:
                continue
            X = np.column_stack([np.ones_like(T), np.maximum(0, th - T), np.maximum(0, T - tc)])
            beta, *_ = np.linalg.lstsq(X, D, rcond=None)
            sse = float(np.sum((D - X @ beta) ** 2))
            if best is None or sse < best[0]:
                best = (sse, th, tc, beta)
    sse, th, tc, beta = best
    r2 = 1 - sse / float(np.sum((D - D.mean()) ** 2))
    return dict(T_h=float(th), T_c=float(tc), a=float(beta[0]), b_h=float(beta[1]), b_c=float(beta[2]), r2=float(r2))


TAU_GRID = (6, 9, 12, 18, 24, 36, 48, 72, 96, 120)


def relaxation_tau(T: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, mask: np.ndarray, cp: dict,
                   n_max: int = 40000, seed: int = 0) -> float:
    """Thermal relaxation time (hours): the time constant tau in TAU_GRID whose exponentially smoothed
    temperature, through the change-point model's heating and cooling terms, best explains the hourly demand
    anomaly (minus its hour-of-week mean) on training hours, by least squares."""
    how = dates.dayofweek.values * 24 + dates.hour.values
    yy = np.where(mask, y, np.nan)
    anom = yy - pd.Series(yy).groupby(how).transform("mean").values
    rows = np.where(mask & np.isfinite(anom))[0]
    rows = rows[rows >= 240]
    if len(rows) < 500:
        return 24.0
    rng = np.random.default_rng(seed)
    if len(rows) > n_max:
        rows = np.sort(rng.choice(rows, n_max, replace=False))
    Tf = pd.Series(T).interpolate(limit_direction="both").values
    best, best_sse = 24.0, np.inf
    for tau in TAU_GRID:
        Ts = pd.Series(Tf).ewm(alpha=1 - np.exp(-1.0 / tau), adjust=False).mean().values[rows]
        X = np.column_stack([np.ones(len(rows)), np.maximum(0, cp["T_h"] - Ts), np.maximum(0, Ts - cp["T_c"])])
        beta, *_ = np.linalg.lstsq(X, anom[rows], rcond=None)
        sse = float(np.sum((anom[rows] - X @ beta) ** 2))
        if sse < best_sse:
            best, best_sse = float(tau), sse
    return best


def site_constants(T: np.ndarray, y: np.ndarray, dates: pd.DatetimeIndex, train: np.ndarray) -> pd.DataFrame:
    rows = []
    for i in range(T.shape[1]):
        if not train[:, i].any():
            rows.append(dict(T_h=np.nan, T_c=np.nan, a=np.nan, b_h=np.nan, b_c=np.nan, r2=np.nan, tau=24.0, H=L,
                             level=np.nan, sens_obs=np.nan))
            continue
        Td = daily(T[:, i], dates, train[:, i])
        Dd = daily(y[:, i], dates, train[:, i] & np.isfinite(y[:, i]))
        j = Td.index.intersection(Dd.index)
        cp = change_point(Td.loc[j].values, Dd.loc[j].values)
        tau = relaxation_tau(T[:, i], y[:, i], dates, train[:, i], cp)
        Tj = Td.loc[j].values
        slope = np.where(Tj > cp["T_c"], cp["b_c"], np.where(Tj < cp["T_h"], -cp["b_h"], 0.0))
        rows.append(dict(cp, tau=tau, H=int(min(L, SPELL + 4 * tau)), level=float(Dd.mean()),
                         sens_obs=float(np.mean(slope) / Dd.mean())))
    return pd.DataFrame(rows)


def split_half_validity(T, y, dates, train) -> pd.DataFrame:
    yr = dates.year.values
    out = []
    for i in range(T.shape[1]):
        years = sorted(set(yr[train[:, i]]))
        if len(years) < 2:
            out.append(dict(catchment=i, heat=False, cold=False, T3=False, T6=False)); continue
        res = []
        for half in (years[0::2], years[1::2]):
            m = train[:, i] & np.isin(yr, half)
            Td, Dd = daily(T[:, i], dates, m), daily(y[:, i], dates, m & np.isfinite(y[:, i]))
            j = Td.index.intersection(Dd.index)
            if len(j) < 60:
                res.append(None); continue
            cp = change_point(Td.loc[j].values, Dd.loc[j].values)
            cp["tau"] = relaxation_tau(T[:, i], y[:, i], dates, m, cp)
            res.append(cp)
        if any(r is None for r in res):
            out.append(dict(catchment=i, heat=False, cold=False, T3=False, T6=False)); continue
        a, b = res
        heat = a["b_c"] > 0 and b["b_c"] > 0 and abs(a["T_c"] - b["T_c"]) <= 3.0
        cold = a["b_h"] > 0 and b["b_h"] > 0 and abs(a["T_h"] - b["T_h"]) <= 3.0
        t3 = max(a["tau"], b["tau"]) <= 2 * min(a["tau"], b["tau"])
        out.append(dict(catchment=i, heat=bool(heat), cold=bool(cold), T3=bool(t3), T6=bool(heat and cold)))
    return pd.DataFrame(out)


def exclusions(val: pd.DataFrame, const: pd.DataFrame, sites: list[str]) -> pd.DataFrame:
    rows = []
    for _, r in val.iterrows():
        i = int(r["catchment"])
        band = const.loc[i, "T_c"] - const.loc[i, "T_h"] - 2 * MILD
        bad = []
        if not (r["heat"] or r["cold"]):
            bad += ["T7", "T8"]
        if not r["T3"]:
            bad.append("T3")
        if not (r["T6"] and band >= 1.0):
            bad.append("T6")
        rows += [dict(catchment=i, basin=sites[i], family=f) for f in bad]
    return pd.DataFrame(rows, columns=["catchment", "basin", "family"])


# --------------------------------------------------------------------------------------------------
# Placements
# --------------------------------------------------------------------------------------------------
def placements(kind: str, T: np.ndarray, dates: pd.DatetimeIndex, const: pd.DataFrame, train: np.ndarray,
               seq: int, valid_regimes: pd.DataFrame | None = None, n_place: int = N_PLACE, seed: int = 0):
    rng = np.random.default_rng(seed + {"heat": 0, "cold": 1, "mild": 2}[kind])
    n = len(dates)
    cum_tr = np.concatenate([np.zeros((1, train.shape[1])), np.cumsum(train, 0)])
    out = []
    for i in range(T.shape[1]):
        c = const.loc[i]
        if not train[:, i].any() or not np.isfinite(c["T_h"]):
            out.append(np.array([], int)); continue
        if valid_regimes is not None:
            v = valid_regimes.set_index("catchment").loc[i]
            if (kind == "heat" and not v["heat"]) or (kind == "cold" and not v["cold"]) or (kind == "mild" and not v["T6"]):
                out.append(np.array([], int)); continue
        t = np.arange(seq - 1, n - L)
        t = t[(cum_tr[t + L, i] - cum_tr[t, i]) == L]
        m72 = pd.Series(T[:, i]).rolling(SPELL).mean().shift(-(SPELL - 1)).values
        if kind == "heat":
            t = t[m72[t] >= c["T_c"] + 2.0]
        elif kind == "cold":
            t = t[m72[t] <= c["T_h"] - 2.0]
        else:
            lo, hi = c["T_h"] + MILD, c["T_c"] - MILD
            m24 = pd.Series(T[:, i]).rolling(24).mean()            # trailing 24-hour means
            span = 2 * SPELL                                       # means ending 48 h before to 24 h after
            mn = m24.rolling(span).min().shift(-(span - 1)).values
            mx = m24.rolling(span).max().shift(-(span - 1)).values
            t = t[t >= 2 * SPELL]
            t = t[(mn[t - 48] >= lo) & (mx[t - 48] <= hi)]
        if len(t) == 0:
            out.append(t.astype(int)); continue
        month = dates.month.values[t]
        groups = [rng.permutation(t[month == mth]) for mth in range(1, 13)]
        groups = [g for g in groups if len(g)]
        chosen, k = [], 0
        while len(chosen) < min(n_place, len(t)):
            g = groups[k % len(groups)]
            j = k // len(groups)
            if j < len(g):
                chosen.append(g[j])
            k += 1
            if k > 12 * n_place * 50:
                break
        out.append(np.sort(np.array(chosen, int)))
    return out


# --------------------------------------------------------------------------------------------------
# Battery
# --------------------------------------------------------------------------------------------------
def battery(model, inputs: dict, const: pd.DataFrame, pl: dict, ch: ist.Channels) -> pd.DataFrame:
    rows = []
    names = ch.names

    def shift(delta, hours=SPELL):
        def f(X, w, c):
            for k in ch.temp:
                X[k][w:w + hours] += delta
        return f

    def hmask(cat):
        return np.arange(L)[:, None] < const["H"].values[cat][None, :]

    for kind, sign in (("heat", 1.0), ("cold", -1.0)):
        cat, t0 = ist._flatten(pl.get(kind, []))
        if len(cat) == 0:
            continue
        b, p3 = ist.paired_runs(model, inputs, cat, t0, L, shift(sign * SIZES[0]), names)
        _, p6 = ist.paired_runs(model, inputs, cat, t0, L, shift(sign * SIZES[1]), names)
        hm = hmask(cat)
        B = np.maximum((b * hm).sum(0), 1e-9)
        r3, r6 = (p3 - b) * hm, (p6 - b) * hm
        t7 = -r3.sum(0) / B
        t8 = (r3.sum(0) - r6.sum(0)) / B
        a6 = np.abs(p6 - b)
        mx = np.maximum(a6.max(0), 1e-12)
        tau = const["tau"].values[cat]
        dec = np.empty(len(cat))
        for k in range(len(cat)):
            gap = min(4 * tau[k], L - 24 - SPELL)
            s0 = int(SPELL + gap)
            dec[k] = a6[s0:s0 + 24, k].mean() / mx[k] / np.exp(-gap / tau[k])
        after = a6[SPELL:]
        regrow = np.max(after - np.minimum.accumulate(after, axis=0), axis=0) / mx
        for k in range(len(cat)):
            rows += [(cat[k], t0[k], f"T7_{kind}", "3C", t7[k]), (cat[k], t0[k], f"T8_{kind}", "6v3C", t8[k]),
                     (cat[k], t0[k], "T3_decay", kind, dec[k]), (cat[k], t0[k], "T3_regrow", kind, regrow[k])]
    cat, t0 = ist._flatten(pl.get("mild", []))
    if len(cat):
        b, pu = ist.paired_runs(model, inputs, cat, t0, L, shift(MILD), names)
        _, pd_ = ist.paired_runs(model, inputs, cat, t0, L, shift(-MILD), names)
        hm = hmask(cat)
        B = np.maximum((b * hm).sum(0), 1e-9)
        rise = np.maximum(((pu - b) * hm).sum(0), ((pd_ - b) * hm).sum(0)) / B
        rows += [(cat[k], t0[k], "T6", "+-2C", rise[k]) for k in range(len(cat))]
    return pd.DataFrame(rows, columns=["catchment", "t0", "test", "size", "value"])


def violations(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["threshold"] = out["test"].map(TOL).values
    out["violation"] = np.maximum(0.0, out["value"].values - out["threshold"].values)
    out["family"] = out["test"].map(FAMILY)
    return out


def family_means(v: pd.DataFrame, by=("run", "basin"), exclude: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean violation per family (columns T3, T6, T7, T8) per `by`, excluded (basin, family) pairs left out."""
    if exclude is not None and len(exclude):
        bad = set(zip(exclude["basin"].astype(str), exclude["family"]))
        v = v[[(b, f) not in bad for b, f in zip(v["basin"].astype(str), v["family"])]]
    return v.pivot_table(index=list(by), columns="family", values="violation", aggfunc="mean").reset_index()


def informative(tables: dict, first: list[str]) -> dict:
    """{family: share of the first models that violate it} and the families kept."""
    share = {}
    use = [r for r in first if r in tables][:FIRST_MODELS]
    for fam in ("T3", "T6", "T7", "T8"):
        hits = 0
        for r in use:
            v = tables[r]
            v = v[v["family"] == fam]
            if len(v) and ((v.groupby(["catchment", "t0"])["violation"].max() > 0).mean() >= MODEL_SHARE):
                hits += 1
        share[fam] = hits / max(len(use), 1)
    return dict(share=share, kept=[f for f, s in share.items() if s >= MODELS_SHARE], models=use)
