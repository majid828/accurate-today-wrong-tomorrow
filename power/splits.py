"""The two electricity-demand shifts of Phase 5, as per-authority hour masks, and the per-split target.

  extreme_seasons   primary. Per authority, the summer (June-August) with the most cooling degree-days and
                    the winter (December-February, named by its January) with the most heating degree-days
                    (base 18 C, daily mean population-weighted temperature) are the test seasons; only
                    complete seasons with demand on at least 90% of hours qualify. The other hours form the
                    training pool.
  held_out_regions  secondary (never cut). Authorities are ranked by mean temperature over the record
                    (inputs only); the coldest and the warmest fifth (rounded) are tested on every hour, the
                    others train.
Validation: within the training pool, every 4th calendar year in time order (the 4th, 8th, ...) validates,
as for CAMELS-US. Masks mark hours; input windows may reach into other hours, targets never do.

Target: demand over a baseline, so that slow growth is not learned as a temperature effect. Training
authorities: a log-linear trend in time fitted by least squares to the log of daily mean demand on the
split's training days (days with demand on at least 20 hours). Held-out authorities (no training days):
their mean demand over the record, a level the operator knows; the test is of the response's shape.
The baseline is kept in rec.extra["baseline"] (MWh), the demand in rec.extra["demand"].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("extreme_seasons", "held_out_regions")
BASE_C = 18.0


def season_of(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """('summer' | 'winter' | '', season year) per hour; December belongs to the next year's winter."""
    m, y = dates.month.values, dates.year.values
    kind = np.where(np.isin(m, [6, 7, 8]), "summer", np.where(np.isin(m, [12, 1, 2]), "winter", ""))
    year = np.where(m == 12, y + 1, y)
    return kind, year


def extreme_seasons(rec) -> dict:
    """{'summer': {code: year}, 'winter': {code: year}} of the test seasons."""
    kind, sy = season_of(rec.dates)
    T = rec.X[..., rec.channels.index("temp")]
    out = {"summer": {}, "winter": {}}
    day = rec.dates.normalize()
    for i, code in enumerate(rec.sites):
        df = pd.DataFrame({"T": T[:, i], "ok": np.isfinite(rec.extra["demand"][:, i]), "kind": kind, "sy": sy, "day": day})
        df = df[df["kind"] != ""]
        g = df.groupby(["kind", "sy"])
        hours = g.size()
        ok = g["ok"].mean()
        for k in ("summer", "winter"):
            full = 92 * 24 if k == "summer" else 90 * 24
            cand = [y for (kk, y) in hours.index if kk == k and hours[(kk, y)] >= full - 24 and ok[(kk, y)] >= 0.9]
            if not cand:
                continue
            dd = df[(df["kind"] == k) & df["sy"].isin(cand)].groupby(["sy", "day"])["T"].mean().reset_index()
            deg = np.maximum(0.0, dd["T"] - BASE_C) if k == "summer" else np.maximum(0.0, BASE_C - dd["T"])
            tot = dd.assign(deg=deg).groupby("sy")["deg"].sum()
            out[k][code] = int(tot.idxmax())
    return out


def _pool(years, pool, i, tr, va):
    """Every 4th calendar year of the pool (time order) validates; the rest of the pool trains."""
    val_years = sorted(set(years[pool]))[3::4]
    tr[:, i] = pool & ~np.isin(years, val_years)
    va[:, i] = pool & np.isin(years, val_years)


def masks(rec, split: str) -> tuple[dict, dict]:
    T, S = rec.y.shape
    years = rec.dates.year.values
    out = {k: np.zeros((T, S), bool) for k in ("train", "valid", "test", "test_summer", "test_winter")}
    info = {}
    kind, sy = season_of(rec.dates)
    if split == "extreme_seasons":
        ex = extreme_seasons(rec)
        info = ex
        for i, code in enumerate(rec.sites):
            su = (kind == "summer") & (sy == ex["summer"].get(code, -1))
            wi = (kind == "winter") & (sy == ex["winter"].get(code, -1))
            out["test_summer"][:, i], out["test_winter"][:, i] = su, wi
            out["test"][:, i] = su | wi
            _pool(years, ~(su | wi), i, out["train"], out["valid"])
    elif split == "held_out_regions":
        mt = np.nanmean(rec.X[..., rec.channels.index("temp")], 0)
        order = np.argsort(mt, kind="stable")
        k = int(round(0.2 * S))
        test = set(order[:k].tolist()) | set(order[S - k:].tolist())
        info = {"test": sorted(rec.sites[i] for i in test), "mean_temp": dict(zip(rec.sites, map(float, mt)))}
        for i in range(S):
            if i in test:
                out["test"][:, i] = True
            else:
                _pool(years, np.ones(T, bool), i, out["train"], out["valid"])
    else:
        raise ValueError(split)
    return out, info


def baseline(rec, train: np.ndarray) -> np.ndarray:
    """(T, S) MWh: the log-linear trend on training days, or the record mean where there are none."""
    D = rec.extra["demand"]
    T, S = D.shape
    t_years = (rec.dates - rec.dates[0]) / pd.Timedelta(days=365.25)
    t_years = np.asarray(t_years, float)
    day = rec.dates.normalize()
    out = np.empty((T, S), np.float32)
    for i in range(S):
        df = pd.DataFrame({"D": np.where(train[:, i], D[:, i], np.nan), "t": t_years, "day": day})
        g = df.groupby("day")
        daily = g["D"].mean()[g["D"].count() >= 20]
        if len(daily) >= 60:
            td = df.groupby("day")["t"].mean().loc[daily.index].values
            b, a = np.polyfit(td, np.log(daily.values), 1)
            out[:, i] = np.exp(a + b * t_years)
        else:
            out[:, i] = np.nanmean(D[:, i])
    return out


def apply(rec, split: str):
    """The record with the split's masks set and the target = demand / baseline."""
    m, info = masks(rec, split)
    for k, v in m.items():
        if v.any():
            rec.set_mask(k, v)
    base = baseline(rec, m["train"])
    rec.extra["baseline"] = base
    rec.y = (rec.extra["demand"] / base).astype(np.float32)
    rec.extra["split_info"] = info
    return rec
