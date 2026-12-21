"""The four CAMELS-US out-of-distribution splits, as per-site masks of a Record (water years 1981-2014).

  dsst        differential split-sample (Klemes 1986), a zoo split. Per basin, each water year gets the
              score z(mean temperature) - z(precipitation) (z within the basin). The 17 lowest (coolest and
              wettest) form the training pool, the 10 highest (warmest and driest) the test years; the 7
              in between are not used.
  humid_arid  train on humid basins (CAMELS aridity PET/P < 1), test on arid basins (aridity >= 1); training
              water years 1981-2005 at humid basins, test water years 1981-2014 at arid basins.
  extremes    per basin, years with a day above the basin's 99th-percentile flow (whole record) are test
              years; the others form the training pool.
  prepost     a zoo split: training pool water years 1981-1999, test water years 2006-2014.

Validation: within the training pool, every 4th year in time order (the 4th, 8th, ...) is a validation
year; the rest are training years (humid_arid: validation water years 2002-2005 at humid basins).
Masks mark days; input windows may reach into unused years, targets never do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("dsst", "humid_arid", "extremes", "prepost")
ZOO_SPLITS = ("dsst", "prepost")


def water_years(dates: pd.DatetimeIndex) -> np.ndarray:
    return (dates.year + (dates.month >= 10)).values


def _pool_masks(wy: np.ndarray, pool: list[int], test: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pool = sorted(pool)
    val_years = pool[3::4]
    tr_years = [y for y in pool if y not in val_years]
    return np.isin(wy, tr_years), np.isin(wy, val_years), np.isin(wy, test)


def masks(rec, split: str, aridity: np.ndarray | None = None) -> dict:
    """{'train', 'valid', 'test'}: (T, S) bool masks for one split. aridity (S,) is needed for humid_arid."""
    wy = water_years(rec.dates)
    years = sorted(set(wy) - {wy[0] - 1})
    T, S = rec.y.shape
    out = {k: np.zeros((T, S), bool) for k in ("train", "valid", "test")}
    temp = rec.X[..., [rec.channels.index("tmax(C)"), rec.channels.index("tmin(C)")]].mean(-1)
    prcp = rec.X[..., rec.channels.index("prcp(mm/day)")]
    for i in range(S):
        if split == "dsst":
            df = pd.DataFrame({"T": temp[:, i], "P": prcp[:, i], "wy": wy}).groupby("wy").mean().loc[years]
            z = (df["T"] - df["T"].mean()) / df["T"].std() - (df["P"] - df["P"].mean()) / df["P"].std()
            order = list(z.sort_values(kind="stable").index)
            pool, test = order[:17], order[-10:]
        elif split == "prepost":
            pool, test = [y for y in years if y <= 1999], [y for y in years if y >= 2006]
        elif split == "extremes":
            q = rec.y[:, i]
            thr = np.nanquantile(q, 0.99)
            ev = sorted(set(wy[q > thr]))
            pool, test = [y for y in years if y not in ev], ev
        elif split == "humid_arid":
            if aridity is None:
                raise ValueError("humid_arid needs the basins' aridity")
            if aridity[i] < 1.0:
                tr = [y for y in years if y <= 2001]
                va = [y for y in years if 2002 <= y <= 2005]
                out["train"][:, i], out["valid"][:, i] = np.isin(wy, tr), np.isin(wy, va)
            else:
                out["test"][:, i] = np.isin(wy, years)
            continue
        else:
            raise ValueError(split)
        out["train"][:, i], out["valid"][:, i], out["test"][:, i] = _pool_masks(wy, pool, test)
    return out


def apply(rec, split: str, aridity: np.ndarray | None = None):
    """The record with the split's masks set (periods become the masks' bounding rows)."""
    for k, m in masks(rec, split, aridity).items():
        rec.set_mask(k, m)
    return rec
