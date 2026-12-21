"""Multi-site records for the zoo trainer, and their normalisation.

A Record holds, for S sites on a regular time axis (days or hours):
    X  (T, S, C)  dynamic inputs, raw units, channels in `channels`
    y  (T, S)     target, raw units (NaN where missing)
    A  (S, n)     static attributes, raw units, in `attr_names` (or None)
and the index ranges of the training, validation and test periods. Loaders exist for NeuralHydrology's
generic layout (the synthetic catchments); CAMELS-US and EIA-930 loaders live with their pipelines and
return the same Record.

Normalisation follows NeuralHydrology, so that results are comparable with the Gate 1 LSTMs: dynamic
inputs and target are centred and scaled by their mean and SD over all sites and training steps (ddof 0);
attributes by their mean and SD over sites (ddof 1); the NSE loss weights each site by
1 / (SD of its raw training target + 0.1)^2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Record:
    sites: list
    dates: pd.DatetimeIndex
    channels: list
    X: np.ndarray
    y: np.ndarray
    A: np.ndarray | None = None
    attr_names: list = field(default_factory=list)
    periods: dict = field(default_factory=dict)      # name -> (start index, end index exclusive)
    extra: dict = field(default_factory=dict)        # e.g. the noise-free truth of synthetic data
    masks: dict = field(default_factory=dict)        # name -> (T, S) bool: per-site steps of a period

    def rows(self, period: str) -> np.ndarray:
        s, e = self.periods[period]
        return np.arange(s, e)

    def mask(self, period: str) -> np.ndarray:
        """(T, S) steps of the period at each site: a per-site mask if the record has one (split-sample
        and extremes splits), otherwise the period's rows at every site."""
        if period in self.masks:
            return self.masks[period]
        m = np.zeros(self.y.shape, bool)
        s, e = self.periods[period]
        m[s:e] = True
        return m

    def obs(self, period: str) -> np.ndarray:
        """Observed target over the period's bounding rows, NaN outside the period's mask."""
        s, e = self.periods[period]
        return np.where(self.mask(period)[s:e], self.y[s:e], np.nan)

    def set_mask(self, period: str, m: np.ndarray):
        """Add a per-site mask; the period's bounding rows are those of its first and last True step."""
        r = np.where(m.any(1))[0]
        self.masks[period] = m
        self.periods[period] = (int(r[0]), int(r[-1]) + 1)

    def subset(self, sites: list) -> "Record":
        idx = [self.sites.index(s) for s in sites]
        return Record(list(sites), self.dates, self.channels, self.X[:, idx], self.y[:, idx],
                      None if self.A is None else self.A[idx], self.attr_names, dict(self.periods),
                      {k: v[:, idx] if isinstance(v, np.ndarray) and v.ndim == 2 else v for k, v in self.extra.items()},
                      {k: v[:, idx] for k, v in self.masks.items()})

    def with_inputs(self, X: np.ndarray) -> "Record":
        """The same record with other dynamic inputs (a shifted climate)."""
        return Record(self.sites, self.dates, self.channels, X, self.y, self.A, self.attr_names, dict(self.periods),
                      dict(self.extra), dict(self.masks))


def period_index(dates: pd.DatetimeIndex, start: str, end: str) -> tuple[int, int]:
    m = np.where((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end) + pd.Timedelta(hours=23)))[0]
    return int(m[0]), int(m[-1]) + 1


def from_generic(ds_dir: Path, sites: list[str], dynamic: list[str], target: str, static: list[str] | None,
                 periods: dict) -> Record:
    """NeuralHydrology's generic layout: time_series/<site>.nc and attributes/attributes.csv. periods maps
    a name to (first date, last date). Static attributes are kept in alphabetical order, as
    NeuralHydrology feeds them."""
    import xarray as xr
    ds_dir = Path(ds_dir)
    Xs, ys, extra, dates = [], [], [], None
    for s in sites:
        with xr.open_dataset(ds_dir / "time_series" / f"{s}.nc") as d:
            Xs.append(np.stack([d[v].values.astype(np.float32) for v in dynamic], -1))
            ys.append(d[target].values.astype(np.float32))
            extra.append(d["qtrue"].values.astype(np.float32) if "qtrue" in d else None)
            dates = pd.DatetimeIndex(d["date"].values) if dates is None else dates
    A, names = None, []
    if static:
        names = sorted(static)
        att = pd.read_csv(ds_dir / "attributes" / "attributes.csv", dtype={"gauge_id": str}).set_index("gauge_id")
        A = att.loc[sites, names].values.astype(np.float32)
    rec = Record(list(sites), dates, list(dynamic), np.stack(Xs, 1), np.stack(ys, 1), A, names,
                 {k: period_index(dates, *v) for k, v in periods.items()})
    if all(e is not None for e in extra):
        rec.extra["truth"] = np.stack(extra, 1)
    return rec


@dataclass
class Scaler:
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float
    a_mean: np.ndarray | None
    a_std: np.ndarray | None
    site_std: np.ndarray            # raw SD of each site's training target (NSE-loss weights)

    @classmethod
    def fit(cls, rec: Record, period: str = "train") -> "Scaler":
        m = rec.mask(period)                                          # (T, S)
        X = rec.X[m]                                                  # (n, C) over every site's own steps
        x_std = np.nanstd(X, axis=0)
        x_std[x_std == 0] = 1.0
        y = np.where(m, rec.y, np.nan)
        a_mean = a_std = None
        if rec.A is not None:
            A = rec.A[m.any(0)]                                       # sites with training steps only
            a_mean = A.mean(0)
            a_std = A.std(0, ddof=1) if len(A) > 1 else np.ones(rec.A.shape[1], np.float32)
            a_std[~np.isfinite(a_std) | (a_std == 0)] = 1.0
        return cls(np.nanmean(X, axis=0).astype(np.float32), x_std.astype(np.float32),
                   float(np.nanmean(y)), float(np.nanstd(y)) or 1.0,
                   None if a_mean is None else a_mean.astype(np.float32),
                   None if a_std is None else a_std.astype(np.float32), np.nanstd(y, axis=0).astype(np.float32))

    def x(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.x_mean) / self.x_std).astype(np.float32)

    def a(self, A: np.ndarray | None) -> np.ndarray | None:
        return None if A is None or self.a_mean is None else ((A - self.a_mean) / self.a_std).astype(np.float32)

    def y_to(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.y_mean) / self.y_std).astype(np.float32)

    def y_from(self, z: np.ndarray) -> np.ndarray:
        return z * self.y_std + self.y_mean

    def save(self, path: Path):
        np.savez(path, **{k: (np.array(v) if v is not None else np.array([])) for k, v in self.__dict__.items()})

    @classmethod
    def load(cls, path: Path) -> "Scaler":
        z = np.load(path)
        get = lambda k: (z[k] if z[k].size else None)
        return cls(z["x_mean"], z["x_std"], float(z["y_mean"]), float(z["y_std"]), get("a_mean"), get("a_std"),
                   z["site_std"])


def valid_ends(rec: Record, period: str, seq: int, need_target: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(site, t) of every window of length seq that ends on a step of the period (the site's own steps if
    the period has a per-site mask), lies inside the record, has no missing input and (if need_target)
    has an observed target on its last step."""
    s, e = rec.periods[period]
    bad = np.isnan(rec.X).any(-1)                                  # (T, S)
    cum = np.concatenate([np.zeros((1, bad.shape[1])), np.cumsum(bad, 0)])
    t = np.arange(max(s, seq - 1), e)
    n_bad = cum[t + 1] - cum[t + 1 - seq]                          # (len t, S) missing inputs in the window
    ok = (n_bad == 0) & rec.mask(period)[t]
    if need_target:
        ok &= ~np.isnan(rec.y[t])
    ti, si = np.nonzero(ok)
    return si.astype(np.int64), t[ti].astype(np.int64)
