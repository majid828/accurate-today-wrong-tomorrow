"""EIA-930 hourly demand and population-weighted temperature as one hourly record per balancing authority.

    python -m power.data --raw ~/power_raw --out ~/power_raw/power_hourly.npz

Period: 1 Jan 2016 00:00 to 31 Dec 2025 23:00 UTC (the first half-year of EIA-930, 2015, is left out: many
authorities started reporting late), cut to the data at hand.
Demand: PUDL's out_eia930__hourly_operations, demand_reported_mwh. Hours that PUDL's screening flags
(a non-empty demand_imputed_pudl_mwh_imputation_code: missing, non-positive, outlying, stuck values ...) are
missing, never imputed. Two more exclusions, fixed here (plan, Phase 5: measured load is not demand there):
  - outage-like drops: runs of at least 6 hours below 70% of the median of the same hour of day over the
    surrounding 28 days, and the 24 hours on either side;
  - the documented load-shedding and grid emergencies in EVENTS (padded windows).
Authorities kept: median demand at least 500 MWh, at least 85% of hours with demand after the exclusions,
and counties in EIA-861 (for the temperature).
Inputs (channels): temperature (deg C), local hour of day and day of week (sin, cos), US federal holiday
(0/1) and day of year (sin, cos); local clock time is that of the time zone of the authority's main state.
Static attributes, from inputs only (so that held-out authorities need no demand): mean and SD of
temperature, latitude and longitude of the population centre, log10 population.
The target is set per split (power/splits.py): demand over a log-linear trend fitted on that split's
training days, so that slow growth is not learned as a temperature effect.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

START, END = "2016-01-01 00:00", "2025-12-31 23:00"
MIN_MEDIAN_MWH, MIN_VALID_SHARE = 500.0, 0.85
DROP_RATIO, DROP_HOURS, DROP_PAD = 0.70, 6, 24
CHANNELS = ["temp", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "holiday", "doy_sin", "doy_cos"]
STATICS = ["temp_mean", "temp_sd", "lat", "lon", "log10_population"]
# Documented load shedding and grid emergencies (UTC windows padded by about a day on each side). Sources:
# FERC-NERC-Regional Entity staff reports on the February 2021 cold weather outages (Texas and the
# south-central US, 2021) and on Winter Storm Elliott (2023); CAISO, CPUC and CEC root cause analysis of the
# August 2020 rotating outages (2021).
EVENTS = [
    ("ERCO", "2021-02-13", "2021-02-21", "Winter Storm Uri, firm load shed"),
    ("SWPP", "2021-02-14", "2021-02-18", "February 2021 cold weather event, load shed"),
    ("MISO", "2021-02-14", "2021-02-18", "February 2021 cold weather event, load shed in MISO South"),
    ("CISO", "2020-08-13", "2020-08-17", "August 2020 heat wave, rotating outages"),
    ("TVA", "2022-12-22", "2022-12-26", "Winter Storm Elliott, rolling blackouts"),
    ("DUK", "2022-12-22", "2022-12-26", "Winter Storm Elliott, rolling blackouts"),
    ("CPLE", "2022-12-22", "2022-12-26", "Winter Storm Elliott, rolling blackouts"),
]
TZ = {"01": "America/Chicago", "04": "America/Phoenix", "05": "America/Chicago", "06": "America/Los_Angeles",
      "08": "America/Denver", "09": "America/New_York", "10": "America/New_York", "11": "America/New_York",
      "12": "America/New_York", "13": "America/New_York", "16": "America/Boise", "17": "America/Chicago",
      "18": "America/Indiana/Indianapolis", "19": "America/Chicago", "20": "America/Chicago",
      "21": "America/New_York", "22": "America/Chicago", "23": "America/New_York", "24": "America/New_York",
      "25": "America/New_York", "26": "America/Detroit", "27": "America/Chicago", "28": "America/Chicago",
      "29": "America/Chicago", "30": "America/Denver", "31": "America/Chicago", "32": "America/Los_Angeles",
      "33": "America/New_York", "34": "America/New_York", "35": "America/Denver", "36": "America/New_York",
      "37": "America/New_York", "38": "America/Chicago", "39": "America/New_York", "40": "America/Chicago",
      "41": "America/Los_Angeles", "42": "America/New_York", "44": "America/New_York", "45": "America/New_York",
      "46": "America/Chicago", "47": "America/Chicago", "48": "America/Chicago", "49": "America/Denver",
      "50": "America/New_York", "51": "America/New_York", "53": "America/Los_Angeles", "54": "America/New_York",
      "55": "America/Chicago", "56": "America/Denver"}


def demand_table(raw: Path, dates: pd.DatetimeIndex) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(codes, demand (T, S) with PUDL-flagged hours missing, flagged (T, S))."""
    from power.temperature import read_table
    d = read_table(raw, "out_eia930__hourly_operations")
    d = d[["datetime_utc", "balancing_authority_code_eia", "demand_reported_mwh", "demand_imputed_pudl_mwh_imputation_code"]]
    d["datetime_utc"] = pd.to_datetime(d["datetime_utc"], utc=True).dt.tz_localize(None)
    d = d[(d["datetime_utc"] >= dates[0]) & (d["datetime_utc"] <= dates[-1])]
    flag = d["demand_imputed_pudl_mwh_imputation_code"].notna() & (d["demand_imputed_pudl_mwh_imputation_code"].astype(str) != "")
    d = d.assign(dem=np.where(flag, np.nan, d["demand_reported_mwh"]), flag=flag)
    codes = sorted(d["balancing_authority_code_eia"].dropna().unique())
    piv = d.pivot_table(index="datetime_utc", columns="balancing_authority_code_eia", values="dem", aggfunc="mean")
    fl = d.pivot_table(index="datetime_utc", columns="balancing_authority_code_eia", values="flag", aggfunc="max")
    piv = piv.reindex(index=dates, columns=codes)
    fl = fl.reindex(index=dates, columns=codes).fillna(True).astype(bool)
    return codes, piv.values.astype(np.float32), fl.values


def outage_drops(D: np.ndarray) -> np.ndarray:
    """(T, S) True on outage-like drops: runs >= DROP_HOURS below DROP_RATIO x the median of the same hour
    of day over the surrounding 28 days, padded by DROP_PAD hours."""
    T, S = D.shape
    out = np.zeros_like(D, bool)
    for s in range(S):
        x = pd.Series(D[:, s])
        ref = np.full(T, np.nan)
        for h in range(24):
            idx = np.arange(h, T, 24)
            ref[idx] = x.iloc[idx].rolling(29, center=True, min_periods=10).median().values
        low = (x.values < DROP_RATIO * ref) & np.isfinite(ref)
        run, start = 0, 0
        for t in range(T + 1):
            if t < T and low[t]:
                if run == 0:
                    start = t
                run += 1
            else:
                if run >= DROP_HOURS:
                    out[max(0, start - DROP_PAD):min(T, t + DROP_PAD), s] = True
                run = 0
    return out


def event_mask(codes: list[str], dates: pd.DatetimeIndex) -> np.ndarray:
    m = np.zeros((len(dates), len(codes)), bool)
    for code, a, b, _ in EVENTS:
        if code in codes:
            m[(dates >= pd.Timestamp(a)) & (dates < pd.Timestamp(b) + pd.Timedelta(days=1)), codes.index(code)] = True
    return m


def calendar(dates_utc: pd.DatetimeIndex, tz: str) -> np.ndarray:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    loc = dates_utc.tz_localize("UTC").tz_convert(tz)
    hod, dow, doy = loc.hour.values, loc.dayofweek.values, loc.dayofyear.values
    hol = USFederalHolidayCalendar().holidays(loc.min().tz_localize(None) - pd.Timedelta(days=2),
                                             loc.max().tz_localize(None) + pd.Timedelta(days=2))
    is_hol = np.isin(loc.tz_localize(None).normalize().values, hol.values).astype(np.float32)
    tau = 2 * np.pi
    return np.stack([np.sin(tau * hod / 24), np.cos(tau * hod / 24), np.sin(tau * dow / 7), np.cos(tau * dow / 7),
                     is_hol, np.sin(tau * doy / 365.25), np.cos(tau * doy / 365.25)], -1).astype(np.float32)


def build(raw: Path, out: Path, temperature: Path | None = None) -> dict:
    temperature = temperature or Path(raw) / "temperature.npz"
    tz_ = np.load(temperature, allow_pickle=False)
    t_dates = pd.DatetimeIndex(tz_["dates"].astype("datetime64[h]"))
    start, end = max(pd.Timestamp(START), t_dates[0]), min(pd.Timestamp(END), t_dates[-1])
    dates = pd.date_range(start, end, freq="h")
    codes, D, flagged = demand_table(raw, dates)
    t_codes = list(tz_["codes"])
    keep_t = [c for c in codes if c in t_codes]
    D = D[:, [codes.index(c) for c in keep_t]]
    flagged = flagged[:, [codes.index(c) for c in keep_t]]
    codes = keep_t
    drops = outage_drops(D)
    events = event_mask(codes, dates)
    D = np.where(drops | events, np.nan, D)
    med = np.nanmedian(D, 0)
    share = np.isfinite(D).mean(0)
    sel = [i for i in range(len(codes)) if med[i] >= MIN_MEDIAN_MWH and share[i] >= MIN_VALID_SHARE]
    codes = [codes[i] for i in sel]
    D, drops, events, flagged = D[:, sel], drops[:, sel], events[:, sel], flagged[:, sel]
    ti = [t_codes.index(c) for c in codes]
    Tt = pd.DataFrame(tz_["T"][:, ti], index=t_dates).reindex(dates).interpolate(limit=3).values.astype(np.float32)
    X = np.zeros((len(dates), len(codes), len(CHANNELS)), np.float32)
    X[..., 0] = Tt
    for j, i in enumerate(ti):
        X[:, j, 1:] = calendar(dates, TZ.get(str(tz_["state_fips"][i]).zfill(2), "America/Chicago"))
    A = np.stack([np.nanmean(Tt, 0), np.nanstd(Tt, 0), tz_["lat"][ti], tz_["lon"][ti],
                  np.log10(tz_["population"][ti])], 1).astype(np.float32)
    np.savez_compressed(out, dates=dates.values.astype("datetime64[h]").astype(str), codes=np.array(codes), X=X,
                        demand=D.astype(np.float32), A=A, channels=np.array(CHANNELS), statics=np.array(STATICS),
                        flagged=flagged, drops=drops, events=events)
    info = dict(authorities=len(codes), hours=len(dates), first=str(dates[0]), last=str(dates[-1]),
                flagged_share=float(flagged.mean()), drop_share=float(drops.mean()), event_hours=int(events.sum()),
                dropped_authorities=sorted(set(keep_t) - set(codes)))
    Path(str(out) + ".json").write_text(json.dumps(info, indent=2))
    return info


def load(path: Path):
    """The raw hourly record (target = demand, no split yet) as a zoo Record."""
    from zoo.data import Record
    z = np.load(path, allow_pickle=False)
    dates = pd.DatetimeIndex(z["dates"].astype("datetime64[h]"))
    rec = Record(list(z["codes"]), dates, list(z["channels"]), z["X"], z["demand"], z["A"], list(z["statics"]), {})
    rec.extra["demand"] = z["demand"]
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--temperature", type=Path)
    a = ap.parse_args()
    print(json.dumps(build(a.raw, a.out, a.temperature), indent=2))
