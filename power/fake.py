"""Stand-in raw files for the electricity dry run, in the formats power/ reads (PUDL tables as CSV, the Census
centres of population, monthly ERA5-style netCDF). The numbers are made up; only the formats are real.

Temperature: a 1-degree grid over 30-45 N, 110-80 W with a seasonal cycle, a daily cycle, a south-north
gradient and AR(1) weather noise. Demand per authority: level x trend x (1 + heating and cooling terms of a
24-hour exponentially smoothed temperature, around set balance points) x daily and weekly cycles, plus
noise; a few hours are flagged as PUDL would.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AUTH = [("AAA", 1001, "48"), ("BBB", 1002, "06"), ("CCC", 1003, "36"), ("DDD", 1004, "13"), ("EEE", 1005, "27"),
        ("FFF", 1006, "04")]


def write(raw: Path, start="2016-01-01", end="2021-12-31 23:00", seed: int = 0) -> dict:
    import xarray as xr
    rng = np.random.default_rng(seed)
    raw = Path(raw)
    (raw / "era5").mkdir(parents=True, exist_ok=True)
    hours = pd.date_range(start, end, freq="h")
    lat = np.arange(45.0, 29.99, -1.0)
    lon = np.arange(-110.0, -79.99, 1.0)
    doy, hod = hours.dayofyear.values, hours.hour.values
    noise = np.zeros(len(hours))
    e = rng.normal(0, 1.0, len(hours))
    for t in range(1, len(hours)):
        noise[t] = 0.995 * noise[t - 1] + 0.3 * e[t]
    base = 12 - 12 * np.cos(2 * np.pi * (doy - 15) / 365.25) + 4 * np.sin(2 * np.pi * (hod - 9) / 24) + noise
    grid = (base[:, None, None] + 0.8 * (40 - lat)[None, :, None] + 0.05 * (lon + 95)[None, None, :]
            + rng.normal(0, 0.3, (len(hours), len(lat), len(lon))))
    for m, idx in pd.Series(np.arange(len(hours)), index=hours).groupby([hours.year, hours.month]):
        ds = xr.Dataset({"t2m": (("valid_time", "latitude", "longitude"), (grid[idx.values] + 273.15).astype(np.float32))},
                        coords={"valid_time": hours[idx.values], "latitude": lat, "longitude": lon})
        ds.to_netcdf(raw / "era5" / f"t2m_{m[0]}_{m[1]:02d}.nc")
    # counties: 4 per authority, centres spread over the grid
    rows, terr = [], []
    for k, (code, ba_id, st) in enumerate(AUTH):
        for j in range(4):
            fips_c = f"{k * 10 + j + 1:03d}"
            rows.append(dict(STATEFP=st, COUNTYFP=fips_c, COUNAME=f"County {k}{j}", STNAME="State",
                             POPULATION=int(rng.integers(50_000, 2_000_000)),
                             LATITUDE=31 + 2.4 * k + rng.uniform(-0.5, 0.5), LONGITUDE=-108 + 5 * k + rng.uniform(-1, 1)))
            for y in (2019, 2020, 2021):
                terr.append(dict(balancing_authority_id_eia=ba_id, report_date=f"{y}-01-01", county_id_fips=st + fips_c))
    pd.DataFrame(rows).to_csv(raw / "CenPop2020_Mean_CO.txt", index=False)
    pd.DataFrame(terr).to_csv(raw / "out_eia861__yearly_balancing_authority_service_territory.csv", index=False)
    pd.DataFrame([dict(report_date=f"{y}-01-01", balancing_authority_id_eia=b, balancing_authority_code_eia=c)
                  for c, b, _ in AUTH for y in (2019, 2020, 2021)]).to_csv(raw / "core_eia861__yearly_balancing_authority.csv", index=False)
    # demand from each authority's population-weighted temperature
    cty = pd.DataFrame(rows)
    out = []
    t_years = np.asarray((hours - hours[0]) / pd.Timedelta(days=365.25), float)
    for k, (code, ba_id, st) in enumerate(AUTH):
        c = cty.iloc[4 * k:4 * k + 4]
        ii = [int(np.argmin(np.abs(lat - v))) for v in c["LATITUDE"]]
        jj = [int(np.argmin(np.abs(lon - v))) for v in c["LONGITUDE"]]
        w = c["POPULATION"].values / c["POPULATION"].sum()
        T = sum(w[q] * grid[:, ii[q], jj[q]] for q in range(4))
        Ts = pd.Series(T).ewm(halflife=24).mean().values
        th, tc = 12 + rng.uniform(-2, 2), 20 + rng.uniform(-2, 2)
        shape = 1 + 0.025 * np.maximum(0, th - Ts) + 0.035 * np.maximum(0, Ts - tc)
        cyc = (1 + 0.12 * np.sin(2 * np.pi * (hod - 11) / 24)) * np.where(hours.dayofweek.values >= 5, 0.93, 1.0)
        level = float(rng.uniform(2_000, 30_000))
        D = level * (1 + 0.01 * t_years) * shape * cyc * (1 + rng.normal(0, 0.02, len(hours)))
        flag = np.where(rng.random(len(hours)) < 0.003, "MISSING_VALUE", "")
        out.append(pd.DataFrame({"datetime_utc": hours, "balancing_authority_code_eia": code, "demand_reported_mwh": D,
                                 "demand_imputed_pudl_mwh_imputation_code": flag}))
    d = pd.concat(out)
    d["demand_imputed_pudl_mwh_imputation_code"] = d["demand_imputed_pudl_mwh_imputation_code"].replace("", np.nan)
    d.to_csv(raw / "out_eia930__hourly_operations.csv", index=False)
    return dict(authorities=len(AUTH), hours=len(hours))
