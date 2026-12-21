"""Population-weighted hourly temperature per balancing authority, from ERA5.

    python -m power.temperature --raw ~/power_raw --out ~/power_raw/temperature.npz [--year 2020]

Each authority's counties come from EIA-861 (PUDL's balancing-authority service territory table, report
year 2020, or the nearest year with data); each county is represented by its 2020 Census centre of
population and weighted by its 2020 population. A county listed under several authorities counts fully
for each (EIA-861 lists the counties an authority serves, not shares of them). The temperature of a county
is ERA5's 2 m temperature at the nearest 0.25-degree grid point to its centre of population; the
authority's temperature is the population-weighted mean over its counties, in deg C, hourly in UTC.
Also written: each authority's population, its population-weighted centre and its main state (the state
with most of its population), which sets its time zone for the calendar inputs (power/data.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_table(raw: Path, name: str) -> pd.DataFrame:
    """A PUDL table as Parquet, or as CSV (the stand-in data of the dry run)."""
    p = Path(raw) / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.read_csv(Path(raw) / f"{name}.csv", dtype={"county_id_fips": str, "state_id_fips": str})


def counties(raw: Path) -> pd.DataFrame:
    c = pd.read_csv(Path(raw) / "CenPop2020_Mean_CO.txt", dtype={"STATEFP": str, "COUNTYFP": str}, encoding="latin-1")
    c.columns = [x.strip().lstrip("\ufeff") for x in c.columns]
    c["fips"] = c["STATEFP"].str.zfill(2) + c["COUNTYFP"].str.zfill(3)
    return c.set_index("fips")[["STATEFP", "POPULATION", "LATITUDE", "LONGITUDE"]]


def territories(raw: Path, year: int = 2020) -> pd.DataFrame:
    """(code, fips) pairs of the authorities' counties in the report year nearest to `year`."""
    st = read_table(raw, "out_eia861__yearly_balancing_authority_service_territory")
    ba = read_table(raw, "core_eia861__yearly_balancing_authority")
    for t in (st, ba):
        t["year"] = pd.to_datetime(t["report_date"]).dt.year
    years = sorted(st["year"].unique())
    y = min(years, key=lambda v: (abs(v - year), -v))
    st = st[st["year"] == y].dropna(subset=["county_id_fips"])
    ba = ba.dropna(subset=["balancing_authority_code_eia"]).sort_values("year")
    code = ba.groupby("balancing_authority_id_eia")["balancing_authority_code_eia"].last()
    st = st.assign(code=st["balancing_authority_id_eia"].map(code)).dropna(subset=["code"])
    st["fips"] = st["county_id_fips"].astype(str).str.zfill(5)
    out = st[["code", "fips"]].drop_duplicates()
    out.attrs["year"] = int(y)
    return out


def weights(terr: pd.DataFrame, cty: pd.DataFrame) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Authorities, the (authority x county) population weights and each authority's summary."""
    t = terr[terr["fips"].isin(cty.index)]
    codes = sorted(t["code"].unique())
    fips = sorted(t["fips"].unique())
    W = pd.DataFrame(0.0, index=codes, columns=fips)
    for c, f in zip(t["code"], t["fips"]):
        W.loc[c, f] = float(cty.loc[f, "POPULATION"])
    pop = W.sum(1)
    lat = (W * cty.loc[fips, "LATITUDE"].values).sum(1) / pop
    lon = (W * cty.loc[fips, "LONGITUDE"].values).sum(1) / pop
    state = {c: (W.loc[c].groupby(cty.loc[fips, "STATEFP"].values).sum().idxmax()) for c in codes}
    info = pd.DataFrame(dict(population=pop, lat=lat, lon=lon, state_fips=pd.Series(state)))
    return codes, W, info


def era5_hourly(raw: Path, lat: np.ndarray, lon: np.ndarray) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Hourly ERA5 2 m temperature (deg C) at the nearest grid points to (lat, lon), all monthly files."""
    import xarray as xr
    files = sorted((Path(raw) / "era5").glob("t2m_*.nc"))
    if not files:
        raise FileNotFoundError(f"no ERA5 files in {raw}/era5")
    times, vals = [], []
    for f in files:
        with xr.open_dataset(f) as ds:
            tname = "valid_time" if "valid_time" in ds.coords else "time"
            v = ds["t2m"]
            extra = [d for d in v.dims if d not in (tname, "latitude", "longitude")]
            if extra:                                           # e.g. expver in near-real-time months
                v = v.max(extra)
            p = v.sel(latitude=xr.DataArray(lat, dims="pt"), longitude=xr.DataArray(lon, dims="pt"), method="nearest")
            vals.append(p.transpose(tname, "pt").values.astype(np.float32) - 273.15)
            times.append(pd.DatetimeIndex(ds[tname].values))
    t = pd.DatetimeIndex(np.concatenate(times))
    v = np.concatenate(vals, 0)
    order = np.argsort(t.values, kind="stable")
    t, v = t[order], v[order]
    keep = ~t.duplicated()
    return t[keep], v[keep]


def build(raw: Path, out: Path, year: int = 2020) -> dict:
    cty = counties(raw)
    terr = territories(raw, year)
    codes, W, info = weights(terr, cty)
    fips = list(W.columns)
    dates, Tc = era5_hourly(raw, cty.loc[fips, "LATITUDE"].values, cty.loc[fips, "LONGITUDE"].values)
    Wn = (W.values / W.values.sum(1, keepdims=True)).astype(np.float32)
    T = Tc @ Wn.T                                               # (hours, authorities)
    np.savez_compressed(out, dates=dates.values.astype("datetime64[h]").astype(str), codes=np.array(codes),
                        T=T.astype(np.float32), population=info["population"].values, lat=info["lat"].values,
                        lon=info["lon"].values, state_fips=np.array(info["state_fips"].astype(str).tolist()),
                        n_counties=(W.values > 0).sum(1), territory_year=terr.attrs["year"])
    return dict(authorities=len(codes), counties=len(fips), hours=len(dates), territory_year=terr.attrs["year"],
                first=str(dates[0]), last=str(dates[-1]))


if __name__ == "__main__":
    import json
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2020)
    a = ap.parse_args()
    print(json.dumps(build(a.raw, a.out, a.year), indent=2))
