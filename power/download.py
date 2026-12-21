"""Downloads for the electricity-demand domain (Phase 5). Run on dualearth1, once.

    python -m power.download pudl   --out ~/power_raw
    python -m power.download census --out ~/power_raw
    python -m power.download era5   --out ~/power_raw --start 2016-01 --end 2025-12 [--workers 4]

pudl    Catalyst Cooperative's PUDL tables (Parquet, public, no account):
          out_eia930__hourly_operations                          EIA-930 hourly demand by balancing
                                                                 authority, with PUDL's screening codes
          out_eia861__yearly_balancing_authority_service_territory  counties of each authority (EIA-861)
          core_eia861__yearly_balancing_authority                ids and codes of the authorities
        from the "stable" release (falls back to "nightly"); the release used is written to sources.json.
census  the 2020 Census county centres of population (population and its mean location per county).
era5    ERA5 hourly 2 m temperature over the contiguous US (50 N, 125 W, 24 N, 66 W), one netCDF per month,
        through the Copernicus Climate Data Store (needs a free CDS account and ~/.cdsapirc with its key;
        the dataset's licence must be accepted once on the CDS web page). About 40 MB a month.
Every file's SHA-256 is written to sources.json beside it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PUDL = "https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/{release}/{table}.parquet"
PUDL_TABLES = ("out_eia930__hourly_operations", "out_eia861__yearly_balancing_authority_service_territory",
               "core_eia861__yearly_balancing_authority")
CENSUS = "https://www2.census.gov/geo/docs/reference/cenpop2020/county/CenPop2020_Mean_CO.txt"
CONUS = [50, -125, 24, -66]                       # N, W, S, E


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _record(out: Path, name: str, **info):
    p = out / "sources.json"
    s = json.loads(p.read_text()) if p.exists() else {}
    s[name] = dict(info, sha256=sha256(out / name), retrieved=time.strftime("%Y-%m-%d %H:%M:%S"))
    p.write_text(json.dumps(s, indent=2))


def _fetch(url: str, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def pudl(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for t in PUDL_TABLES:
        dest = out / f"{t}.parquet"
        if dest.exists():
            continue
        for release in ("stable", "nightly"):
            url = PUDL.format(release=release, table=t)
            try:
                _fetch(url, dest)
                _record(out, dest.name, url=url, release=release)
                print(f"{t}: {release}")
                break
            except Exception as e:                 # noqa: BLE001 - try the next release, then fail loudly
                print(f"{t}: {release} failed ({e})")
        else:
            raise RuntimeError(f"could not download {t}")


def census(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "CenPop2020_Mean_CO.txt"
    if not dest.exists():
        _fetch(CENSUS, dest)
        _record(out, dest.name, url=CENSUS)


def _era5_month(args):
    out, year, month = args
    dest = out / "era5" / f"t2m_{year}_{month:02d}.nc"
    if dest.exists():
        return dest.name, "exists"
    import calendar
    import zipfile
    import cdsapi
    days = [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)]
    req = {"product_type": ["reanalysis"], "variable": ["2m_temperature"], "year": [str(year)],
           "month": [f"{month:02d}"], "day": days, "time": [f"{h:02d}:00" for h in range(24)],
           "data_format": "netcdf", "download_format": "unarchived", "area": CONUS}
    tmp = dest.with_suffix(".partial")
    cdsapi.Client(quiet=True).retrieve("reanalysis-era5-single-levels", req, str(tmp))
    if zipfile.is_zipfile(tmp):                     # the CDS sometimes zips a single file anyway
        with zipfile.ZipFile(tmp) as z:
            nc = [n for n in z.namelist() if n.endswith(".nc")]
            with z.open(nc[0]) as src, open(dest, "wb") as dst:
                dst.write(src.read())
        tmp.unlink()
    else:
        tmp.replace(dest)
    return dest.name, "downloaded"


def era5(out: Path, start: str, end: str, workers: int = 4):
    import pandas as pd
    (out / "era5").mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start, end, freq="M")
    jobs = [(out, m.year, m.month) for m in months]
    with ThreadPoolExecutor(workers) as ex:
        for name, what in ex.map(_era5_month, jobs):
            print(name, what, flush=True)
    s = {f.name: sha256(f) for f in sorted((out / "era5").glob("t2m_*.nc"))}
    (out / "era5" / "sources.json").write_text(json.dumps(dict(dataset="reanalysis-era5-single-levels",
                                                               variable="2m_temperature", area=CONUS, files=s), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pudl", "census", "era5"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--start", default="2016-01")
    ap.add_argument("--end", default="2025-12")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"pudl": lambda: pudl(a.out), "census": lambda: census(a.out),
     "era5": lambda: era5(a.out, a.start, a.end, a.workers)}[a.what]()
