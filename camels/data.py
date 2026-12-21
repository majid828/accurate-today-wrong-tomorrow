"""CAMELS-US for the zoo trainer: Daymet forcing, observed streamflow and the 27 standard attributes.

    rec = load(camels_dir, basins)            # a zoo.data.Record, cached in camels_dir/../camels_cache.npz

Reading uses NeuralHydrology's own CAMELS-US functions, so a folder that NeuralHydrology reads works here:
camels_dir must hold basin_mean_forcing/daymet/, usgs_streamflow/ and camels_attributes_v2.0/. Streamflow
is converted to mm/day by NeuralHydrology (from the forcing file's catchment area); missing values (-999)
become NaN. Record: water years 1981-2014 (1 Oct 1980 - 30 Sep 2014), inputs in DAYMET_INPUTS order.

Basins: the 531 of Kratzert et al. (2019) / Newman et al. (2017). If no list is given, they are derived
with the published criteria: catchment area below 2,000 km2 and a difference of at most 10% between the
GAGES-II and geospatial-fabric areas.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAYMET_INPUTS = ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"]
RAIN, TEMPS = "prcp(mm/day)", ("tmax(C)", "tmin(C)")
STATIC_27 = ["elev_mean", "slope_mean", "area_gages2", "frac_forest", "lai_max", "lai_diff", "gvf_max", "gvf_diff",
             "soil_depth_pelletier", "soil_depth_statsgo", "soil_porosity", "soil_conductivity", "max_water_content",
             "sand_frac", "silt_frac", "clay_frac", "carbonate_rocks_frac", "geol_permeability", "p_mean", "pet_mean",
             "aridity", "frac_snow", "high_prec_freq", "high_prec_dur", "low_prec_freq", "low_prec_dur", "p_seasonality"]
START, END = "1980-10-01", "2014-09-30"


def basins_531(camels_dir: Path) -> list[str]:
    from neuralhydrology.datasetzoo.camelsus import load_camels_us_attributes
    att = load_camels_us_attributes(Path(camels_dir))
    ok = (att["area_gages2"] < 2000) & ((att["area_gages2"] - att["area_geospa_fabric"]).abs() / att["area_gages2"] <= 0.1)
    return sorted(att.index[ok].astype(str).str.zfill(8))


def load(camels_dir: Path, basins: list[str] | None = None, cache: Path | None = None):
    from zoo.data import Record
    camels_dir = Path(camels_dir)
    cache = Path(cache) if cache else camels_dir.parent / "camels_cache.npz"
    if basins is None:
        basins = basins_531(camels_dir)
    dates = pd.date_range(START, END)
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["basins"]) == list(basins):
            return Record(list(basins), dates, list(DAYMET_INPUTS), z["X"], z["y"], z["A"], list(STATIC_27), {})
    from neuralhydrology.datasetzoo.camelsus import (load_camels_us_attributes, load_camels_us_discharge,
                                                     load_camels_us_forcings)
    X = np.full((len(dates), len(basins), len(DAYMET_INPUTS)), np.nan, np.float32)
    y = np.full((len(dates), len(basins)), np.nan, np.float32)
    for i, b in enumerate(basins):
        df, area = load_camels_us_forcings(camels_dir, b, "daymet")
        q = load_camels_us_discharge(camels_dir, b, area)
        df = df.reindex(dates)
        X[:, i] = df[DAYMET_INPUTS].values.astype(np.float32)
        qq = q.reindex(dates).values.astype(np.float32)
        qq[qq < 0] = np.nan
        y[:, i] = qq
    att = load_camels_us_attributes(camels_dir, basins)
    A = att.loc[basins, STATIC_27].values.astype(np.float32)
    np.savez_compressed(cache, basins=np.array(basins), X=X, y=y, A=A)
    return Record(list(basins), dates, list(DAYMET_INPUTS), X, y, A, list(STATIC_27), {})


def attributes(camels_dir: Path, basins: list[str]) -> pd.DataFrame:
    from neuralhydrology.datasetzoo.camelsus import load_camels_us_attributes
    return load_camels_us_attributes(Path(camels_dir), basins)
