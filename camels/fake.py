"""A small fake CAMELS-US folder in the original file formats, built from the synthetic generator, so the
CAMELS-US code can be tested without the real data (tests and camels/dryrun.py).

    write(folder, n=6)      -> list of basin ids
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic"))

CFS_TO_MMD = 28316846.592 * 86400 / 1e6          # times QObs / area(m2) gives mm/day


def write(folder: Path, n: int = 6, seed: int = 2027) -> list[str]:
    import generator as G
    from camels.data import STATIC_27
    res = G.build(None, n=n, seed=seed)
    d = res["dates"]
    keep = (d >= "1980-01-01") & (d <= "2014-12-31")
    d = d[keep]
    tru = res["truth"]["hist"]
    rng = np.random.default_rng(seed)
    basins = [f"{1000000 + i:08d}" for i in range(n)]
    areas = (rng.uniform(100, 1500, n) * 1e6).astype(int)
    for i, b in enumerate(basins):
        huc = f"{i % 18 + 1:02d}"
        fdir = folder / "basin_mean_forcing" / "daymet" / huc
        qdir = folder / "usgs_streamflow" / huc
        fdir.mkdir(parents=True, exist_ok=True); qdir.mkdir(parents=True, exist_ok=True)
        P, T, Re, Q = (tru[k][keep, i] for k in ("P", "T", "Re", "Q"))
        df = pd.DataFrame({"Year": d.year, "Mnth": d.month, "Day": d.day, "Hr": 12, "dayl(s)": 43200.0,
                           "prcp(mm/day)": P.round(3), "srad(W/m2)": (Re * 20).round(3), "swe(mm)": 0.0,
                           "tmax(C)": (T + 5).round(3), "tmin(C)": (T - 5).round(3), "vp(Pa)": 1000.0})
        with open(fdir / f"{b}_lump_cida_forcing_leap.txt", "w") as f:
            f.write("40.0\n500\n" + f"{areas[i]}\n")
            df.to_csv(f, sep=" ", index=False)
        q = pd.DataFrame({"basin": b, "Year": d.year, "Mnth": d.month, "Day": d.day,
                          "QObs": (Q * areas[i] / CFS_TO_MMD).round(4), "flag": "A"})
        q.loc[rng.random(len(q)) < 0.01, "QObs"] = -999.0           # some missing days
        q.to_csv(qdir / f"{b}_streamflow_qc.txt", sep=" ", index=False, header=False)
    att = folder / "camels_attributes_v2.0"
    att.mkdir(parents=True, exist_ok=True)
    topo = pd.DataFrame({"gauge_id": basins, "huc_02": [i % 18 + 1 for i in range(n)],
                         "area_gages2": areas / 1e6, "area_geospa_fabric": areas / 1e6 * 1.02})
    misc = pd.DataFrame({"gauge_id": basins, **{k: rng.normal(size=n) for k in STATIC_27 if k != "area_gages2"}})
    misc["aridity"] = np.where(np.arange(n) % 2 == 0, 0.7, 1.4)       # alternate humid and arid
    topo.to_csv(att / "camels_topo.txt", sep=";", index=False)
    misc.to_csv(att / "camels_misc.txt", sep=";", index=False)
    return basins
