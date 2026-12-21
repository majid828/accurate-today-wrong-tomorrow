"""Data-derived constraints for one CAMELS-US split, their split-half validity check (A20), the T1 margin
and the placements, from each basin's training years only. Run once per split before registration.

    python -m camels.validity --camels ~/CAMELS_US --split dsst --out ~/camels_runs/constraints/ --workers 64

Per basin with training years:
  constants   ist.site_constants on the training days: runoff ratio, pulse sizes, recession time scale,
              horizon H, mean flow
  validity    ist.split_half_validity: the recipes fitted on odd training years and checked on even ones
              (T1 runoff ratio, T3 time scale within a factor 2, T4/T8 stable positive rain sign, T6 no
              rise in dry runs, T7 no stable positive warm-season temperature sign)
  margin      c_max = runoff ratio x (1 + m) with the smallest m in (0.1, 0.2, 0.3, 0.5, 1.0) for which the
              held-out runoff ratio stays below c_max in at least 95% of basins
  exclusions  (basin, test family) pairs that fail the check are left out of that basin's scores
  placements  50 start days per test from the basin's training days, as Gate 1
Basins without training years (the arid test basins of humid_arid) get no placements: in that split the
score is computed at the training basins (DECISIONS_phase3-6.md, section 3).
Writes const_<split>.csv, validity_<split>.csv, exclusions_<split>.csv, placements_<split>.pkl and
margin_<split>.json.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
import ist                                    # noqa: E402

MARGINS = (0.1, 0.2, 0.3, 0.5, 1.0)
TESTS = ("T1", "T4", "T6", "T6_snowfree", "T7_snowfree", "T7_snowy", "T8")


def _validity_one(args):
    i, P, T, Q, dates, rows, n_boot = args
    v = ist.split_half_validity(P[:, None], T[:, None], Q[:, None], dates, rows, c_max_margin=0.0, n_boot=n_boot)
    return i, v.iloc[0].to_dict()


def build(rec, out: Path, split: str, workers: int = 1, n_boot: int = 200, rain: str | None = None,
          temps: tuple | None = None) -> dict:
    """rain and temps name the record's channels (default: CAMELS-US Daymet); the remedy uses the same build
    on the synthetic worlds (zoo/remedy.py)."""
    from camels.data import RAIN, TEMPS
    RAIN, TEMPS = rain or RAIN, tuple(temps or TEMPS)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    P = rec.X[..., rec.channels.index(RAIN)].astype(float)
    T = rec.X[..., [rec.channels.index(k) for k in TEMPS]].mean(-1).astype(float)
    Q = rec.y.astype(float)
    tr = rec.mask("train")
    sites = [i for i in range(len(rec.sites)) if tr[:, i].any()]
    # constants per basin from its own training days; label-free defaults for basins without them
    rows = []
    for i in range(len(rec.sites)):
        if i in sites:
            c = ist.site_constants(P[:, [i]], Q[:, [i]], np.where(tr[:, i])[0]).iloc[0].to_dict()
        else:
            p = P[:, i][rec.mask("test")[:, i]] if rec.mask("test")[:, i].any() else P[:, i]
            wet = p[p > 1.0]
            c = dict(rr=np.nan, c_max=1.0, alpha_small=np.median(wet), p90=np.quantile(wet, 0.9),
                     p99=np.quantile(wet, 0.99), pbig=2 * np.nanmax(p), tau_rec=np.nan, H=730,
                     q_mean=0.3 * np.nanmean(p), maf=0.3 * np.nanmean(p) * 365.25, q_median=np.nan)
        rows.append(c)
    const = pd.DataFrame(rows)
    # split-half validity, in parallel over basins
    jobs = [(i, P[:, i], T[:, i], Q[:, i], rec.dates, np.where(tr[:, i])[0], n_boot) for i in sites]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = dict(ex.map(_validity_one, jobs, chunksize=4))
    else:
        res = dict(map(_validity_one, jobs))
    val = pd.DataFrame([dict(catchment=i, basin=rec.sites[i], **res[i]) for i in sites])
    # the T1 margin: smallest m with the held-out runoff ratio below c_max in >= 95% of basins
    margin = MARGINS[-1]
    share = {}
    for m in MARGINS:
        share[m] = float(np.mean(val["rr_heldout"] <= val["rr_fit"] * (1 + m)))
        if share[m] >= 0.95:
            margin = m
            break
    val["T1"] = val["rr_heldout"] <= val["rr_fit"] * (1 + margin)
    const.loc[sites, "c_max"] = const.loc[sites, "rr"] * (1 + margin)
    excl = [dict(catchment=int(r["catchment"]), basin=r["basin"], family=f)
            for _, r in val.iterrows() for f in ("T1", "T3", "T4", "T6", "T7", "T8") if not bool(r[f])]
    # placements from each basin's training days
    tmask = np.zeros_like(tr)
    tmask[:, sites] = tr[:, sites]
    span = np.where(tmask.any(1))[0]
    pl = {t: ist.placements(t, P, T, Q, rec.dates, const, np.where(tr.any(1))[0], int(span[0]), int(span[-1]) + 1,
                            n_place=50, seed=1, allowed=tmask, sites=set(sites)) for t in TESTS}
    const.to_csv(out / f"const_{split}.csv")
    val.to_csv(out / f"validity_{split}.csv", index=False)
    pd.DataFrame(excl, columns=["catchment", "basin", "family"]).to_csv(out / f"exclusions_{split}.csv", index=False)
    with open(out / f"placements_{split}.pkl", "wb") as f:
        pickle.dump(pl, f)
    info = dict(split=split, margin=margin, share_passing_by_margin=share, basins_with_training=len(sites),
                exclusions_by_family=pd.Series([e["family"] for e in excl]).value_counts().to_dict() if excl else {})
    (out / f"margin_{split}.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camels", required=True, type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--basins", type=Path, help="basin list file (default: the 531 by the published criteria)")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    from camels.adapter import split_record
    rec = split_record(str(a.camels), a.split, str(a.basins) if a.basins else None)
    print(json.dumps(build(rec, a.out, a.split, a.workers), indent=2))
