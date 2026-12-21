"""Electricity-demand adapter for the zoo jobs (one experiment per shift), and the constraint build.

    python -m power.adapter constraints --hourly ~/power_raw/power_hourly.npz --split extreme_seasons --out DIR

loader spec for training configs: {"loader": "power.adapter:split_record",
                                   "args": {"hourly": ".../power_hourly.npz", "split": "extreme_seasons"}}
scenarios(): extreme_seasons -> {"hist", "summer", "winter"} (the test summer and test winter of each
authority as two scenarios, so that every authority-season pair is an outcome); held_out_regions ->
{"hist", "held_out_regions"}. battery_setup() reads the constants, validity, exclusions and placements that
`constraints` wrote from the split's training hours.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic"))
SEQ = 336


def split_record(hourly: str, split: str):
    from power import data as PD, splits as SP
    return SP.apply(PD.load(Path(hourly)), split)


def _with_test(rec, key: str):
    r = rec.with_inputs(rec.X)
    r.set_mask("test", rec.masks[key])
    return r


class Power:
    outcome_period = "test"

    def __init__(self, hourly: str, split: str, constraints: str):
        self.hourly, self.split, self.constraints = hourly, split, Path(constraints)
        self._rec = None

    def loader_spec(self) -> dict:
        return {"loader": "power.adapter:split_record", "args": {"hourly": self.hourly, "split": self.split}}

    def record(self):
        if self._rec is None:
            self._rec = split_record(self.hourly, self.split)
        return self._rec

    def scenarios(self) -> dict:
        rec = self.record()
        if self.split == "extreme_seasons":
            return {"hist": rec, "summer": _with_test(rec, "test_summer"), "winter": _with_test(rec, "test_winter")}
        return {"hist": rec, self.split: rec}

    def battery_setup(self):
        import ist
        from power.data import CHANNELS
        rec = self.record()
        inputs = {k: rec.X[..., i] for i, k in enumerate(rec.channels)}
        const = pd.read_csv(self.constraints / f"const_{self.split}.csv", index_col=0)
        with open(self.constraints / f"placements_{self.split}.pkl", "rb") as f:
            pl = pickle.load(f)
        return inputs, const, pl, ist.Channels(rain=None, temp=("temp",), names=tuple(CHANNELS)), rec.sites

    def battery(self, model, inputs, const, pl, ch):
        from power import ist_power
        return ist_power.battery(model, inputs, const, pl, ch)

    def exclusions(self) -> pd.DataFrame:
        return pd.read_csv(self.constraints / f"exclusions_{self.split}.csv", dtype={"basin": str})


def build_constraints(hourly: str, split: str, out: Path) -> dict:
    from power import ist_power as IP
    rec = split_record(hourly, split)
    out.mkdir(parents=True, exist_ok=True)
    T = rec.X[..., rec.channels.index("temp")].astype(float)
    y = rec.y.astype(float)
    tr = rec.mask("train") & np.isfinite(y)
    const = IP.site_constants(T, y, rec.dates, tr)
    val = IP.split_half_validity(T, y, rec.dates, tr)
    excl = IP.exclusions(val, const, rec.sites)
    pl = {k: IP.placements(k, T, rec.dates, const, rec.mask("train"), SEQ, val) for k in ("heat", "cold", "mild")}
    const.to_csv(out / f"const_{split}.csv")
    val.assign(basin=[rec.sites[i] for i in val["catchment"]]).to_csv(out / f"validity_{split}.csv", index=False)
    excl.to_csv(out / f"exclusions_{split}.csv", index=False)
    with open(out / f"placements_{split}.pkl", "wb") as f:
        pickle.dump(pl, f)
    info = dict(split=split, authorities=len(rec.sites), with_training=int(rec.mask("train").any(0).sum()),
                placements={k: int(sum(len(p) for p in v)) for k, v in pl.items()},
                exclusions=excl["family"].value_counts().to_dict() if len(excl) else {},
                split_info=rec.extra.get("split_info"))
    (out / f"info_{split}.json").write_text(json.dumps(info, indent=2, default=str))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["constraints"])
    ap.add_argument("--hourly", required=True)
    ap.add_argument("--split", required=True, choices=["extreme_seasons", "held_out_regions"])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    print(json.dumps(build_constraints(a.hourly, a.split, a.out), indent=2, default=str)[:3000])
