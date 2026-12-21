"""CAMELS-US adapter for the zoo jobs: one experiment per split.

    loader spec for training configs: {"loader": "camels.adapter:split_record",
                                       "args": {"camels_dir": ..., "split": "dsst", "basins_file": null}}

scenarios() returns {"hist": rec, <split>: rec}: the same record with the split's masks, so evaluation
gives validation NSE on the validation years and the outcome on the test years (sites and years per
split). battery_setup() reads the constants, placements and exclusions that camels/validity.py wrote for
the split (its `constraints` folder), so the stress tests use training data only.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic"))


def split_record(camels_dir: str, split: str, basins_file: str | None = None, cache: str | None = None):
    from camels import data as CD, splits as SP
    basins = Path(basins_file).read_text().split() if basins_file else None
    rec = CD.load(Path(camels_dir), basins, Path(cache) if cache else None)
    aridity = rec.A[:, rec.attr_names.index("aridity")] if split == "humid_arid" else None
    return SP.apply(rec, split, aridity)


class Camels:
    outcome_period = "test"

    def __init__(self, camels_dir: str, split: str, constraints: str, basins_file: str | None = None,
                 cache: str | None = None):
        self.args = dict(camels_dir=camels_dir, split=split, basins_file=basins_file, cache=cache)
        self.split, self.constraints = split, Path(constraints)
        self._rec = None

    def loader_spec(self) -> dict:
        return {"loader": "camels.adapter:split_record", "args": dict(self.args)}

    def record(self):
        if self._rec is None:
            self._rec = split_record(**self.args)
        return self._rec

    def scenarios(self) -> dict:
        rec = self.record()
        return {"hist": rec, self.split: rec}

    def battery_setup(self):
        import ist
        from camels.data import DAYMET_INPUTS, RAIN, TEMPS
        rec = self.record()
        inputs = {k: rec.X[..., i] for i, k in enumerate(rec.channels)}
        const = pd.read_csv(self.constraints / f"const_{self.split}.csv", index_col=0)
        with open(self.constraints / f"placements_{self.split}.pkl", "rb") as f:
            pl = pickle.load(f)
        ch = ist.Channels(rain=RAIN, temp=TEMPS, names=tuple(DAYMET_INPUTS))
        return inputs, const, pl, ch, rec.sites

    def exclusions(self) -> pd.DataFrame:
        return pd.read_csv(self.constraints / f"exclusions_{self.split}.csv", dtype={"basin": str})
