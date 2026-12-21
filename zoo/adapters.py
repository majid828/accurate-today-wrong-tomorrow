"""Experiment adapters: what the zoo jobs need to know about a dataset.

An adapter gives
    scenarios()        {name: Record}: the historical record and every shifted climate, same sites, with
                       the observed target (and the noise-free truth if known) on the outcome period
    battery_setup()    (inputs {channel: (T, S)}, const, placements, ist.Channels, sites) for the stress tests,
                       from the historical record's training years only
    outcome_period     the period the outcomes are computed on ("test")
CAMELS-US and electricity adapters live with their pipelines and follow the same interface.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic"))
sys.path.insert(0, str(ROOT / "synthetic" / "gate1_pipeline"))

SYN_PERIODS = {"train": ("1983-01-01", "2004-12-31"), "valid": ("2005-01-01", "2009-12-31"),
               "test": ("2010-01-01", "2019-12-31")}
SYN_DYNAMIC = ["prcp", "tmean", "srad"]


class Synthetic:
    """The Phase 0 synthetic catchments (prepare_phase0.py output): regional models on all catchments,
    the same constants and placements as Gate 1."""
    outcome_period = "test"

    def __init__(self, phase0: str, noise: str = "primary", sites: list[str] | None = None):
        self.phase0, self.noise = Path(phase0), noise
        self.sites = sites or (self.phase0 / "basins_all.txt").read_text().split()

    def loader_spec(self, static: bool = True) -> dict:
        from make_configs import STATIC
        return {"loader": "zoo.data:from_generic",
                "args": dict(ds_dir=str(self.phase0 / self.noise / "hist"), sites=self.sites, dynamic=SYN_DYNAMIC,
                             target="qobs", static=list(STATIC) if static else None, periods=SYN_PERIODS)}

    def scenarios(self) -> dict:
        from zoo.data import from_generic
        from make_configs import STATIC
        return {sc: from_generic(self.phase0 / self.noise / sc, self.sites, SYN_DYNAMIC, "qobs", list(STATIC), SYN_PERIODS)
                for sc in ("hist", "S1", "S2", "S3")}

    def battery_setup(self):
        import ist
        from nh_wrapper import inputs_from_dataset
        basins = (self.phase0 / "basins_all.txt").read_text().split()
        raw = inputs_from_dataset(self.phase0 / self.noise / "hist", basins=basins)
        inputs = {"prcp": raw["P"], "tmean": raw["T"], "srad": raw["Re"]}
        const = pd.read_csv(self.phase0 / f"const_{self.noise}.csv", index_col=0)
        with open(self.phase0 / f"placements_{self.noise}.pkl", "rb") as f:
            pl = pickle.load(f)
        ch = ist.Channels(rain="prcp", temp=("tmean",), names=tuple(SYN_DYNAMIC))
        return inputs, const, pl, ch, basins


def load(spec: dict):
    import importlib
    mod, cls = spec["adapter"].split(":")
    return getattr(importlib.import_module(mod), cls)(**spec.get("adapter_args", {}))
