"""Evaluate trained Gate 1 runs on the historical test period and under shifts S1-S3.

    python evaluate_shifts.py --runs runs/ --data-dir /path/to/phase0_data --out gate1_outcomes.csv

For every run: pick the epoch with the best median validation NSE (early stopping), then evaluate that
epoch on 2010-2019 for the historical record and for each future scenario (the same model, given the
scenario's noisy forcing). Writes one row per run, basin and scenario with validation NSE and test NSE.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from neuralhydrology.evaluation import get_tester
from neuralhydrology.utils.config import Config

SCENARIOS = ("hist", "S1", "S2", "S3")


def epochs_of(run_dir: Path):
    return sorted(int(m.group(1)) for p in run_dir.glob("model_epoch*.pt")
                  if (m := re.match(r"model_epoch(\d+)\.pt", p.name)))


def nse_table(results: dict) -> pd.Series:
    out = {}
    for basin, res in results.items():
        freq = next(iter(res))
        out[basin] = res[freq].get("NSE", np.nan)
    return pd.Series(out)


def evaluate(run_dir: Path, period: str, epoch: int, data_dir: Path | None = None) -> pd.Series:
    cfg = Config(run_dir / "config.yml")
    if data_dir is not None:
        cfg.update_config({"data_dir": str(data_dir)}, dev_mode=True)
    tester = get_tester(cfg=cfg, run_dir=run_dir, period=period, init_model=True)
    res = tester.evaluate(epoch=epoch, save_results=False, metrics=["NSE"])
    return nse_table(res)


def best_epoch(run_dir: Path) -> tuple[int, pd.Series]:
    best, best_val, best_tab = None, -np.inf, None
    for ep in epochs_of(run_dir):
        tab = evaluate(run_dir, "validation", ep)
        if np.nanmedian(tab) > best_val:
            best, best_val, best_tab = ep, np.nanmedian(tab), tab
    return best, best_tab


def main(runs: Path, data_dir: Path, out: Path, noise: str = "primary"):
    rows = []
    for run_dir in sorted(p for p in runs.iterdir() if (p / "config.yml").exists()):
        ep, val = best_epoch(run_dir)
        for sc in SCENARIOS:
            test = evaluate(run_dir, "test", ep, data_dir / noise / sc)
            for basin in test.index:
                rows.append(dict(run=run_dir.name, epoch=ep, basin=basin, scenario=sc,
                                 val_nse=val.get(basin, np.nan), test_nse=test[basin]))
        print(f"{run_dir.name}: epoch {ep}, median validation NSE {np.nanmedian(val):.3f}")
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", default="gate1_outcomes.csv", type=Path)
    a = ap.parse_args()
    main(a.runs, a.data_dir, a.out)
