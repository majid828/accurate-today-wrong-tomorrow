"""Evaluate trained Gate 1 runs on the historical test period and under shifts S1-S3.

    python evaluate_shifts.py --runs runs/ --data-dir /path/to/phase0_data --out gate1_outcomes.csv
    python evaluate_shifts.py --run runs/<one run> --data-dir /path/to/phase0_data --out outcomes/<run>.csv
    python evaluate_shifts.py --merge outcomes/ --out gate1_outcomes.csv

For every run: pick the epoch with the best median validation NSE (early stopping), then evaluate that
epoch on 2010-2019 for the historical record and for each future scenario (the same model, given the
scenario's noisy forcing). Writes one row per run, basin and scenario with validation NSE and test NSE.
The noise level of the scenarios is the run's own (the folder above its training data), so half-noise
runs are evaluated on half-noise shifts. The single-run and merge modes let run_queue.py evaluate runs in
parallel on several GPUs.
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


def noise_of(run_dir: Path) -> str:
    """The noise level a run was trained on: data_dir is <phase0>/<noise>/hist."""
    return Path(Config(run_dir / "config.yml").data_dir).parent.name


def evaluate_run(run_dir: Path, data_dir: Path) -> pd.DataFrame:
    run_dir = Path(run_dir)
    ep, val = best_epoch(run_dir)
    noise = noise_of(run_dir)
    rows = []
    for sc in SCENARIOS:
        test = evaluate(run_dir, "test", ep, Path(data_dir) / noise / sc)
        for basin in test.index:
            rows.append(dict(run=run_dir.name, epoch=ep, basin=basin, scenario=sc,
                             val_nse=val.get(basin, np.nan), test_nse=test[basin]))
    print(f"{run_dir.name}: epoch {ep}, median validation NSE {np.nanmedian(val):.3f} ({noise} noise)")
    return pd.DataFrame(rows)


def main(runs: Path, data_dir: Path, out: Path):
    frames = [evaluate_run(r, data_dir) for r in sorted(p for p in Path(runs).iterdir() if (p / "config.yml").exists())]
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)


def merge(folder: Path, out: Path):
    files = sorted(Path(folder).glob("*.csv"))
    pd.concat([pd.read_csv(f) for f in files], ignore_index=True).to_csv(out, index=False)
    print(f"merged {len(files)} runs into {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", type=Path, help="folder of runs: evaluate them all, one after another")
    mode.add_argument("--run", type=Path, help="one run folder")
    mode.add_argument("--merge", type=Path, help="folder of per-run outcome tables to join")
    ap.add_argument("--data-dir", type=Path, help="the folder written by prepare_phase0.py")
    ap.add_argument("--out", default="gate1_outcomes.csv", type=Path)
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.out)
    else:
        if a.data_dir is None:
            ap.error("--data-dir is needed with --runs or --run")
        if a.run:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.out.with_suffix(".partial")
            evaluate_run(a.run, a.data_dir).to_csv(tmp, index=False)
            tmp.replace(a.out)          # the table appears only when the run is fully evaluated
        else:
            main(a.runs, a.data_dir, a.out)
