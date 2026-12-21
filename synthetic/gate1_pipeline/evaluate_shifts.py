"""Evaluate trained Gate 1 runs on the historical test period and under shifts S1-S3.

    python evaluate_shifts.py --runs runs/ --data-dir /path/to/phase0_data --out gate1_outcomes.csv
    python evaluate_shifts.py --run runs/<one run> --data-dir /path/to/phase0_data --out outcomes/<run>.csv \
        --sims sims/
    python evaluate_shifts.py --merge outcomes/ --out gate1_outcomes.csv

For every run: pick the epoch with the best median validation NSE (early stopping), then evaluate that
epoch on 2010-2019 for the historical record and for each future scenario (the same model, given the
scenario's noisy forcing). Writes one row per run, basin and scenario with validation NSE and test NSE,
plus the secondary outcomes: RMSE, KGE, and the mean, 5th and 95th percentile of daily flow in the
model, the noisy observations and the noise-free truth, and the model's water-balance error over the
training years. With --sims DIR it also saves the run's daily simulations (training years and each
scenario's test years) as DIR/<run>.npz, for the ensembles and distances of secondary_gate1.py.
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


def kge(sim: np.ndarray, obs: np.ndarray) -> float:
    """Kling-Gupta efficiency (Gupta et al. 2009)."""
    ok = ~(np.isnan(sim) | np.isnan(obs))
    s, o = sim[ok], obs[ok]
    if len(o) < 2 or o.std() == 0 or o.mean() == 0:
        return np.nan
    r = np.corrcoef(s, o)[0, 1] if s.std() > 0 else 0.0
    return float(1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2))


def flow_stats(x: np.ndarray, prefix: str) -> dict:
    """Mean flow and the 5th (low flow) and 95th (high flow) percentiles of daily flow."""
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_p05": np.nan, f"{prefix}_p95": np.nan}
    return {f"{prefix}_mean": float(x.mean()), f"{prefix}_p05": float(np.quantile(x, 0.05)),
            f"{prefix}_p95": float(np.quantile(x, 0.95))}


def simulate(run_dir: Path, period: str, epoch: int, data_dir: Path | None = None):
    """NeuralHydrology's tester at one epoch: NSE per basin, and the daily simulation and observation per
    basin as (dates, sim, obs)."""
    cfg = Config(run_dir / "config.yml")
    if data_dir is not None:
        cfg.update_config({"data_dir": str(data_dir)}, dev_mode=True)
    tester = get_tester(cfg=cfg, run_dir=run_dir, period=period, init_model=True)
    res = tester.evaluate(epoch=epoch, save_results=False, metrics=["NSE"])
    target = cfg.target_variables[0]
    clip = target in cfg.clip_targets_to_zero          # as NeuralHydrology does before computing NSE
    series = {}
    for basin, r in res.items():
        xr_ = r[next(iter(r))]["xr"]
        sim = xr_[f"{target}_sim"].values[:, -1].astype(float)
        series[basin] = (pd.DatetimeIndex(xr_["date"].values), np.maximum(sim, 0.0) if clip else sim,
                         xr_[f"{target}_obs"].values[:, -1].astype(float))
    return nse_table(res), series


def evaluate(run_dir: Path, period: str, epoch: int, data_dir: Path | None = None) -> pd.Series:
    return simulate(run_dir, period, epoch, data_dir)[0]


def best_epoch(run_dir: Path) -> tuple[int, pd.Series]:
    best, best_val, best_tab = None, -np.inf, None
    for ep in epochs_of(run_dir):
        tab = evaluate(run_dir, "validation", ep)
        if np.nanmedian(tab) > best_val:
            best, best_val, best_tab = ep, np.nanmedian(tab), tab
    return best, best_tab


def true_flow(ds_dir: Path, basin: str, dates: pd.DatetimeIndex) -> np.ndarray:
    """The noise-free flow of the generator on the given dates (NaN if the dataset has none)."""
    import xarray as xr
    with xr.open_dataset(Path(ds_dir) / "time_series" / f"{basin}.nc") as d:
        if "qtrue" not in d:
            return np.full(len(dates), np.nan)
        return d["qtrue"].sel(date=dates).values.astype(float)


def noise_of(run_dir: Path) -> str:
    """The noise level a run was trained on: data_dir is <phase0>/<noise>/hist."""
    return Path(Config(run_dir / "config.yml").data_dir).parent.name


def evaluate_run(run_dir: Path, data_dir: Path, sims_dir: Path | None = None) -> pd.DataFrame:
    run_dir = Path(run_dir)
    ep, val = best_epoch(run_dir)
    noise = noise_of(run_dir)
    # training years, for the water-balance error (a secondary baseline) and the saved simulations
    _, train = simulate(run_dir, "train", ep, Path(data_dir) / noise / "hist")
    wb = {b: (np.nansum(sim) - np.nansum(obs)) / np.nansum(obs) for b, (_, sim, obs) in train.items()}
    rows, saved = [], {}
    if train:
        saved["dates_train"] = next(iter(train.values()))[0].values.astype("datetime64[D]").astype(str)
        saved["train"] = np.stack([train[b][1] for b in sorted(train)], axis=1).astype(np.float32)
    for sc in SCENARIOS:
        ds_dir = Path(data_dir) / noise / sc
        test, series = simulate(run_dir, "test", ep, ds_dir)
        basins = sorted(series)
        for basin in test.index:
            dates, sim, obs = series[basin]
            true = true_flow(ds_dir, basin, dates)
            ok = ~(np.isnan(sim) | np.isnan(obs))
            rows.append(dict(run=run_dir.name, epoch=ep, basin=basin, scenario=sc,
                             val_nse=val.get(basin, np.nan), test_nse=test[basin],
                             test_rmse=float(np.sqrt(np.mean((sim[ok] - obs[ok]) ** 2))) if ok.any() else np.nan,
                             test_kge=kge(sim, obs), train_wb_error=wb.get(basin, np.nan),
                             **flow_stats(sim, "sim"), **flow_stats(obs, "obs"), **flow_stats(true, "true")))
        if basins:
            saved["basins"] = np.array(basins)
            saved["dates_test"] = series[basins[0]][0].values.astype("datetime64[D]").astype(str)
            saved[sc] = np.stack([series[b][1] for b in basins], axis=1).astype(np.float32)
    if sims_dir is not None and saved:
        sims_dir = Path(sims_dir)
        sims_dir.mkdir(parents=True, exist_ok=True)
        tmp = sims_dir / f"{run_dir.name}.partial.npz"
        np.savez_compressed(tmp, epoch=ep, **saved)
        tmp.replace(sims_dir / f"{run_dir.name}.npz")
    print(f"{run_dir.name}: epoch {ep}, median validation NSE {np.nanmedian(val):.3f} ({noise} noise)")
    return pd.DataFrame(rows)


def main(runs: Path, data_dir: Path, out: Path, sims_dir: Path | None = None):
    frames = [evaluate_run(r, data_dir, sims_dir) for r in sorted(p for p in Path(runs).iterdir() if (p / "config.yml").exists())]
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
    ap.add_argument("--sims", type=Path, help="folder for each run's daily simulations (<run>.npz)")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.out)
    else:
        if a.data_dir is None:
            ap.error("--data-dir is needed with --runs or --run")
        if a.run:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.out.with_suffix(".partial")
            evaluate_run(a.run, a.data_dir, a.sims).to_csv(tmp, index=False)
            tmp.replace(a.out)          # the table appears only when the run is fully evaluated
        else:
            main(a.runs, a.data_dir, a.out, a.sims)
