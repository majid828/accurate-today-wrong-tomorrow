"""Check the zoo's LSTM against NeuralHydrology's on the synthetic catchments.

    python -m zoo.check_against_nh --phase0 ~/phase0_data --sites syn010 syn030 --seeds 1 2 --epochs 30 \
        --device cuda:0 --out nh_check/

For each site and seed, the Gate 1 local LSTM (64 units, 730-day windows, NSE loss, Adam 1e-3) is trained
twice with the same data, periods and settings: once by NeuralHydrology (its own config, as make_configs.py
writes it) and once by zoo.train. Both are evaluated on the validation and historical test years by
median NSE at their best epoch. The two trainers sample batches differently, so they agree in
distribution, not run by run: the check passes if the mean test NSE of the two differs by less than the
larger of 0.05 and twice the across-seed SD. Writes nh_check/comparison.csv and prints the verdict.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic" / "gate1_pipeline"))

PERIODS = {"train": ("1983-01-01", "2004-12-31"), "valid": ("2005-01-01", "2009-12-31"),
           "test": ("2010-01-01", "2019-12-31")}


def nh_run(phase0: Path, site: str, seed: int, epochs: int, device: str, out: Path) -> dict:
    import make_configs as MC
    from ruamel.yaml import YAML
    from evaluate_shifts import evaluate, best_epoch
    cfg = MC.base_config(phase0, out / "nh_runs")
    bfile = out / f"basin_{site}.txt"
    bfile.write_text(site + "\n")
    cfg.update(hidden_size=64, seed=seed, validate_n_random_basins=1, train_basin_file=str(bfile),
               validation_basin_file=str(bfile), test_basin_file=str(bfile), epochs=epochs, device=device,
               num_workers=0, experiment_name=f"nh_{site}_seed{seed:03d}")
    p = out / f"nh_{site}_seed{seed:03d}.yml"
    with open(p, "w") as f:
        YAML().dump(cfg, f)
    subprocess.run([sys.executable, "-m", "neuralhydrology.nh_run", "train", "--config-file", str(p)], check=True,
                   capture_output=True)
    run = sorted((out / "nh_runs").glob(f"nh_{site}_seed{seed:03d}_*"))[-1]
    ep, val = best_epoch(run)
    test = evaluate(run, "test", ep)
    return dict(trainer="neuralhydrology", site=site, seed=seed, epoch=ep, valid_nse=float(val.median()),
                test_nse=float(test.median()))


def zoo_run(phase0: Path, site: str, seed: int, epochs: int, device: str, out: Path) -> dict:
    from zoo import train as TR
    args = dict(ds_dir=str(phase0 / "primary" / "hist"), sites=[site], dynamic=["prcp", "tmean", "srad"],
                target="qobs", static=None, periods=PERIODS)
    cfg = dict(name=f"zoo_{site}_seed{seed:03d}", run_dir=str(out / "zoo_runs"), family="lstm", size="small",
               lr=1e-3, seed=seed, epochs=epochs, device=device,
               data={"loader": "zoo.data:from_generic", "args": args})
    tr = TR.Trainer(cfg)
    m = tr.fit()
    ep = TR.best_epoch(tr.dir)
    pred, _ = TR.predict(tr.dir, tr.rec, "test", ep, device)
    s, e = tr.rec.periods["test"]
    return dict(trainer="zoo", site=site, seed=seed, epoch=ep, valid_nse=float(m["valid_median_nse"].max()),
                test_nse=TR.nse(pred[:, 0], tr.rec.y[s:e, 0]))


def main(phase0: Path, sites, seeds, epochs, device, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for site in sites:
        for seed in seeds:
            for f in (nh_run, zoo_run):
                rows.append(f(phase0, site, seed, epochs, device, out))
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    t = pd.DataFrame(rows)
    g = t.groupby("trainer")["test_nse"]
    diff = abs(g.mean()["zoo"] - g.mean()["neuralhydrology"])
    tol = max(0.05, 2 * float(t.groupby(["trainer", "site"])["test_nse"].std().mean()))
    verdict = dict(mean_test_nse=g.mean().to_dict(), difference=diff, tolerance=tol, passed=bool(diff < tol))
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(verdict)
    return verdict


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--sites", nargs="+", default=["syn010", "syn030"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("nh_check"))
    a = ap.parse_args()
    main(a.phase0.resolve(), a.sites, a.seeds, a.epochs, a.device, a.out.resolve())
