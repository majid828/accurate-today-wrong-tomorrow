"""Run the stress-test battery on one trained Gate 1 run.

    python run_battery.py --run runs/<run> --phase0 /path/to/phase0_data --outcomes gate1_outcomes.csv \
        --device cuda:0 --out battery/<run>.csv [--limit 2]

The model is used at the epoch that evaluate_shifts.py chose (from --outcomes), or at --epoch. Only the
catchments the run was trained on are tested. The table is the raw one from stress_tests.run_battery (one
row per placement and test); violations and stress scores are computed from it afterwards, so a change to
a test's tolerance or to the T1 bound needs no new run. --limit keeps that many placements per catchment
and test, for timing.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stress_tests as ST                         # noqa: E402
from nh_wrapper import NHModel, inputs_from_dataset  # noqa: E402


def main(run: Path, phase0: Path, out: Path, outcomes: Path | None = None, epoch: int | None = None,
         noise: str | None = None, device: str = "cpu", batch: int = 4096, limit: int | None = None):
    if noise is None:      # the run's own noise level: its data_dir is <phase0>/<noise>/hist
        from neuralhydrology.utils.config import Config
        noise = Path(Config(Path(run) / "config.yml").data_dir).parent.name
    if epoch is None and outcomes is not None:
        o = pd.read_csv(outcomes)
        epoch = int(o.loc[o["run"] == run.name, "epoch"].iloc[0])
    basins = (phase0 / "basins_all.txt").read_text().split()
    inputs = inputs_from_dataset(phase0 / noise / "hist", basins=basins)
    const = pd.read_csv(phase0 / f"const_{noise}.csv", index_col=0)
    with open(phase0 / f"placements_{noise}.pkl", "rb") as f:
        pl = pickle.load(f)
    model = NHModel(run, epoch=epoch, basins=basins, device=device, batch=batch)
    keep = {i for i, b in enumerate(basins) if b in model.trained}
    pl = {k: [(p[:limit] if limit else p) if i in keep else p[:0] for i, p in enumerate(v)] for k, v in pl.items()}
    t = time.time()
    tab = ST.run_battery(model, inputs, const, pl)
    tab.insert(0, "run", run.name)
    tab["basin"] = [basins[c] for c in tab["catchment"]] if "catchment" in tab else None
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    tab.to_csv(tmp, index=False)
    tmp.replace(out)       # the table appears only when the battery is complete
    n = sum(len(p) for v in pl.values() for p in v)
    print(f"{run.name}: epoch {model.epoch}, {n} placements, {len(tab)} rows, {time.time() - t:.0f} s on {device}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--outcomes", type=Path)
    ap.add_argument("--epoch", type=int)
    ap.add_argument("--noise", default=None, help="default: the run's own noise level")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    main(a.run, a.phase0, a.out, a.outcomes, a.epoch, a.noise, a.device, a.batch, a.limit)
