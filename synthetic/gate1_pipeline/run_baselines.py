"""Model-side inputs of two secondary Gate 1 baselines, for one trained run.

    python run_baselines.py --run runs/<run> --phase0 /path/to/phase0_data --outcomes gate1_outcomes.csv \
        --device cuda:0 --out baselines/<run>.csv

For each catchment the run was trained on, at the epoch that evaluate_shifts.py chose:

* grad_norm: the mean, over 100 days drawn once from the training years (seed 2027, the same days for every
  run and catchment), of the Frobenius norm of the gradient of the predicted flow on that day with respect
  to its 730-day input window, both in the model's normalised units (input-gradient norm baseline).
* eps_p_model, sens_t_model: the model's precipitation elasticity and temperature sensitivity of mean flow
  over the training years, by forward differences: rain x 1.1 over the whole record gives
  eps_p = (Q(1.1 P) / Q - 1) / 0.1; temperature + 1 C gives sens_t = Q(T + 1) / Q - 1 (fraction per C).
  Flows are clipped at zero as in evaluation. The observed values come from interannual variability in
  secondary_gate1.py (elasticity plausibility baseline).

The inputs are the run's own noise level's historical record, as for the stress tests.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generator import TRAIN                       # noqa: E402
from nh_wrapper import NHModel, inputs_from_dataset  # noqa: E402

N_GRAD_DAYS = 100
GRAD_SEED = 2027
P_SCALE, T_ADD = 1.1, 1.0


def gradient_days(dates: pd.DatetimeIndex, warmup: int, n: int = N_GRAD_DAYS, seed: int = GRAD_SEED) -> np.ndarray:
    tr = np.where((dates >= TRAIN[0]) & (dates <= TRAIN[1]))[0]
    tr = tr[tr >= warmup]
    return np.sort(np.random.default_rng(seed).choice(tr, n, replace=False))


def model_elasticities(model, inputs: dict, cats: list[int]) -> pd.DataFrame:
    d = inputs["dates"]
    tr = np.where((d >= TRAIN[0]) & (d <= TRAIN[1]))[0]
    s, e = int(tr[0]), int(tr[-1]) + 1
    q = {}
    for key, kw in (("base", {}), ("p", {"p_scale": P_SCALE}), ("t", {"t_add": T_ADD})):
        q[key] = np.nanmean(np.maximum(model.simulate_period(inputs, cats, s, e, **kw), 0.0), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        eps_p = (q["p"] / q["base"] - 1.0) / (P_SCALE - 1.0)
        sens_t = (q["t"] / q["base"] - 1.0) / T_ADD
    return pd.DataFrame(dict(q_mean_model=q["base"], eps_p_model=eps_p, sens_t_model=sens_t))


def main(run: Path, phase0: Path, out: Path, outcomes: Path | None = None, epoch: int | None = None,
         device: str = "cpu", batch: int = 4096):
    from neuralhydrology.utils.config import Config
    noise = Path(Config(Path(run) / "config.yml").data_dir).parent.name
    if epoch is None and outcomes is not None:
        o = pd.read_csv(outcomes)
        epoch = int(o.loc[o["run"] == run.name, "epoch"].iloc[0])
    basins = (phase0 / "basins_all.txt").read_text().split()
    inputs = inputs_from_dataset(phase0 / noise / "hist", basins=basins)
    model = NHModel(run, epoch=epoch, basins=basins, device=device, batch=batch, cache_size=1)
    cats = [i for i, b in enumerate(basins) if b in model.trained]
    t = time.time()
    tab = model_elasticities(model, inputs, cats)
    days = gradient_days(inputs["dates"], model.warmup)
    g = model.input_gradient_norm(inputs, np.repeat(cats, len(days)), np.tile(days, len(cats)))
    tab.insert(0, "grad_norm", g.reshape(len(cats), len(days)).mean(1))
    tab.insert(0, "basin", [basins[c] for c in cats])
    tab.insert(0, "run", run.name)
    tab["epoch"] = model.epoch
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    tab.to_csv(tmp, index=False)
    tmp.replace(out)
    print(f"{run.name}: epoch {model.epoch}, {len(cats)} catchments, {time.time() - t:.0f} s on {device}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--outcomes", type=Path)
    ap.add_argument("--epoch", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4096)
    a = ap.parse_args()
    main(a.run, a.phase0, a.out, a.outcomes, a.epoch, a.device, a.batch)
