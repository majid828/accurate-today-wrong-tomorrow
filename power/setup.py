"""Set up the electricity-demand runs (Phase 5): the hourly record, per shift the constraints, the 20-seed LSTM
set and the zoo.

    python -m power.download pudl   --out ~/power_raw     # EIA-930 and EIA-861 tables (PUDL Parquet)
    python -m power.download census --out ~/power_raw     # county centres of population, 2020
    python -m power.download era5   --out ~/power_raw     # ERA5 2 m temperature (needs ~/.cdsapirc)
    python -m power.setup --raw ~/power_raw --root ~/power_runs

writes, under root/:
    power_hourly.npz         the cleaned hourly record (power/data.py), built from raw/ and raw/temperature.npz
    constraints/             per shift: constants, split-half validity, exclusions and placements (power/adapter.py)
    exp_<split>_seeds.json   the seed-set experiment of each shift (for zoo.queue and power.analyse_gate3)
    configs_<split>_seeds/   20 configs: LSTM small (64 units), lr 1e-3, 336-hour windows, seeds 1-20
    zoo_sweep.json           the learning-rate sweep (15 runs) on extreme seasons
    zoo_base_<split>.json, zoo_<split>.json
                             the zoo experiments of both shifts (configs written after the sweep:
                             python -m zoo.sweep zoo --base root/zoo_base_<split>.json --prefix pwzoo_<split> ...)
Shifts (power/splits.py): extreme_seasons (primary) and held_out_regions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

N_SEEDS, SPLITS = 20, ("extreme_seasons", "held_out_regions")


def main(raw: Path, root: Path, device: str = "cuda:0") -> dict:
    from power import adapter as PA, data as PD, temperature as PT
    from zoo import sweep as SW
    root.mkdir(parents=True, exist_ok=True)
    if not (raw / "temperature.npz").exists():
        print("temperature:", PT.build(raw, raw / "temperature.npz"), flush=True)
    hourly = root / "power_hourly.npz"
    if not hourly.exists():
        print("record:", PD.build(raw, hourly), flush=True)
    cons = root / "constraints"
    out = {}
    for split in SPLITS:
        if not (cons / f"placements_{split}.pkl").exists():
            info = PA.build_constraints(str(hourly), split, cons)
            print(split, "constraints:", json.dumps({k: info[k] for k in ("placements", "exclusions")}), flush=True)
        ad = PA.Power(str(hourly), split, str(cons))
        base = dict(run_dir=str(root / "runs"), data=ad.loader_spec(), device=device, seq=PA.SEQ)
        cfgs = [dict(base, name=f"pw_{split}_lstm_small_seed{s:03d}", family="lstm", size="small", lr=1e-3, seed=s)
                for s in range(1, N_SEEDS + 1)]
        SW.write(cfgs, root / f"configs_{split}_seeds")
        exp = dict(name=f"pw_{split}_seeds", adapter="power.adapter:Power",
                   adapter_args={"hourly": str(hourly), "split": split, "constraints": str(cons)},
                   run_dir=str(root / "runs"), configs=str(root / f"configs_{split}_seeds" / "list.txt"),
                   out=str(root / f"out_{split}_seeds"))
        (root / f"exp_{split}_seeds.json").write_text(json.dumps(exp, indent=2))
        (root / f"zoo_base_{split}.json").write_text(json.dumps(base, indent=2))
        zexp = dict(exp, name=f"pwzoo_{split}", configs=str(root / f"configs_zoo_{split}" / "list.txt"),
                    out=str(root / f"out_zoo_{split}"))
        (root / f"zoo_{split}.json").write_text(json.dumps(zexp, indent=2))
        if split == "extreme_seasons":
            SW.write(SW.sweep_configs(base, "pwzoo"), root / "configs_zoo_sweep")
            (root / "zoo_sweep.json").write_text(json.dumps(dict(zexp, name="pwzoo_sweep",
                                                                 configs=str(root / "configs_zoo_sweep" / "list.txt"),
                                                                 out=str(root / "out_zoo_sweep")), indent=2))
        out[split] = exp
    print(f"wrote the electricity set-up under {root}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path, help="folder written by power.download")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    main(a.raw.resolve(), a.root.resolve(), a.device)
