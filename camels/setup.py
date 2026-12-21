"""Set up the CAMELS-US runs: per split, the constraints, the 40-seed LSTM A set, and the zoo for the two
zoo splits.

    python -m camels.setup --camels ~/CAMELS_US --root ~/camels_runs [--basins basins_531.txt] [--workers 64]

writes, under root/:
    constraints/        camels/validity.py output for each split (constants, validity, margin, placements)
    exp_<split>.json    the seed-set experiment of each split (for zoo.queue and camels.analyse_gate2)
    configs_<split>/    40 configs: LSTM small (64 units), lr 1e-3, seeds 1-40
    zoo_sweep.json      the learning-rate sweep (15 runs) on the dsst split
    zoo_<split>.json    the zoo experiments of dsst and prepost (configs written after the sweep:
                        python -m zoo.sweep zoo --base root/zoo_base_<split>.json --prefix camzoo_<split> ...)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

N_SEEDS = 40


def main(camels: Path, root: Path, basins: Path | None, workers: int, device: str = "cuda:0", skip_validity=False):
    from camels import adapter as CA, splits as SP, validity as VA
    from zoo import sweep as SW
    root.mkdir(parents=True, exist_ok=True)
    cons = root / "constraints"
    for split in SP.SPLITS:
        rec = CA.split_record(str(camels), split, str(basins) if basins else None, str(root / "camels_cache.npz"))
        if not skip_validity:
            info = VA.build(rec, cons, split, workers)
            print(split, info["margin"], info["exclusions_by_family"], flush=True)
        ad = CA.Camels(str(camels), split, str(cons), str(basins) if basins else None, str(root / "camels_cache.npz"))
        base = dict(run_dir=str(root / "runs"), data=ad.loader_spec(), device=device)
        cfgs = [dict(base, name=f"cam_{split}_lstm_small_seed{s:03d}", family="lstm", size="small", lr=1e-3, seed=s)
                for s in range(1, N_SEEDS + 1)]
        SW.write(cfgs, root / f"configs_{split}")
        exp = dict(name=f"cam_{split}", adapter="camels.adapter:Camels",
                   adapter_args=dict(camels_dir=str(camels), split=split, constraints=str(cons),
                                     basins_file=str(basins) if basins else None, cache=str(root / "camels_cache.npz")),
                   run_dir=str(root / "runs"), configs=str(root / f"configs_{split}" / "list.txt"),
                   out=str(root / f"out_{split}"), snm={split: None}, claim_shifts=[split])
        from camels.analyse_gate2 import SNM
        exp["snm"] = {split: SNM[split]}
        (root / f"exp_{split}.json").write_text(json.dumps(exp, indent=2))
        if split in SP.ZOO_SPLITS:
            (root / f"zoo_base_{split}.json").write_text(json.dumps(base, indent=2))
            zexp = dict(exp, name=f"camzoo_{split}", configs=str(root / f"configs_zoo_{split}" / "list.txt"),
                        out=str(root / f"out_zoo_{split}"))
            (root / f"zoo_{split}.json").write_text(json.dumps(zexp, indent=2))
            if split == "dsst":
                SW.write(SW.sweep_configs(base, "camzoo"), root / "configs_zoo_sweep")
                (root / "zoo_sweep.json").write_text(json.dumps(dict(zexp, name="camzoo_sweep",
                                                                     configs=str(root / "configs_zoo_sweep" / "list.txt"),
                                                                     out=str(root / "out_zoo_sweep")), indent=2))
    print(f"wrote the CAMELS-US set-up under {root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camels", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--basins", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    main(a.camels.resolve(), a.root.resolve(), a.basins.resolve() if a.basins else None, a.workers, a.device)
