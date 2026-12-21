"""A small CPU dry run of the whole Phase 4 chain on the synthetic catchments, to check the code before GPU runs.

    python -m zoo.remedy_dryrun --phase0 ~/phase0_data --root /tmp/remedy_dryrun

3 catchments; LSTM, small; 3 epochs of 8 updates (2 warm-up epochs, then the penalty); a grid of two
multipliers (0.1, 1) at seeds 1-2 for every kind; final runs at seeds 11-12 with the comparators (MC-LSTM,
hybrid, augmentation; 2 epochs of 2 updates) and the ablations; then the constraint set-up, the SHM
calibration (500 draws), evaluation and the H5 analysis (200 bootstrap replicates). The numbers mean
nothing; the point is that every step runs and writes what the next one reads.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLES = {"rain": "prcp", "temps": ["tmean"], "radiation": "srad", "radiation_to_mj": 1.0}


def main(phase0: Path, root: Path, sites=("syn000", "syn001", "syn002")):
    from zoo import adapters, analyse_remedy, augment, remedy, remedy_sweep as RS, sweep as SW
    root.mkdir(parents=True, exist_ok=True)
    ad = adapters.Synthetic(str(phase0), sites=list(sites))
    exp = dict(name="remedy_dry", adapter="zoo.adapters:Synthetic", adapter_args={"phase0": str(phase0), "sites": list(sites)},
               run_dir=str(root / "runs"), configs=str(root / "configs_grid" / "list.txt"), out=str(root / "out"))
    exp_path = root / "exp.json"
    exp_path.write_text(json.dumps(exp, indent=2))
    base = dict(run_dir=str(root / "runs"), data=ad.loader_spec(), device="cpu", epochs=3, max_updates_per_epoch=8,
                batch=16, min_epochs=1, lr=1e-3, size="small", roles=ROLES)
    if not (remedy.constraints_dir(exp) / "const.csv").exists():
        print("constraints:", json.dumps(remedy.setup(exp), default=str)[:300])
    if not augment.params_path(exp).exists():
        print("SHM:", augment.calibrate(exp, ROLES, n=500))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    q = lambda step: subprocess.run([sys.executable, "-m", "zoo.queue", step, "--experiment", str(exp_path), "--gpus", "0",
                                     "--per-gpu", "2", "--device", "cpu"], check=True, env=env, cwd=ROOT)
    grid, gseeds, fseeds = (0.1, 1.0), (1, 2), (11, 12)
    SW.write(RS.grid_configs(base, exp_path, "rd", grid=grid, seeds=gseeds), root / "configs_grid")
    q("train")
    cfgs, ch = RS.final_configs(base, exp_path, "rd", root / "runs", comparators=True, ablations=True, grid=grid,
                                grid_seeds=gseeds, final_seeds=fseeds)
    for c in cfgs:                                   # the loop-based comparators: a token amount of training
        if c["family"] in ("mclstm", "hybrid"):
            c.update(epochs=3, max_updates_per_epoch=2)
    (root / "configs_final").mkdir(exist_ok=True)
    (root / "configs_final" / "choices.json").write_text(json.dumps(ch, indent=2, default=float))
    SW.write(cfgs, root / "configs_final")
    (root / "configs_final" / "all.txt").write_text((root / "configs_grid" / "list.txt").read_text()
                                                    + (root / "configs_final" / "list.txt").read_text())
    exp["configs"] = str(root / "configs_final" / "all.txt")
    exp_path.write_text(json.dumps(exp, indent=2))
    q("train")
    q("evaluate")
    r = analyse_remedy.main(exp_path, root / "configs_final" / "choices.json", root / "remedy_result", n_boot=200,
                            final_seeds=fseeds)
    print(json.dumps({f: dict(H5=v["H5"], cost_ratio=v["cost_ratio"]) for f, v in r["families"].items()}, indent=1, default=float))
    print(open(root / "remedy_result" / "arms.csv").read())
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    a = ap.parse_args()
    main(a.phase0.resolve(), a.root.resolve())
