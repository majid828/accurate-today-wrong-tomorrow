"""Set up the synthetic zoo (Phase 3a): the base training config, the experiment file and the sweep.

    python -m zoo.setup_synthetic --phase0 ~/phase0_data --root ~/synzoo
    python -m zoo.queue train --experiment ~/synzoo/sweep.json            # 15 sweep runs
    python -m zoo.sweep zoo --base ~/synzoo/base.json --prefix synzoo --runs ~/synzoo/runs --out ~/synzoo/configs_zoo
    python -m zoo.queue train --experiment ~/synzoo/zoo.json              # the 50 zoo runs
    python -m zoo.queue evaluate|battery|decompose --experiment ~/synzoo/zoo.json
    python -m zoo.analyse_zoo --experiment ~/synzoo/zoo.json --level <the Gate 1 level>

Regional models on all catchments of the primary noise level, the Gate 1 periods, inputs, static
attributes and placements.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from zoo import adapters, sweep as SW


def main(phase0: Path, root: Path, device: str = "cuda:0", prefix: str = "synzoo"):
    root.mkdir(parents=True, exist_ok=True)
    ad = adapters.Synthetic(str(phase0))
    base = dict(run_dir=str(root / "runs"), data=ad.loader_spec(static=True), device=device)
    (root / "base.json").write_text(json.dumps(base, indent=2))
    SW.write(SW.sweep_configs(base, prefix), root / "configs_sweep")
    for name, cfgs in (("sweep", root / "configs_sweep"), ("zoo", root / "configs_zoo")):
        exp = dict(name=f"{prefix}_{name}", adapter="zoo.adapters:Synthetic", adapter_args={"phase0": str(phase0)},
                   run_dir=str(root / "runs"), configs=str(cfgs / "list.txt"), out=str(root / f"out_{name}"))
        (root / f"{name}.json").write_text(json.dumps(exp, indent=2))
    print(f"wrote {root}/base.json, sweep.json, zoo.json and 15 sweep configs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    main(a.phase0.resolve(), a.root.resolve(), a.device)
