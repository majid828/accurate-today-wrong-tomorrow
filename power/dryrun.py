"""A small CPU dry run of the whole electricity chain on stand-in data (power/fake.py), to check the code.

    python -m power.dryrun --root /tmp/power_dryrun

6 authorities, 2016-2021; temperature weights, the hourly record and both shifts' constraints; LSTM seed sets
(seeds 1-3) on both shifts and a small zoo (LSTM, TCN, MLP; small; seeds 1-2) on extreme seasons, each 1
epoch of 10 updates; evaluate, battery (2 placements per spell kind), baselines and MC dropout; Gate 3
(200 bootstrap replicates). The numbers mean nothing; the point is that every step runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(root: Path):
    from power import adapter as PA, analyse_gate3 as G3, data as PD, fake, temperature as PT
    from zoo import sweep as SW
    raw = root / "raw"
    if not (raw / "out_eia930__hourly_operations.csv").exists():
        print("fake:", fake.write(raw))
    if not (raw / "temperature.npz").exists():
        print("temperature:", PT.build(raw, raw / "temperature.npz"))
    hourly = raw / "power_hourly.npz"
    if not hourly.exists():
        print("record:", PD.build(raw, hourly))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    exps = {}
    for split in ("extreme_seasons", "held_out_regions"):
        cons = root / "constraints"
        if not (cons / f"placements_{split}.pkl").exists():
            info = PA.build_constraints(str(hourly), split, cons)
            print(split, "constraints:", json.dumps({k: info[k] for k in ("placements", "exclusions")}))
        ad = PA.Power(str(hourly), split, str(cons))
        base = dict(run_dir=str(root / "runs"), data=ad.loader_spec(), device="cpu", epochs=1, max_updates_per_epoch=10,
                    batch=32, min_epochs=1, seq=336, lr=1e-3, eval_batch=1024)
        sets = {"seeds": [dict(base, name=f"pw_{split}_lstm_small_seed{s:03d}", family="lstm", size="small", seed=s) for s in (1, 2, 3)]}
        if split == "extreme_seasons":
            sets["zoo"] = [dict(base, name=f"pz_{split}_{f}_small_seed{s:03d}", family=f, size="small", seed=s)
                           for f in ("lstm", "tcn", "mlp") for s in (1, 2)]
        for kind, cfgs in sets.items():
            SW.write(cfgs, root / f"configs_{split}_{kind}")
            exp = dict(name=f"{split}_{kind}", adapter="power.adapter:Power",
                       adapter_args={"hourly": str(hourly), "split": split, "constraints": str(cons)},
                       run_dir=str(root / "runs"), configs=str(root / f"configs_{split}_{kind}" / "list.txt"),
                       out=str(root / f"out_{split}_{kind}"))
            p = root / f"exp_{split}_{kind}.json"
            p.write_text(json.dumps(exp, indent=2))
            exps[(split, kind)] = p
            q = lambda *a: subprocess.run([sys.executable, "-m", "zoo.queue", *a, "--experiment", str(p), "--gpus", "0",
                                           "--per-gpu", "2", "--device", "cpu"], check=True, env=env, cwd=ROOT)
            q("train"); q("evaluate"); q("battery", "--limit", "2")
            if kind == "seeds":
                q("baselines"); q("mcdropout")
    r = G3.main(exps[("extreme_seasons", "seeds")], exps[("extreme_seasons", "zoo")],
                exps[("held_out_regions", "seeds")], None, 0.95, root / "gate3_result", n_boot=200)
    print(json.dumps({k: r[k] for k in ("gate3_pass", "claim", "informativeness")}, indent=1, default=float))
    es = r["extreme_seasons"]
    print({k: (v["S_vs_val"]["est"], v["H2"]) for k, v in es.items()})
    print("baselines:", list(es["seed"]["baselines"]))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    a = ap.parse_args()
    main(a.root.resolve())
