"""A small CPU dry run of the CAMELS-US chain on a fake CAMELS-US folder (camels/fake.py).

    python -m camels.dryrun --root /tmp/camels_dryrun

6 fake basins (alternately humid and arid), the prepost and humid_arid splits, 3 seeds of LSTM A for 1 epoch
of 10 updates, then evaluate, battery (1 placement per test), baselines, MC dropout (3 passes) and the
Gate 2 analysis with 200 bootstrap replicates. The numbers mean nothing; every step must run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(root: Path, splits=("prepost", "humid_arid"), seeds=(1, 2, 3)):
    from camels import adapter as CA, analyse_gate2 as G2, fake, validity as VA
    from camels.analyse_gate2 import SNM
    from zoo import jobs, sweep as SW, train as TR
    root.mkdir(parents=True, exist_ok=True)
    cam = root / "CAMELS_US"
    if not (cam / "camels_attributes_v2.0").exists():
        fake.write(cam, n=6)
    exps = []
    for split in splits:
        rec = CA.split_record(str(cam), split, None, str(root / "cache.npz"))
        VA.build(rec, root / "constraints", split, workers=1, n_boot=20)
        ad = CA.Camels(str(cam), split, str(root / "constraints"), None, str(root / "cache.npz"))
        base = dict(run_dir=str(root / "runs"), data=ad.loader_spec(), device="cpu", epochs=1, max_updates_per_epoch=10,
                    batch=32, min_epochs=1)
        cfgs = [dict(base, name=f"cam_{split}_lstm_small_seed{s:03d}", family="lstm", size="small", lr=1e-3, seed=s)
                for s in seeds]
        SW.write(cfgs, root / f"configs_{split}")
        exp = dict(name=f"cam_{split}", adapter="camels.adapter:Camels",
                   adapter_args=dict(camels_dir=str(cam), split=split, constraints=str(root / "constraints"),
                                     basins_file=None, cache=str(root / "cache.npz")),
                   run_dir=str(root / "runs"), configs=str(root / f"configs_{split}" / "list.txt"),
                   out=str(root / f"out_{split}"), snm={split: SNM[split]}, claim_shifts=[split])
        p = root / f"exp_{split}.json"
        p.write_text(json.dumps(exp, indent=2))
        exps.append(p)
        rec = None
        for c in cfgs:
            if not (Path(c["run_dir"]) / c["name"] / "DONE").exists():
                TR.Trainer(c, rec).fit()
            for step in ("evaluate", "battery", "baselines"):
                f = Path(exp["out"]) / step.replace("evaluate", "outcomes") / f"{c['name']}.csv"
                if not f.exists():
                    if step == "battery":
                        jobs.battery(exp, c["name"], "cpu", limit=1)
                    else:
                        getattr(jobs, step)(exp, c["name"], "cpu")
            if not (Path(exp["out"]) / "mcdropout" / f"{c['name']}.csv").exists():
                jobs.mcdropout(exp, c["name"], "cpu", samples=3)
        from zoo.queue import merge_outcomes
        merge_outcomes(p)
    r = G2.main(exps, 0.95, root / "gate2_result", n_boot=200)
    print(json.dumps({s: {k: v for k, v in d.items() if k in ("basins", "seeds", "H2")} for s, d in r["splits"].items()}, indent=1))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    a = ap.parse_args()
    main(a.root.resolve())
