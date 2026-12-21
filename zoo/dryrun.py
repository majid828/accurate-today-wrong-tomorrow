"""A small CPU dry run of the whole synthetic-zoo chain, to check the code before GPU runs.

    python -m zoo.dryrun --phase0 ~/phase0_data --root /tmp/zoo_dryrun [--families lstm tcn mlp]

3 catchments, the given families (small size, seeds 1 and 2), 1 epoch of 20 updates, then evaluate,
battery (1 placement per test), decompose and the zoo analysis (200 bootstrap replicates). The numbers
mean nothing; the point is that every step runs and writes what the next one reads.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(phase0: Path, root: Path, families: list[str], sites=("syn000", "syn001", "syn002")):
    from zoo import adapters, sweep as SW
    root.mkdir(parents=True, exist_ok=True)
    ad = adapters.Synthetic(str(phase0), sites=list(sites))
    base = dict(run_dir=str(root / "runs"), data=ad.loader_spec(), device="cpu", epochs=1, max_updates_per_epoch=20,
                batch=32, min_epochs=1)
    cfgs = [dict(base, name=f"dry_{f}_small_seed{s:03d}", family=f, size="small", lr=1e-3, seed=s)
            for f in families for s in (1, 2)]
    SW.write(cfgs, root / "configs")
    exp = dict(name="dry", adapter="zoo.adapters:Synthetic", adapter_args={"phase0": str(phase0), "sites": list(sites)},
               run_dir=str(root / "runs"), configs=str(root / "configs" / "list.txt"), out=str(root / "out"))
    (root / "exp.json").write_text(json.dumps(exp, indent=2))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    q = lambda *a: subprocess.run([sys.executable, "-m", "zoo.queue", *a, "--experiment", str(root / "exp.json"),
                                   "--gpus", "0", "--per-gpu", "2", "--device", "cpu"], check=True, env=env, cwd=ROOT)
    q("train")
    q("evaluate")
    q("battery", "--limit", "1")
    from zoo import analyse_zoo, jobs
    groups = sorted({f"{c['family']}_{c['size']}" for c in cfgs})
    for g in groups:                       # one placement per test and site (the GPU run uses every 5th)
        if not (root / "out" / "decomp" / f"{g}.csv").exists():
            jobs.decompose(json.loads((root / "exp.json").read_text()), g, "cpu", every=50)
    r = analyse_zoo.main(root / "exp.json", 0.95, 200)
    print(json.dumps({k: r[k] for k in ("models", "catchments")}, indent=1))
    print("zoo:", r["zoo"]["S_vs_val"], "\narchitecture:", r["architecture"]["S_vs_val"],
          "\nensemble:", r["ensemble_H1b"].get("S_ens_vs_val", r["ensemble_H1b"]))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--families", nargs="+", default=["lstm", "tcn", "mlp"])
    a = ap.parse_args()
    main(a.phase0.resolve(), a.root.resolve(), a.families)
