"""Shared part of the stress-test violations of one Gate 1 configuration (violation decomposition).

    python decompose.py --group gate1_regional_A --runs runs/ --phase0 /path/to/phase0_data \
        --outcomes gate1_outcomes.csv --device cuda:0 --out decomp/gate1_regional_A.csv
    python decompose.py --group gate1_local_syn010_A ...      (one local catchment's seeds)

The ensemble of all the configuration's evaluated seeds (each at its chosen epoch) is run through the same
battery as the single runs. An ensemble's pulse response is the mean of its members' responses, so the
ensemble's violation is the shared part, which averaging cannot remove; the mean member violation minus
the shared part is the seed-specific part (DECISIONS.md). To keep the cost near that of a few single-run
batteries, every 5th placement of each catchment and test is used (10 of 50). secondary_gate1.py compares
these rows with the members' own battery rows at the same placements.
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
from analyse_gate1 import parse_run                                # noqa: E402

EVERY = 5


def group_name(run: str) -> str | None:
    m = parse_run(run)
    if m is None:
        return None
    mid = "regional" if m["setting"] == "regional" else f"local_{m['local_basin']}"
    return f"{m['prefix']}_{mid}_{m['cfg']}"


def groups_of(outcomes: Path) -> dict[str, list[tuple[str, int]]]:
    """Group name -> [(run, epoch)] of every evaluated run."""
    o = pd.read_csv(outcomes, usecols=["run", "epoch"]).drop_duplicates("run")
    out: dict = {}
    for run, ep in zip(o["run"], o["epoch"]):
        g = group_name(run)
        if g:
            out.setdefault(g, []).append((run, int(ep)))
    return out


def main(group: str, runs: Path, phase0: Path, outcomes: Path, out: Path, device: str = "cpu",
         batch: int = 4096, every: int = EVERY):
    import stress_tests as ST
    from nh_wrapper import EnsembleModel, NHModel, inputs_from_dataset
    members = sorted(groups_of(outcomes).get(group, []))
    if len(members) < 2:
        raise ValueError(f"{group}: {len(members)} evaluated runs, need at least 2")
    noise = "primary" if group.startswith("gate1_") else group.split("_")[0].split("-", 1)[1]
    basins = (phase0 / "basins_all.txt").read_text().split()
    inputs = inputs_from_dataset(phase0 / noise / "hist", basins=basins)
    const = pd.read_csv(phase0 / f"const_{noise}.csv", index_col=0)
    with open(phase0 / f"placements_{noise}.pkl", "rb") as f:
        pl = pickle.load(f)
    models = [NHModel(runs / r, epoch=ep, basins=basins, device=device, batch=batch, cache_size=0)
              for r, ep in members]
    ens = EnsembleModel(models)
    keep = {i for i, b in enumerate(basins) if b in ens.trained}
    pl = {k: [p[::every] if i in keep else p[:0] for i, p in enumerate(v)] for k, v in pl.items()}
    t = time.time()
    tab = ST.run_battery(ens, inputs, const, pl)
    tab.insert(0, "group", group)
    tab.insert(1, "n_members", len(members))
    tab["basin"] = [basins[c] for c in tab["catchment"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    tab.to_csv(tmp, index=False)
    tmp.replace(out)
    print(f"{group}: {len(members)} members, {len(tab)} rows, {time.time() - t:.0f} s on {device}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", required=True)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--outcomes", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--every", type=int, default=EVERY)
    a = ap.parse_args()
    main(a.group, a.runs, a.phase0, a.outcomes, a.out, a.device, a.batch, a.every)
