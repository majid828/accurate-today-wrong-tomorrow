"""Rebuild the Phase 0 synthetic data, catchment constants and stress-test placements in one folder.

    python prepare_phase0.py --out /scratch/$USER/phase0_data

Writes the NeuralHydrology datasets (primary and half noise x hist, S1, S2, S3), the true parameters and
basin lists (generator.build), then for each noise level the catchment constants (const_<level>.csv) and
the stress-test placements (placements_<level>.pkl), both from that level's observed training record.
Everything is seeded, so the folder is the same on every machine.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generator as G          # noqa: E402
import stress_tests as ST      # noqa: E402

PLACED_TESTS = ("T1", "T4", "T6", "T6_snowfree", "T7_snowfree", "T7_snowy", "T8")


def prepare(out: Path, n_place: int = 50, seed: int = 1) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = G.build(out)
    ids = res["cats"]["gauge_id"].values
    five = set(ids[G.local_five(res["cats"])])
    twenty = ids[G.local_stage_b(res["cats"])]
    (out / "basins_local20.txt").write_text("\n".join(twenty) + "\n")              # Gate 1 stage B (if needed)
    (out / "basins_stageB_new15.txt").write_text("\n".join(b for b in twenty if b not in five) + "\n")
    done = {}
    for level, by_sc in res["obs"].items():
        obs = dict(by_sc["hist"], Re=res["truth"]["hist"]["Re"])
        const = ST.catchment_constants(obs, res["dates"])
        pl = {t: ST.placements(t, obs, res["dates"], const, n_place=n_place, seed=seed) for t in PLACED_TESTS}
        const.to_csv(out / f"const_{level}.csv")
        with open(out / f"placements_{level}.pkl", "wb") as f:
            pickle.dump(pl, f)
        done[level] = (const, pl)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-place", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    d = prepare(a.out, a.n_place, a.seed)
    for lev, (c, pl) in d.items():
        print(lev, "placements per test:", {k: int(sum(len(p) for p in v)) for k, v in pl.items()})
