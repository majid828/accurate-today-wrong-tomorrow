"""Phase 4 run plan (plan, Phase 4 and A23): lambda grids, final runs, comparators and ablations.

    python -m zoo.remedy_sweep grid  --base base.json --exp exp.json --prefix rem_dsst --out configs/
    python -m zoo.remedy_sweep final --base base.json --exp exp.json --prefix rem_dsst --runs RUN_DIR --out configs/ \
                                     [--comparators] [--ablations]

base is a zoo run config without family (data, roles, lr, seq, batch, device ...); --families sets the
families (default lstm). The configs carry "remedy" blocks and train through zoo.remedy (zoo.queue does
this by itself).

grid    every kind with a strength (stress, response, jacobian, elasticity, weight_decay; --kinds to choose)
        at multipliers 0.01, 0.1, 1 and 10, seeds 1-3, and kind none at seeds 1-3 (lambda = 0, shared).
final   none and every kind at its chosen multiplier, seeds 11-15. The choice (plan): the largest multiplier
        whose mean validation NSE over its 3 grid seeds is at least none's mean minus the tolerance, the
        larger of 0.01 and the across-seed SD (ddof 1) of none's validation NSE. Validation NSE is the run's
        median over sites at its selected epoch. If no multiplier qualifies, the kind is reported at 0 and
        not trained again. --comparators adds MC-LSTM, the hybrid model and the augmentation (seeds 11-15,
        no strength, the LSTM's learning rate; MC-LSTM and the hybrid at most 500 updates an epoch).
        --ablations adds the stress penalty without each family in turn, at the chosen multiplier.
choices.json holds the grid table and the choices.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zoo.remedy import FAMILIES as TEST_FAMILIES, GRID
from zoo.sweep import write

STRENGTH_KINDS = ("stress", "response", "jacobian", "elasticity", "weight_decay")
GRID_SEEDS, FINAL_SEEDS = (1, 2, 3), (11, 12, 13, 14, 15)


def name(prefix, family, kind, mult=None, seed=1, drop=None):
    m = "" if mult is None else f"_m{mult:g}"
    d = f"_no{drop}" if drop else ""
    return f"{prefix}_{family}_{kind}{m}{d}_seed{seed:03d}"


def _cfg(base, exp, prefix, family, kind, mult, seed, drop=None, **extra):
    c = dict(base, family=family, seed=seed, exp=str(Path(exp).resolve()),
             name=name(prefix, family, kind, None if kind == "none" else mult, seed, drop),
             remedy=dict(kind="none" if kind in ("augment",) else kind, mult=float(mult or 0.0), warmup=2,
                         drop=[drop] if drop else []))
    c.update(extra)
    return c


def grid_configs(base, exp, prefix, families=("lstm",), kinds=STRENGTH_KINDS, grid=GRID, seeds=GRID_SEEDS) -> list[dict]:
    out = []
    for f in families:
        out += [_cfg(base, exp, prefix, f, "none", 0.0, s) for s in seeds]
        out += [_cfg(base, exp, prefix, f, k, m, s) for k in kinds for m in grid for s in seeds]
    return out


def selected_valid_nse(run_dir: Path) -> float:
    from zoo.train import best_epoch
    m = pd.read_csv(Path(run_dir) / "metrics.csv")
    return float(m.loc[m["epoch"] == best_epoch(run_dir), "valid_median_nse"].iloc[0])


def grid_table(runs: Path, prefix: str, family: str, kind: str, grid=GRID, seeds=GRID_SEEDS) -> pd.DataFrame:
    rows = []
    for s in seeds:
        rows.append(dict(mult=0.0, seed=s, run=name(prefix, family, "none", None, s)))
        rows += [dict(mult=m, seed=s, run=name(prefix, family, kind, m, s)) for m in grid]
    t = pd.DataFrame(rows)
    done = [(Path(runs) / r / "DONE").exists() for r in t["run"]]
    if not all(done):
        raise RuntimeError(f"grid runs not finished: {t.loc[~np.array(done), 'run'].tolist()[:5]} ...")
    t["val_nse"] = [selected_valid_nse(Path(runs) / r) for r in t["run"]]
    return t


def choose(t: pd.DataFrame) -> dict:
    """The plan's lambda rule on a table of (mult, seed, val_nse); mult 0 is the unpenalised model."""
    zero = t.loc[t["mult"] == 0, "val_nse"]
    tol = max(0.01, float(zero.std(ddof=1)) if len(zero) > 1 else 0.0)
    means = t.groupby("mult")["val_nse"].mean()
    ok = [m for m in means.index if m > 0 and means[m] >= means[0.0] - tol - 1e-12]
    return dict(mult=float(max(ok)) if ok else 0.0, tolerance=tol, mean_val_nse=means.to_dict(),
                reference=float(means[0.0]))


def final_configs(base, exp, prefix, runs, families=("lstm",), kinds=STRENGTH_KINDS, comparators=False,
                  ablations=False, grid=GRID, grid_seeds=GRID_SEEDS, final_seeds=FINAL_SEEDS) -> tuple[list[dict], dict]:
    FINAL_SEEDS = final_seeds
    out, choices = [], {}
    for f in families:
        out += [_cfg(base, exp, prefix, f, "none", 0.0, s) for s in FINAL_SEEDS]
        for k in kinds:
            t = grid_table(runs, prefix, f, k, grid, grid_seeds)
            ch = choose(t)
            choices[f"{f}/{k}"] = dict(ch, table=t.to_dict("records"))
            if ch["mult"] > 0:
                out += [_cfg(base, exp, prefix, f, k, ch["mult"], s) for s in FINAL_SEEDS]
        if ablations and choices.get(f"{f}/stress", {}).get("mult", 0) > 0:
            m = choices[f"{f}/stress"]["mult"]
            out += [_cfg(base, exp, prefix, f, "stress", m, s, drop=d) for d in TEST_FAMILIES for s in FINAL_SEEDS]
    if comparators:
        out += [_cfg(base, exp, prefix, fam, "none", 0.0, s, max_updates_per_epoch=base.get("max_updates_per_epoch") or 500)
                for fam in ("mclstm", "hybrid") for s in FINAL_SEEDS]
        out += [dict(_cfg(base, exp, prefix, "lstm", "none", 0.0, s), augment=True,
                     name=name(prefix, "lstm", "augment", None, s)) for s in FINAL_SEEDS]
    return out, choices


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["grid", "final"])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--exp", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--families", nargs="+", default=["lstm"])
    ap.add_argument("--kinds", nargs="+", default=list(STRENGTH_KINDS))
    ap.add_argument("--comparators", action="store_true")
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--grid-list", type=Path, help="final: the grid's list.txt, to write all.txt (grid + final)")
    a = ap.parse_args()
    base = json.loads(a.base.read_text())
    if a.stage == "grid":
        cfgs = grid_configs(base, a.exp, a.prefix, a.families, a.kinds)
    else:
        cfgs, ch = final_configs(base, a.exp, a.prefix, a.runs, a.families, a.kinds, a.comparators, a.ablations)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "choices.json").write_text(json.dumps(ch, indent=2, default=float))
    write(cfgs, a.out)
    if a.stage == "final" and a.grid_list:
        (a.out / "all.txt").write_text(a.grid_list.read_text() + (a.out / "list.txt").read_text())
    print(f"{len(cfgs)} configs in {a.out}")
