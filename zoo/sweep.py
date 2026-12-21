"""The fixed learning-rate rule and the zoo's configurations.

    python -m zoo.sweep sweep --base base.json --prefix zoo --out configs/
    python -m zoo.sweep zoo   --base base.json --prefix zoo --runs runs/ --out configs/ [--sweep-prefix P]

--sweep-prefix names the sweep's runs when one sweep serves several zoos (CAMELS-US dsst and prepost, both
electricity shifts): each zoo then gets its own --prefix, so their run names differ.

Rule (plan, Phase 3a): per family, the small size with seed 1 is trained at three rates, 1e-4, 3e-4 and
1e-3; the rate whose run reaches the highest median validation NSE (at its best epoch) is used for both
sizes and all five seeds (ties: the smaller rate). The zoo is 5 families x 2 sizes x 5 seeds = 50 runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from zoo.models import FAMILIES

RATES = (1e-4, 3e-4, 1e-3)
ZOO_SEEDS = (1, 2, 3, 4, 5)
SIZES = ("small", "large")


def sweep_configs(base: dict, prefix: str, families=FAMILIES, rates=RATES) -> list[dict]:
    return [dict(base, name=f"{prefix}_sweep_{f}_lr{r:g}", family=f, size="small", lr=r, seed=1)
            for f in families for r in rates]


def choose_rates(runs: Path, prefix: str, families=FAMILIES, rates=RATES) -> pd.DataFrame:
    rows = []
    for f in families:
        for r in rates:
            m = Path(runs) / f"{prefix}_sweep_{f}_lr{r:g}" / "metrics.csv"
            best = pd.read_csv(m)["valid_median_nse"].max() if m.exists() else float("nan")
            rows.append(dict(family=f, lr=r, best_valid_median_nse=best, finished=(m.parent / "DONE").exists()))
    t = pd.DataFrame(rows)
    if not t["finished"].all():
        missing = t.loc[~t["finished"], ["family", "lr"]].values.tolist()
        raise RuntimeError(f"sweep runs not finished: {missing}")
    t = t.sort_values(["family", "best_valid_median_nse", "lr"], ascending=[True, False, True])
    t["chosen"] = ~t.duplicated("family")
    return t


def zoo_configs(base: dict, prefix: str, rates: dict, seeds=ZOO_SEEDS, sizes=SIZES) -> list[dict]:
    return [dict(base, name=f"{prefix}_{f}_{s}_seed{sd:03d}", family=f, size=s, lr=rates[f], seed=sd)
            for f in rates for s in sizes for sd in seeds]


def write(cfgs: list[dict], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in cfgs:
        p = out / f"{c['name']}.json"
        p.write_text(json.dumps(c, indent=2))
        paths.append(p)
    (out / "list.txt").write_text("\n".join(str(p.resolve()) for p in paths) + "\n")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["sweep", "zoo"])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--prefix", default="zoo")
    ap.add_argument("--runs", type=Path, help="(zoo) folder of the sweep runs")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sweep-prefix", help="(zoo) prefix of the sweep runs, if not --prefix")
    a = ap.parse_args()
    base = json.loads(a.base.read_text())
    if a.what == "sweep":
        ps = write(sweep_configs(base, a.prefix), a.out)
    else:
        t = choose_rates(a.runs or Path(base["run_dir"]), a.sweep_prefix or a.prefix)
        t.to_csv(a.out.parent / f"{a.prefix}_learning_rates.csv", index=False) if a.out.parent.exists() else None
        rates = dict(zip(t.loc[t["chosen"], "family"], t.loc[t["chosen"], "lr"]))
        print(t.to_string(index=False))
        ps = write(zoo_configs(base, a.prefix, rates), a.out)
    print(f"wrote {len(ps)} configurations to {a.out}/ (list in list.txt)")
