"""Write the full-size experiment files of Phase 3a (synthetic zoo) and Phase 4 (training with the tests), which
the dry runs write only at toy size.

    python -m zoo.setup synthetic-zoo --phase0 $PHASE0 --root ~/zoo_runs
    python -m zoo.setup remedy --phase0 $PHASE0 --zoo-root ~/zoo_runs --camels-root ~/camels_runs --root ~/remedy_runs

synthetic-zoo writes under root/: base.json; the learning-rate sweep (configs_sweep/, exp_sweep.json: 15 runs);
exp.json, the 50-model zoo, whose configs come after the sweep (RUN.md). Prefix "syzoo".

remedy writes one folder per experiment of DECISIONS_phase3-6.md section 4 (A23), each with base.json, exp.json
and the grid configs (configs_grid/: no penalty and every strength kind at 0.01, 0.1, 1, 10, seeds 1-3); the
final configs (seeds 11-15) come after the grid, by zoo.remedy_sweep final (RUN.md):
    synthetic_lstm           every arm, comparators and ablations (rate: the synthetic zoo sweep's LSTM rate)
    camels_dsst_lstm         every arm and comparators (rate: the CAMELS-US dsst sweep's LSTM rate)
    camels_extremes_lstm     every arm and comparators (same rate)
    camels_dsst_transformer  stress against none only (that family's dsst rate)
    camels_dsst_s4d          stress against none only
Needs both sweeps finished (zoo.sweep.choose_rates refuses otherwise).

Input roles of the penalties and the hybrid model: synthetic, rain prcp, temperature tmean, radiation srad (the
generator's extraterrestrial radiation, MJ m-2 d-1); CAMELS-US, rain prcp, temperatures tmax and tmin, radiation
srad x 0.0864 (Daymet's daylight-mean W m-2 to MJ m-2 per day of 24 h; the hybrid's PET scale parameter, 0.5-3,
absorbs the daylight fraction).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "synthetic", ROOT / "synthetic" / "gate1_pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ROLES_SYN = {"rain": "prcp", "temps": ["tmean"], "radiation": "srad", "radiation_to_mj": 1.0}
ROLES_CAM = {"rain": "prcp", "temps": ["tmax", "tmin"], "radiation": "srad", "radiation_to_mj": 0.0864}
EXPERIMENTS = {   # name: (data, split, family, comparators, ablations, kinds)
    "synthetic_lstm": ("synthetic", None, "lstm", True, True, None),
    "camels_dsst_lstm": ("camels", "dsst", "lstm", True, False, None),
    "camels_extremes_lstm": ("camels", "extremes", "lstm", True, False, None),
    "camels_dsst_transformer": ("camels", "dsst", "transformer", False, False, ["stress"]),
    "camels_dsst_s4d": ("camels", "dsst", "s4d", False, False, ["stress"]),
}


def _write(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    return path


def synthetic_zoo(phase0: Path, root: Path, device: str = "cuda:0") -> dict:
    from zoo.adapters import Synthetic
    from zoo import sweep as SW
    ad = Synthetic(str(phase0))
    base = dict(run_dir=str(root / "runs"), data=ad.loader_spec(), device=device)
    _write(root / "base.json", base)
    exp = dict(name="syzoo", adapter="zoo.adapters:Synthetic", adapter_args={"phase0": str(phase0)},
               run_dir=str(root / "runs"), configs=str(root / "configs_zoo" / "list.txt"), out=str(root / "out"))
    _write(root / "exp.json", exp)
    SW.write(SW.sweep_configs(base, "syzoo"), root / "configs_sweep")
    _write(root / "exp_sweep.json", dict(exp, name="syzoo_sweep", configs=str(root / "configs_sweep" / "list.txt"),
                                         out=str(root / "out_sweep")))
    print(f"wrote the synthetic zoo set-up under {root}")
    return exp


def remedy(phase0: Path, zoo_root: Path, camels_root: Path | None, root: Path, device: str = "cuda:0",
           only: list[str] | None = None) -> dict:
    from zoo import remedy_sweep as RS, sweep as SW
    from zoo.adapters import Synthetic
    rates = {}
    t = SW.choose_rates(zoo_root / "runs", "syzoo")
    rates["synthetic"] = dict(zip(t.loc[t["chosen"], "family"], t.loc[t["chosen"], "lr"]))
    if camels_root:
        t = SW.choose_rates(camels_root / "runs", "camzoo")
        rates["camels"] = dict(zip(t.loc[t["chosen"], "family"], t.loc[t["chosen"], "lr"]))
    done = {}
    for name, (data, split, fam, comp, abl, kinds) in EXPERIMENTS.items():
        if only and name not in only:
            continue
        if data == "camels" and not camels_root:
            continue
        d = root / name
        if data == "synthetic":
            ad = Synthetic(str(phase0))
            adapter = dict(adapter="zoo.adapters:Synthetic", adapter_args={"phase0": str(phase0)})
            roles, spec = ROLES_SYN, ad.loader_spec()
        else:
            ce = json.loads((camels_root / f"exp_{split}.json").read_text())
            from camels.adapter import Camels
            spec = Camels(**ce["adapter_args"]).loader_spec()
            adapter = dict(adapter=ce["adapter"], adapter_args=ce["adapter_args"])
            roles = ROLES_CAM
        base = dict(run_dir=str(d / "runs"), data=spec, device=device, lr=float(rates[data][fam]), size="small",
                    roles=roles)
        _write(d / "base.json", base)
        exp = dict(name=f"rem_{name}", **adapter, run_dir=str(d / "runs"),
                   configs=str(d / "configs_grid" / "list.txt"), out=str(d / "out"),
                   remedy=dict(family=fam, comparators=comp, ablations=abl, kinds=kinds or list(RS.STRENGTH_KINDS)))
        _write(d / "exp.json", exp)
        SW.write(RS.grid_configs(base, d / "exp.json", f"rem_{name}", families=(fam,),
                                 kinds=tuple(kinds) if kinds else RS.STRENGTH_KINDS), d / "configs_grid")
        done[name] = dict(lr=base["lr"], configs=len((d / "configs_grid" / "list.txt").read_text().split()))
        print(name, done[name], flush=True)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["synthetic-zoo", "remedy"])
    ap.add_argument("--phase0", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--zoo-root", type=Path, help="remedy: the synthetic-zoo root (its sweep sets the rate)")
    ap.add_argument("--camels-root", type=Path, help="remedy: the camels.setup root (its dsst sweep sets the rates)")
    ap.add_argument("--only", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.what == "synthetic-zoo":
        synthetic_zoo(a.phase0.resolve(), a.root.resolve(), a.device)
    else:
        if not a.zoo_root:
            ap.error("remedy needs --zoo-root")
        remedy(a.phase0.resolve(), a.zoo_root.resolve(), a.camels_root.resolve() if a.camels_root else None,
               a.root.resolve(), a.device, a.only)
