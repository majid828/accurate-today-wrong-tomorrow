"""Build a stand-in results tree, in the real file formats, to test the figure scripts and the manuscript
filler before the runs. These are not results: the tree is marked STANDIN, every figure drawn from it says
"stand-in data" and the filled manuscript carries a banner.

What it uses:
* Gate 1 primary and secondary analyses, and the synthetic consequence analysis: the simulated runs of the
  tests (synthetic/tests: 20 catchments, 12 seeds, a true advantage of 0.3 for the stress score);
* theory: the linear suite at 60 models; certificates of two linear models on a 4-catchment generator;
* Fig. 1b-c: `exemplar.py` on the models of a zoo dry run (`--zoo-dryrun`);
* the zoo, CAMELS-US, remedy and electricity dry runs, and the Gate 2/3 decision-rule checks, copied from
  their output folders where given;
* the Gate 1 decision-rule simulation at 2 replicates of 50 draws (`--oc`, a few minutes).

    python -m figures.standin --out <tree> [--zoo-dryrun D] [--camels-dryrun D] [--remedy-dryrun D]
        [--power-dryrun D] [--oc23 D] [--oc]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "synthetic", ROOT / "synthetic" / "gate1_pipeline", ROOT / "synthetic" / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _copy(src: Path, dst: Path, names: list[str]) -> list[str]:
    dst.mkdir(parents=True, exist_ok=True)
    done = []
    for n in names:
        if (src / n).exists():
            shutil.copy2(src / n, dst / n)
            done.append(n)
    return done


def gate1(R: Path, work: Path):
    import secondary_gate1 as SG
    import test_secondary_gate1 as T
    T._setup(work)
    SG.main(work / "primary", work / "outcomes.csv", R / "gate1" / "secondary", work / "battery",
            work / "baselines", work / "sims", work / "decomp", work / "phase0", n_boot=200,
            groups=["gate1_regional_A"])
    _copy(work / "primary", R / "gate1" / "primary", ["gate1_decision.json", "gate1_pairs.csv", "gate1_scores.csv"])
    shutil.copy2(work / "outcomes.csv", R / "gate1" / "outcomes.csv")


def consequence(R: Path):
    """The test fixture's true change is exactly zero, which the analysis skips; give each catchment and shift
    a true change of +-0.2 and make the seeds with the worse stress score get its sign wrong."""
    from consequence import analyse as CA
    rng = np.random.default_rng(11)
    sc = pd.read_csv(R / "gate1" / "primary" / "gate1_scores.csv", dtype={"basin": str})
    sc = sc[sc["group"] == "gate1_regional_A"]
    o = pd.read_csv(R / "gate1" / "outcomes.csv", dtype={"basin": str})
    o = o[o["run"].isin(sc["run"])].copy()
    rank = sc.set_index(["run", "basin"])["S"].groupby("basin").rank(pct=True)
    sign = {(b, s): rng.choice([-1.0, 1.0]) for b in o["basin"].unique() for s in o["scenario"].unique()}
    for st in ("mean", "p05", "p95"):
        t = np.array([0.0 if s == "hist" else 0.2 * sign[(b, s)] for b, s in zip(o["basin"], o["scenario"])])
        r = rank.reindex(list(zip(o["run"], o["basin"]))).values
        o[f"true_{st}"] = 1.0 + t
        o[f"sim_{st}"] = 1.0 + t * (1.0 - 1.6 * r) + rng.normal(0, 0.02, len(o))
    f = R / "consequence" / "standin_outcomes.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    o.to_csv(f, index=False)
    CA.synthetic(R / "gate1" / "primary" / "gate1_scores.csv", f, R / "consequence" / "synthetic")
    f.unlink()


def theory(R: Path):
    import generator as G
    import ist
    import stress_tests as ST
    from theory import certificates as CE
    from theory import linear_suite as LS
    LS.main(R / "theory", n_models=60)
    res = G.build(None, n=4)
    truth = ST.HBVTruth(res["cats"], res["truth"]["hist"]["states"])
    forcing = res["truth"]["hist"]
    obs = dict(res["obs"]["primary"]["hist"], Re=forcing["Re"])
    const = ST.catchment_constants(obs, res["dates"])
    pl = ST.placements("T1", obs, res["dates"], const, n_place=3, seed=1)
    places = CE.pick_places(pl, 8)
    inputs = {"P": obs["P"], "T": obs["T"], "Re": obs["Re"]}
    for fam, lobe in (("lstm", 0.5), ("transformer", 0.2)):
        m = ist.LegacyModel(ST.LinearModel(gain=const["rr"].values, tau=const["tau_rec"].values, neg_lobe=lobe))
        df = CE.run(m, inputs, "P", truth, forcing, const, places, evals=120)
        df.insert(0, "run", f"standin_{fam}")
        df.to_csv(R / "theory" / f"certificates_{fam}.csv", index=False)


def exemplar(R: Path, zoo_dry: Path):
    from figures import exemplar as EX
    exp = json.loads((zoo_dry / "exp.json").read_text())
    zm = pd.read_csv(Path(exp["out"]) / "zoo_models.csv", dtype={"basin": str})
    zm = zm[zm["family"] == zm["family"].iloc[0]]
    sc = pd.DataFrame(dict(group="standin", basin=zm["basin"], seed=zm["seed"], run=zm["run"],
                           val_nse=zm["val_nse"], nse_S1=zm["S1"], T1_returned=zm["T1_returned"],
                           S=zm[["T1", "T3", "T4", "T6", "T7", "T8"]].rank().mean(axis=1)))
    f = R / "gate1" / "exemplar_scores.csv"
    sc.to_csv(f, index=False)
    EX.main(f, Path(exp["run_dir"]), Path(exp["out"]) / "sims", Path(exp["adapter_args"]["phase0"]),
            R / "gate1" / "exemplar.npz", kind="zoo", group="standin")
    f.unlink()


def oc_gate1(R: Path):
    import oc_simulation as OC
    (R / "oc").mkdir(parents=True, exist_ok=True)
    OC.main(2, 50, 2, R / "oc" / "oc_full.csv")


def main(out: Path, zoo_dryrun=None, camels_dryrun=None, remedy_dryrun=None, power_dryrun=None, oc23=None,
         oc=False):
    R = Path(out)
    R.mkdir(parents=True, exist_ok=True)
    (R / "STANDIN").write_text("Stand-in results built by figures/standin.py; not results of the study.\n")
    with tempfile.TemporaryDirectory() as tmp:
        gate1(R, Path(tmp))
    consequence(R)
    theory(R)
    log = {}
    if zoo_dryrun:
        zo = Path(json.loads((Path(zoo_dryrun) / "exp.json").read_text())["out"])
        log["zoo"] = _copy(zo, R / "zoo" / "synthetic", ["zoo_result.json"])
        exemplar(R, Path(zoo_dryrun))
    if camels_dryrun:
        c = Path(camels_dryrun)
        log["gate2"] = _copy(c / "gate2_result", R / "camels" / "gate2", ["gate2_decision.json", "gate2_comparisons.csv"])
        cons = sorted((c / "consequence").glob("consequence_*.json"))
        log["consequence_camels"] = _copy(c / "consequence", R / "consequence" / "camels", [p.name for p in cons])
        mj = sorted((c / "constraints").glob("margin_*.json"))
        log["camels_margins"] = _copy(c / "constraints", R / "camels" / "constraints", [p.name for p in mj])
        for z in sorted(c.glob("zoo_*/zoo_result.json")):
            log[z.parent.name] = _copy(z.parent, R / "camels" / z.parent.name, ["zoo_result.json"])
    if remedy_dryrun:
        log["remedy"] = _copy(Path(remedy_dryrun), R / "remedy" / "synthetic_lstm",
                              ["remedy_result.json", "tradeoff.csv", "arms.csv"])
    if power_dryrun:
        pd_ = Path(power_dryrun)
        log["gate3"] = _copy(pd_ / "gate3_result" if (pd_ / "gate3_result").exists() else pd_, R / "power" / "gate3",
                             ["gate3_decision.json"])
        cons = pd_ / "constraints"
        names = [p.name for p in cons.glob("*_*") if p.suffix in (".json", ".csv") and p.name.split("_")[0] in
                 ("info", "exclusions", "const")] if cons.exists() else []
        log["power_constraints"] = _copy(cons, R / "power" / "constraints", names)
    if oc23:
        o = Path(oc23)
        (R / "oc").mkdir(parents=True, exist_ok=True)
        for g in ("gate2", "gate3"):
            src = sorted(o.glob(f"oc_{g}*_summary.csv"))
            if src:
                shutil.copy2(src[0], R / "oc" / f"oc_{g}_summary.csv")
                log[f"oc_{g}"] = [src[0].name]
    if oc:
        oc_gate1(R)
    print(json.dumps(log, indent=1))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--zoo-dryrun", type=Path)
    ap.add_argument("--camels-dryrun", type=Path)
    ap.add_argument("--remedy-dryrun", type=Path, help="folder holding remedy_result.json, tradeoff.csv, arms.csv")
    ap.add_argument("--power-dryrun", type=Path, help="the power.dryrun root (gate3_result/, constraints/)")
    ap.add_argument("--oc23", type=Path)
    ap.add_argument("--oc", action="store_true")
    a = ap.parse_args()
    main(a.out, a.zoo_dryrun, a.camels_dryrun, a.remedy_dryrun, a.power_dryrun, a.oc23, a.oc)
