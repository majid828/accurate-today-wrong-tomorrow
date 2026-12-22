"""Where the figure scripts and the manuscript filler read results.

Every analysis writes into one tree, `results/` at the repository root unless `--results` says otherwise
(RUN.md gives the command that fills each folder). The scripts here read nothing else, except
`exemplar.py`, which reruns two trained models for Fig. 1b.

A file named STANDIN at the top of the tree marks stand-in results (`figures/standin.py`): every figure
drawn from them carries the words "stand-in data", and the filled manuscript carries a banner.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results"

FILES = {
    # Gate 1 (synthetic catchments)
    "gate1_decision": "gate1/primary/gate1_decision.json",
    "gate1_pairs": "gate1/primary/gate1_pairs.csv",
    "gate1_scores": "gate1/primary/gate1_scores.csv",
    "gate1_outcomes": "gate1/outcomes.csv",
    "gate1_secondary": "gate1/secondary/secondary.json",
    "gate1_comparisons": "gate1/secondary/comparisons.csv",
    "gate1_selections": "gate1/secondary/selections.csv",
    "exemplar": "gate1/exemplar.npz",
    # Phase 3a, synthetic zoo
    "zoo_synthetic": "zoo/synthetic/zoo_result.json",
    # Theory
    "linear_suite": "theory/linear_suite.csv",
    "linear_suite_json": "theory/linear_suite.json",
    "certificates": "theory/certificates_*.csv",            # one file per family: certificates_<family>.csv
    # CAMELS-US
    "gate2": "camels/gate2/gate2_decision.json",
    "gate2_comparisons": "camels/gate2/gate2_comparisons.csv",
    "zoo_camels": "camels/zoo_*/zoo_result.json",           # one folder per zoo split: zoo_dsst, zoo_prepost
    "camels_margins": "camels/constraints/margin_*.json",   # split-half check of the data-derived constraints
    # Electricity
    "gate3": "power/gate3/gate3_decision.json",
    "power_constraints": "power/constraints/info_*.json",   # with exclusions_<split>.csv and const_<split>.csv
    # Remedy: one folder per experiment (synthetic_lstm, camels_dsst_lstm, ...)
    "remedy": "remedy/*/remedy_result.json",
    # Consequence
    "consequence_synthetic": "consequence/synthetic/consequence_synthetic.json",
    "consequence_camels": "consequence/camels/consequence_*.json",
    # Decision-rule simulations
    "oc_gate1": "oc/oc_full_summary.csv",
    "oc_gate1_calibration": "oc/oc_full_calibration.csv",
    "oc_gate2": "oc/oc_gate2_summary.csv",
    "oc_gate3": "oc/oc_gate3_summary.csv",
}


class Results:
    """Read access to one results tree; `has` before `json`/`csv` for parts that may not exist yet."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else DEFAULT

    @property
    def standin(self) -> bool:
        return (self.root / "STANDIN").exists()

    def path(self, key: str) -> Path:
        return self.root / FILES[key]

    def glob(self, key: str) -> list[Path]:
        return sorted(self.root.glob(FILES[key]))

    def has(self, key: str) -> bool:
        return bool(self.glob(key)) if "*" in FILES[key] else self.path(key).exists()

    def json(self, key: str):
        return json.loads(self.path(key).read_text())

    def csv(self, key: str, **kw) -> pd.DataFrame:
        return pd.read_csv(self.path(key), dtype={"basin": str}, **kw)

    def jsons(self, key: str) -> dict:
        """{folder or file stem: content} for a globbed key."""
        out = {}
        for p in self.glob(key):
            name = p.parent.name if p.name in ("remedy_result.json", "zoo_result.json") else p.stem
            out[name] = json.loads(p.read_text())
        return out
