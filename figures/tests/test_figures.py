"""Checks of the figure scripts and the manuscript filler (run from the repository root:
python -m pytest figures/tests -q).

* On an empty results tree every figure is still drawn (empty panels) and the filler fills nothing, so the
  manuscript keeps every placeholder.
* On a stand-in tree with Gate 1, the consequence analysis and the theory experiments, those figures draw,
  the filler fills their placeholders with numbers from the files, and a stand-in tree is marked as such.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "synthetic", ROOT / "synthetic" / "gate1_pipeline", ROOT / "synthetic" / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from figures import fill_manuscript as FM      # noqa: E402
from figures import make_all as MA             # noqa: E402
from figures.layout import Results             # noqa: E402


def test_empty_tree(tmp_path):
    out = MA.make_all(tmp_path / "results", tmp_path / "figs")
    assert len(out) == 6 and all(p.exists() for _, p in out.values())
    paper = tmp_path / "paper"
    paper.mkdir()
    F = FM.write(Results(tmp_path / "results"), paper)
    assert F == {}
    txt = (paper / "results.tex").read_text()
    assert "\\standinfalse" in txt and "\\csname fill" not in txt


def test_standin_gate1_theory(tmp_path):
    pytest.importorskip("xarray")
    pytest.importorskip("cma")
    from figures import standin
    R = tmp_path / "results"
    standin.main(R)
    out = MA.make_all(R, tmp_path / "figs")
    assert all(p.stat().st_size > 10_000 for _, p in out.values())
    paper = tmp_path / "paper"
    paper.mkdir()
    F = FM.write(Results(R), paper)
    for k in ("gateone", "hone", "claim", "theory", "linshare", "consequence", "abstractrho"):
        assert k in F, k
    d = Results(R).json("gate1_decision")["groups"]["gate1_regional_A"]
    assert f"{d['delta_rho']:.2f}" in F["gateone"]            # the number comes from the file, as printed
    assert "\\standintrue" in (paper / "results.tex").read_text()
