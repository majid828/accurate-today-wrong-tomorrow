"""Checks of the CAMELS-US code on a fake CAMELS-US folder in the original formats (camels/fake.py).

* The loader reads forcing, streamflow (cfs to mm/day, missing days as NaN) and attributes, and the
  published criteria select basins by area.
* Each split's masks are disjoint, follow their definitions and give each training basin training days.
* The constraint builder writes constants, validity, exclusions, placements and a margin from the rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
pytest.importorskip("neuralhydrology")

from camels import data as CD, fake, splits as SP, validity as VA   # noqa: E402


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    f = tmp_path_factory.mktemp("camels")
    fake.write(f, n=6)
    return f


def test_loader(folder, tmp_path):
    basins = CD.basins_531(folder)
    assert len(basins) == 6
    rec = CD.load(folder, basins, cache=tmp_path / "c.npz")
    assert rec.X.shape[1:] == (6, 5) and rec.A.shape == (6, 27)
    assert rec.dates[0].strftime("%Y-%m-%d") == "1980-10-01"
    frac_nan = np.isnan(rec.y).mean()
    assert 0.002 < frac_nan < 0.03                    # the missing days
    assert np.nanmin(rec.y) >= 0
    rec2 = CD.load(folder, basins, cache=tmp_path / "c.npz")      # from the cache
    assert np.array_equal(rec.y, rec2.y, equal_nan=True)


@pytest.mark.parametrize("split", SP.SPLITS)
def test_splits(folder, tmp_path, split):
    rec = CD.load(folder, CD.basins_531(folder), cache=tmp_path / "c.npz")
    ar = rec.A[:, rec.attr_names.index("aridity")]
    m = SP.masks(rec, split, ar)
    assert not (m["train"] & m["test"]).any() and not (m["train"] & m["valid"]).any()
    wy = SP.water_years(rec.dates)
    if split == "humid_arid":
        assert m["train"][:, ar < 1].any(0).all() and not m["train"][:, ar >= 1].any()
        assert m["test"][:, ar >= 1].any(0).all() and not m["test"][:, ar < 1].any()
    else:
        assert m["train"].any(0).all() and m["test"].any(0).all()
    if split == "dsst":
        for i in range(m["train"].shape[1]):
            assert len(set(wy[m["train"][:, i]])) == 13 and len(set(wy[m["valid"][:, i]])) == 4
            assert len(set(wy[m["test"][:, i]])) == 10
    if split == "prepost":
        assert wy[m["test"].any(1)].min() == 2006 and wy[m["train"].any(1)].max() <= 1999


def test_constraints(folder, tmp_path):
    from camels.adapter import split_record
    rec = split_record(str(folder), "prepost", None, str(tmp_path / "c.npz"))
    info = VA.build(rec, tmp_path / "cons", "prepost", workers=1, n_boot=20)
    assert info["margin"] in VA.MARGINS
    for f in ("const_prepost.csv", "validity_prepost.csv", "exclusions_prepost.csv", "placements_prepost.pkl"):
        assert (tmp_path / "cons" / f).exists()
    import pickle
    pl = pickle.load(open(tmp_path / "cons" / "placements_prepost.pkl", "rb"))
    tr = rec.mask("train")
    for t in ("T1", "T4"):
        for i, p in enumerate(pl[t]):
            assert len(p) > 0 and tr[p, i].all()          # start days inside the basin's training years
