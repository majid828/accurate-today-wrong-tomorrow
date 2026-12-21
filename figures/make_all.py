"""Draw every display item from one results tree.

    python -m figures.make_all [--results results] [--out paper/figures]

Figures 1b-e to 6 (PNG, 400 dpi, 183 mm wide). Each script also runs alone: python -m figures.fig2_gate1.
A panel whose results are not there yet is drawn as a labelled empty box.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from figures import fig1_concept, fig2_gate1, fig3_real, fig4_theory, fig5_remedy, fig6_consequence
from figures import style as st
from figures.layout import Results

FIGURES = [("fig1bcde", fig1_concept), ("fig2", fig2_gate1), ("fig3", fig3_real), ("fig4", fig4_theory),
           ("fig5", fig5_remedy), ("fig6", fig6_consequence)]


def make_all(results=None, out: Path | str = "paper/figures", close: bool = True) -> dict:
    import matplotlib.pyplot as plt
    R = Results(results)
    done = {}
    for name, mod in FIGURES:
        fig = mod.make(R)
        done[name] = (fig, st.save(fig, Path(out), name))
        if close:
            plt.close(fig)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    for name, (_, p) in make_all(a.results, a.out).items():
        print(p)


if __name__ == "__main__":
    main()
