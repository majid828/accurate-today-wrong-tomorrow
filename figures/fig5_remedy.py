"""Fig. 5: training with the tests.

a, trade-off between validation NSE and out-of-distribution error for each penalty as its weight grows
(multipliers 0.01 to 10 of the balancing weight; seeds 1-3, medians over basins and shifted scenarios);
b, out-of-distribution error of the final arms (seeds 11-15): no penalty, the stress penalty at its chosen
weight, the three generic controls at theirs, and the domain comparators; one point per shifted scenario,
bar at their mean.

Reads remedy/<experiment>/{tradeoff.csv, arms.csv, remedy_result.json}; the experiment is
synthetic_lstm unless --experiment names another.
    python -m figures.fig5_remedy [--results results] [--experiment synthetic_lstm] [--out paper/figures]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from figures import style as st
from figures.layout import Results

KIND = {"stress": "Stress penalty", "jacobian": "Jacobian penalty", "weight_decay": "Weight decay",
        "response": "Response-size penalty", "elasticity": "Elasticity penalty"}
KIND_STYLE = {"stress": (st.COLORS["stress"], "-", "o"), "jacobian": (st.COLORS["val"], (0, (4, 2)), "s"),
              "weight_decay": (st.COLORS["val"], (0, (1, 1.5)), "D"), "response": (st.COLORS["other"], "-", "^"),
              "elasticity": (st.COLORS["other2"], (0, (4, 2)), "v")}
ARM = [("{f}/none", "No penalty"), ("{f}/stress", "Stress penalty"), ("{f}/jacobian", "Jacobian penalty"),
       ("{f}/weight_decay", "Weight decay"), ("{f}/response", "Response-size penalty"),
       ("{f}/elasticity", "Elasticity penalty"), ("{f}/augment", "Extreme augmentation"),
       ("mclstm", "MC-LSTM"), ("hybrid", "Hybrid conceptual")]


def _exp(R: Results, name: str | None):
    found = {p.parent.name: p.parent for p in R.glob("remedy")}
    if not found:
        return None
    return found.get(name) or found[sorted(found)[0]]


def panel_a(ax, folder, fam):
    t = pd.read_csv(folder / "tradeoff.csv")
    t = t[t["family"] == fam].groupby(["kind", "mult"])[["val_nse", "ood_error"]].mean().reset_index()
    none = t[t["kind"] == "none"]
    ends = []
    for k, lab in KIND.items():
        q = t[t["kind"] == k].sort_values("mult")
        if q.empty:
            continue
        col, ls, mk = KIND_STYLE[k]
        xs = np.r_[none["val_nse"].values, q["val_nse"].values]
        ys = np.r_[none["ood_error"].values, q["ood_error"].values]
        ax.plot(xs, ys, color=col, ls=ls, lw=1.2 if k == "stress" else 0.9, zorder=3 if k == "stress" else 2)
        ax.plot(q["val_nse"], q["ood_error"], mk, color=col, ms=3.6 if k == "stress" else 3.0, ls="none",
                mfc=col if k == "stress" else "white", mew=0.8, zorder=4)
        ends.append((q["val_nse"].values[-1], q["ood_error"].values[-1], lab, col))
    if len(none):
        ax.plot(none["val_nse"], none["ood_error"], "*", color="black", ms=7, ls="none", zorder=5)
        ax.annotate("no penalty", (none["val_nse"].values[0], none["ood_error"].values[0]), xytext=(5, 4),
                    textcoords="offset points", fontsize=st.SIZES[1])
    for x, y, lab, col in sorted(ends, key=lambda e: e[1]):
        ax.annotate(lab, (x, y), xytext=(4, 0), textcoords="offset points", fontsize=st.SIZES[2], color=col,
                    va="center")
    ax.set_xlabel("Validation NSE")
    ax.set_ylabel("Out-of-distribution error, 1 − NSE")
    ax.set_title("Stronger penalties, from weight 0.01 to 10")
    ax.margins(0.12)


def panel_b(ax, folder, fam, res):
    a = pd.read_csv(folder / "arms.csv")
    rows = [(k.format(f=fam), lab) for k, lab in ARM if k.format(f=fam) in set(a["arm"])]
    scen = sorted(a["scenario"].unique())
    marks = ["o", "s", "^", "D", "v"]
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        q = a[a["arm"] == k]
        col = st.COLORS["stress"] if k.endswith("/stress") else st.COLORS["val"]
        for j, sc in enumerate(scen):
            v = q.loc[q["scenario"] == sc, "median_ood_error"]
            if len(v):
                ax.plot(v.values[0], y, marks[j % len(marks)], color=col, mfc="white", mew=0.8, ms=3.4, ls="none",
                        label=sc if i == 0 else None, zorder=3)
        if len(q):
            m = q["median_ood_error"].mean()
            ax.plot([m, m], [y - 0.3, y + 0.3], color=col, lw=2.0, zorder=2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Median out-of-distribution error, 1 − NSE")
    red = []
    for p in (res or {}).get("families", {}).get(fam, {}).get("per_scenario", {}).values():
        red.append(p["reduction"]["est"])
    if red:
        r = float(np.mean(red))
        ax.set_title(f"Stress training {'lowers' if r > 0 else 'does not lower'} error, {r:+.0%}")
    else:
        ax.set_title("Final arms, five seeds each")
    ax.legend(loc="lower right", title="scenario", title_fontsize=st.SIZES[2], handletextpad=0.2)
    ax.margins(x=0.15)


def make(R: Results, experiment: str | None = None, family: str = "lstm"):
    import json
    import matplotlib.pyplot as plt
    st.apply()
    fig, axes = plt.subplots(1, 2, figsize=(st.WIDTH, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.subplots_adjust(left=0.1, right=0.98, wspace=0.75)
    folder = _exp(R, experiment)
    if folder is None:
        st.empty(axes[0]); st.empty(axes[1])
    else:
        res = json.loads((folder / "remedy_result.json").read_text()) if (folder / "remedy_result.json").exists() else {}
        panel_a(axes[0], folder, family) if (folder / "tradeoff.csv").exists() else st.empty(axes[0])
        panel_b(axes[1], folder, family, res) if (folder / "arms.csv").exists() else st.empty(axes[1])
    for ax, s, dx in zip(axes, "ab", (-0.25, -0.62)):
        st.letter(ax, s, dx=dx)
    st.standin(fig, R)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--experiment", default="synthetic_lstm")
    ap.add_argument("--family", default="lstm")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    print(st.save(make(Results(a.results), a.experiment, a.family), a.out, "fig5"))


if __name__ == "__main__":
    main()
