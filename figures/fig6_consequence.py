"""Fig. 6: model choice changes the projected sign of change.

a, synthetic catchments (known truth): share of catchment-shift pairs where the projected change in mean
flow, low flow (Q5) and high flow (Q95) has the true sign, for the mean of five seeds chosen by stress, by
accuracy, the all-seed ensemble, the stress-weighted ensemble and the stress-trained model; grey bar, the
5th to 95th percentile of random fives; b, CAMELS-US hindcasts, the same for low flow against the observed
change, in basins where that change is significant (block bootstrap), per split.

Reads consequence/synthetic/consequence_synthetic.json and consequence/camels/consequence_<split>.json.
    python -m figures.fig6_consequence [--results results] [--out paper/figures]
"""
from __future__ import annotations

import argparse

from figures import style as st
from figures.layout import Results

STATS = [("mean", "Mean"), ("Q5", "Low (Q5)"), ("Q95", "High (Q95)")]
RULES = [("stress_top5", "Five by stress", st.COLORS["stress"], "o", True),
         ("accuracy_top5", "Five by accuracy", st.COLORS["val"], "s", True),
         ("ensemble", "All seeds", st.COLORS["other"], "D", False),
         ("stress_weighted", "Stress-weighted", st.COLORS["stress_light"], "^", False),
         ("remedy", "Stress-trained", st.COLORS["other2"], "v", False)]
SPLIT = {"dsst": "Warmer, drier\nyears", "humid_arid": "Humid to\narid", "extremes": "Extremes",
         "prepost": "Later\nyears"}


def _cats(ax, groups, labels):
    """groups: list of score dicts (one per x position)."""
    from matplotlib.patches import Rectangle
    present = [r for r in RULES if any(isinstance(g.get(r[0]), dict) for g in groups)]
    off = {r[0]: (i - (len(present) - 1) / 2) * 0.13 for i, r in enumerate(present)}
    for x, g in enumerate(groups):
        rnd = g.get("random5")
        if isinstance(rnd, dict):
            ax.add_patch(Rectangle((x - 0.4, rnd["p05"]), 0.8, rnd["p95"] - rnd["p05"], color=st.COLORS["null"], lw=0,
                                   zorder=1, label="random fives, 5–95%" if x == 0 else None))
        if not g.get("pairs"):
            ax.text(x, 0.1, "n.d.", ha="center", va="center", fontsize=st.SIZES[2], color="#8a8a8a")
        for key, lab, col, mk, fill in present:
            r = g.get(key)
            if isinstance(r, dict):
                ax.plot(x + off[key], r["sign_accuracy"], mk, color=col, mfc=col if fill else "white", mew=0.9,
                        ms=4.2, ls="none", zorder=3, label=lab if x == 0 or not any(
                            isinstance(gg.get(key), dict) for gg in groups[:x]) else None)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels, fontsize=st.SIZES[2])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(-0.03, 1.05)
    ax.axhline(0.5, color=st.COLORS["line"], lw=0.7, ls=(0, (3, 2)), zorder=0)
    ax.set_ylabel("Share with the right sign")


def panel_a(ax, R):
    c = R.json("consequence_synthetic")["stats"]
    groups = [c.get(k, {}) for k, _ in STATS]
    _cats(ax, groups, [f"{lab}\n{g.get('pairs', 0)} pairs" for (_, lab), g in zip(STATS, groups)])
    q = c.get("Q5", {})
    if isinstance(q.get("stress_top5"), dict):
        ax.set_title(f"Synthetic truth: stress-chosen models\nget the low-flow sign right in "
                     f"{q['stress_top5']['sign_accuracy']:.0%}")
    else:
        ax.set_title("Synthetic truth")



def panel_b(ax, R):
    js = R.jsons("consequence_camels")
    splits = [k for k in SPLIT if f"consequence_{k}" in js] + sorted(k.replace("consequence_", "") for k in js
                                                                    if k.replace("consequence_", "") not in SPLIT)
    groups = [js[f"consequence_{k}"]["stats"].get("Q5", {}) for k in splits]
    _cats(ax, groups, [f"{SPLIT.get(k, k)}\n{g.get('significant_basins', 0)} basins" for k, g in zip(splits, groups)])
    sig = [g.get("stress_vs_accuracy", {}) for g in groups]
    better = sum(1 for s in sig if s and s.get("ci", [0])[0] > 0)
    ax.set_title(f"CAMELS-US low-flow hindcasts: stress\nahead in {better} of {len(groups)} splits")


def make(R: Results):
    import matplotlib.pyplot as plt
    st.apply()
    fig, axes = plt.subplots(1, 2, figsize=(st.WIDTH, 3.1), gridspec_kw=dict(width_ratios=[1, 1]))
    fig.subplots_adjust(left=0.1, right=0.98, wspace=0.42, bottom=0.3)
    panel_a(axes[0], R) if R.has("consequence_synthetic") else st.empty(axes[0])
    panel_b(axes[1], R) if R.has("consequence_camels") else st.empty(axes[1])
    hs = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(lab, h)
    if hs:
        fig.legend(hs.values(), hs.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                   handletextpad=0.3, columnspacing=1.4)
    for ax, s in zip(axes, "ab"):
        st.letter(ax, s, dx=-0.25)
    st.standin(fig, R)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    print(st.save(make(Results(a.results)), a.out, "fig6"))


if __name__ == "__main__":
    main()
