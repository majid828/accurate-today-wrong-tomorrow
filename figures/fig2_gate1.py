"""Fig. 2: Gate 1 on the 100 synthetic catchments.

a, advantage of the stress score over validation NSE (delta rho, with its interval at the registered level)
for each configuration, for S, the precipitation-only S_P and the reduced S_nm (S1 and S2 pooled);
b, within-pair rank correlations with future NSE, stress score against validation NSE, every
catchment-shift pair of the regional configurations; c, the stress score against the other label-free
scores (Holm-adjusted); d, future NSE of five seeds chosen by stress minus five chosen by accuracy and minus
random fives, per catchment-shift pair.

Reads gate1/primary/{gate1_decision.json, gate1_pairs.csv} and gate1/secondary/{comparisons.csv, selections.csv}.
    python -m figures.fig2_gate1 [--results results] [--out paper/figures]
"""
from __future__ import annotations

import argparse

import numpy as np

from figures import style as st
from figures.layout import Results

GROUPS = [("gate1_regional_A", "Regional, 64 units"), ("gate1_regional_B", "Regional, 128 units"),
          ("gate1_local_A", "Local, 64 units"), ("gate1_local_B", "Local, 128 units")]
BASELINES = [("S vs water_balance", "Water-balance error"), ("S vs input_gradient", "Input-gradient norm"),
             ("S vs elasticity", "Elasticity plausibility"), ("S vs ensemble_deviation", "Distance from seed median"),
             ("S_P vs validation NSE", "$S_P$ against validation NSE")]
ALPHA = 0.05


def panel_a(ax, R):
    d = R.json("gate1_decision")
    rows = [(k, lab) for k, lab in GROUPS if k in d["groups"]]
    n_better = 0
    for i, (k, lab) in enumerate(rows):
        g = d["groups"][k]
        y = len(rows) - 1 - i
        st.interval(ax, y + 0.22, g["delta_rho"], *g["ci"], st.COLORS["stress"], "o", label="$S$" if i == 0 else None)
        st.interval(ax, y, g["delta_rho_SP"], *g["ci_SP"], st.COLORS["stress_light"], "s", filled=False,
                    label="$S_P$, rain tests only" if i == 0 else None)
        st.interval(ax, y - 0.22, g["claimA_delta_rho_Snm_S1S2"], *g["claimA_ci"], st.COLORS["val"], "^",
                    label="$S_{nm}$, shift-paired tests out" if i == 0 else None)
        n_better += g["ci"][0] > 0
    st.zero_line(ax)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(r"Advantage over validation NSE, $\Delta\rho$")
    lev = int(round(100 * d.get("level", 0.95) * 10)) / 10
    ax.set_title(f"Stress score beats validation NSE\nin {n_better} of {len(rows)} configurations")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=3, columnspacing=0.9, handletextpad=0.3)
    verdict = d.get("decisions", {}).get("gate1_regional", {}).get("verdict")
    if verdict:
        st.note(ax, f"Registered rule, regional models: {verdict}. Intervals at {lev:g}%.", x=0.0, y=-0.36)


def panel_b(ax, R):
    p = R.csv("gate1_pairs")
    p = p[p["group"].isin(["gate1_regional_A", "gate1_regional_B"])]
    for g, fill, lab in (("gate1_regional_A", True, "64 units"), ("gate1_regional_B", False, "128 units")):
        q = p[p["group"] == g]
        if len(q):
            ax.plot(q["rho_val"], q["rho_S"], "o", ms=2.6, ls="none", color=st.COLORS["stress"],
                    mfc=st.COLORS["stress"] if fill else "white", mew=0.6, alpha=0.55, label=lab)
    ax.plot([-1, 1], [-1, 1], color=st.COLORS["line"], lw=0.8, zorder=1)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\rho$ with future NSE, validation NSE")
    ax.set_ylabel(r"$\rho$ with future NSE, stress score")
    share = float(np.mean(p["rho_S"] > p["rho_val"])) if len(p) else np.nan
    ax.set_title(f"Stress score ranks seeds better\nin {share:.0%} of catchment–shift pairs")
    ax.legend(loc="lower right", handletextpad=0.2)


def panel_c(ax, R):
    c = R.csv("gate1_comparisons")
    groups = [g for g, _ in GROUPS[:2] if g in set(c["group"])]
    rows = [(k, lab) for k, lab in BASELINES if k in set(c["comparison"])]
    beat = 0
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        ok = []
        for j, g in enumerate(groups):
            r = c[(c["group"] == g) & (c["comparison"] == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            sig = r["p_holm"] < ALPHA and r["est"] > 0
            ok.append(sig)
            st.interval(ax, y + (0.14 if j == 0 else -0.14), r["est"], *st.ci(r["ci"]), st.COLORS["stress"],
                        "o" if j == 0 else "s", filled=bool(sig))
        beat += bool(ok) and all(ok)
    st.zero_line(ax)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(r"Advantage of the stress score, $\Delta\rho$")
    ax.set_title(f"Stress score ahead in {beat} of {len(rows)}\ncomparisons after Holm correction")
    st.note(ax, "Circles 64 units, squares 128 units; filled where the\nHolm-adjusted p < 0.05.", x=0.0, y=-0.3)


def panel_d(ax, R):
    s = R.csv("gate1_selections")
    s = s[s["group"] == "gate1_regional_A"] if "gate1_regional_A" in set(s["group"]) else s
    shifts = sorted(s["shift"].unique())
    rng = np.random.default_rng(0)
    for j, (col, lab, colr) in enumerate((("nse_accuracy5", "minus five by accuracy", st.COLORS["stress"]),
                                          ("nse_random5_mean", "minus random fives (mean)", st.COLORS["val"]))):
        for i, sh in enumerate(shifts):
            q = s[s["shift"] == sh]
            dv = (q["nse_stress5"] - q[col]).dropna().values
            x = i + (-0.17 if j == 0 else 0.17)
            ax.plot(x + rng.uniform(-0.07, 0.07, len(dv)), dv, "o", ms=2.2, color=colr, alpha=0.35, ls="none",
                    zorder=2)
            if len(dv):
                ax.plot([x - 0.11, x + 0.11], [np.median(dv)] * 2, color=colr, lw=2.0, zorder=3,
                        label=lab if i == 0 else None)
    st.zero_line(ax, 0, vertical=False)
    ax.set_xticks(range(len(shifts)))
    ax.set_xticklabels(shifts)
    ax.set_xlim(-0.6, len(shifts) - 0.4)
    ax.set_ylabel("Difference in future NSE\nof the five-seed mean")
    med = float(np.nanmedian(s["nse_stress5"] - s["nse_accuracy5"])) if len(s) else np.nan
    verb = "beat" if med > 0 else "do not beat"
    ax.set_title(f"Five seeds chosen by stress {verb}\nfive chosen by accuracy")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncol=1, handletextpad=0.3)
    ax.margins(y=0.1)


def make(R: Results):
    import matplotlib.pyplot as plt
    st.apply()
    fig, axes = plt.subplots(2, 2, figsize=(st.WIDTH, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    fig.subplots_adjust(left=0.215, right=0.955, wspace=0.62, hspace=1.0, bottom=0.12)
    for ax, key, f in ((axes[0, 0], "gate1_decision", panel_a), (axes[0, 1], "gate1_pairs", panel_b),
                       (axes[1, 0], "gate1_comparisons", panel_c), (axes[1, 1], "gate1_selections", panel_d)):
        f(ax, R) if R.has(key) else st.empty(ax)
    for ax, s, dx in zip(axes.flat, "abcd", (-0.3, -0.45, -0.3, -0.45)):
        st.letter(ax, s, dx=dx)
    st.standin(fig, R)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    print(st.save(make(Results(a.results)), a.out, "fig2"))


if __name__ == "__main__":
    main()
