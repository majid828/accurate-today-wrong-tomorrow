"""Fig. 3: beyond seeds of one configuration, and on real systems.

a, synthetic model zoo (Phase 3a): delta rho of S (and S_nm, S_P) against validation NSE at zoo,
architecture and ensemble level, and of the ensemble score against deep-ensemble disagreement;
b, CAMELS-US (Gate 2): delta rho of S against validation NSE in each split, for 40 seeds and for the 50-model
zoo where run; dashed, the H2 threshold of 0.2; c, CAMELS-US, the stress score against each other label-free
score, per split (cell: delta rho; star: Holm-adjusted p < 0.05); d, electricity demand (Gate 3): delta rho of
S and of the heat-only S_heat against validation NSE, per shift and level.

Reads zoo/synthetic/zoo_result.json, camels/gate2/{gate2_decision.json, gate2_comparisons.csv},
camels/zoo_*/zoo_result.json and power/gate3/gate3_decision.json.
    python -m figures.fig3_real [--results results] [--out paper/figures]
"""
from __future__ import annotations

import argparse

import numpy as np

from figures import style as st
from figures.layout import Results

H2 = 0.2
SPLITS = [("dsst", "Warmer, drier years"), ("humid_arid", "Humid to arid basins"), ("extremes", "Years with extremes"),
          ("prepost", "Later years")]
BASE = [("water_balance", "Water balance"), ("input_gradient", "Input gradient"), ("elasticity", "Elasticity"),
        ("mc_dropout", "MC dropout"), ("ensemble_deviation", "Seed-median distance"), ("aline", "ALine-D")]
LEVELS = [("seed", "seeds"), ("zoo", "zoo"), ("architecture", "architectures")]


def _int(ax, y, r, color, marker, filled=True, label=None):
    if isinstance(r, dict) and "est" in r:
        st.interval(ax, y, r["est"], *r["ci"], color, marker, filled=filled, label=label)
        return r
    return None


def _axes(ax, labels, xlabel, threshold=True):
    st.zero_line(ax)
    if threshold:
        st.zero_line(ax, H2, dashed=True)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1])
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)


def panel_a(ax, R):
    z = R.json("zoo_synthetic")
    rows = []
    for key, lab in (("zoo", f"Zoo, {z.get('models', '')} models"), ("architecture", "Architectures")):
        if key in z:
            rows.append((lab, z[key].get("S_vs_val"), z[key].get("Snm_vs_val_claim_shifts"), z[key].get("SP_vs_val")))
    e = z.get("ensemble_H1b", {})
    if e:
        rows.append(("Ensembles", e.get("S_ens_vs_val"), None, None))
        rows.append(("Ensembles vs\ndisagreement", e.get("S_ens_vs_disagreement"), None, None))
    better = 0
    for i, (lab, s, nm, sp) in enumerate(rows):
        y = len(rows) - 1 - i
        r = _int(ax, y + 0.2, s, st.COLORS["stress"], "o", label="$S$" if i == 0 else None)
        _int(ax, y, sp, st.COLORS["stress_light"], "s", filled=False, label="$S_P$" if i == 0 else None)
        _int(ax, y - 0.2, nm, st.COLORS["val"], "^", label="$S_{nm}$" if i == 0 else None)
        better += bool(r) and r["ci"][0] > 0
    _axes(ax, [r[0] for r in rows], r"$\Delta\rho$ against validation NSE", threshold=False)
    ax.set_title(f"Synthetic zoo: stress score ahead\nat {better} of {len(rows)} levels")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=3, columnspacing=1.0, handletextpad=0.3)


def panel_b(ax, R):
    g = R.json("gate2")["splits"]
    zoo = {k.replace("zoo_", ""): v for k, v in R.jsons("zoo_camels").items()} if R.has("zoo_camels") else {}
    rows = [(k, lab) for k, lab in SPLITS if k in g or k in zoo]
    held = 0
    for i, (k, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        if k in g:
            _int(ax, y + 0.13, g[k].get("S_vs_val"), st.COLORS["stress"], "o", label="40 seeds" if i == 0 else None)
            held += bool(g[k].get("H2"))
        if k in zoo:
            _int(ax, y - 0.13, zoo[k].get("zoo", {}).get("S_vs_val"), st.COLORS["stress"], "D", filled=False,
                 label="50-model zoo")
    _axes(ax, [lab for _, lab in rows], r"$\Delta\rho$ against validation NSE")
    ax.set_title(f"CAMELS-US: H2 holds\nin {held} of {len(rows)} splits")
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax.legend(uniq.values(), uniq.keys(), loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2,
              handletextpad=0.3)


def panel_c(ax, R, fig):
    g = R.json("gate2")["splits"]
    cols = [(k, lab) for k, lab in SPLITS if k in g]
    rows = [(b, lab) for b, lab in BASE if any(f"S_vs_{b}" in g[k] for k, _ in cols)]
    M = np.full((len(rows), len(cols)), np.nan)
    sig = np.zeros_like(M, bool)
    holm = {}
    if R.has("gate2_comparisons"):
        c = R.csv("gate2_comparisons")
        holm = {(r.split, r.comparison): r.p_holm for r in c.itertuples()}
    for i, (b, _) in enumerate(rows):
        for j, (k, _) in enumerate(cols):
            r = g[k].get(f"S_vs_{b}")
            if isinstance(r, dict) and "est" in r:
                M[i, j] = r["est"]
                p = holm.get((k, f"S vs {b}"), np.nan)
                sig[i, j] = st.finite(p) and p < 0.05
    lim = max(0.5, float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 0.5)
    im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(M[i, j]):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}" + ("*" if sig[i, j] else ""), ha="center", va="center", fontsize=st.SIZES[2],
                        color="white" if abs(v) > 0.6 * lim else "black")
            else:
                ax.text(j, i, "n.a.", ha="center", va="center", fontsize=st.SIZES[2], color="#8a8a8a")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([lab.replace(" ", "\n", 1) for _, lab in cols], fontsize=st.SIZES[2])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(r"$\Delta\rho$, stress minus baseline", fontsize=st.SIZES[1])
    cb.ax.tick_params(labelsize=st.SIZES[2])
    cb.set_ticks([-lim, 0, lim])
    cb.set_ticklabels([f"{-lim:.1f}", "0", f"{lim:.1f}"])
    ax.set_title("CAMELS-US: stress score against\nother label-free scores", pad=9)
    st.note(ax, "* Holm-adjusted p < 0.05", x=0.0, y=-0.3, va="top")


def panel_d(ax, R):
    g = R.json("gate3")
    rows = []
    for shift, slab in (("extreme_seasons", "Seasons"), ("held_out_regions", "Regions")):
        for lev, llab in LEVELS:
            if lev in g.get(shift, {}):
                rows.append((f"{slab}, {llab}", g[shift][lev]))
    held = 0
    for i, (lab, r) in enumerate(rows):
        y = len(rows) - 1 - i
        _int(ax, y + 0.13, r.get("S_vs_val"), st.COLORS["stress"], "o", label="$S$" if i == 0 else None)
        _int(ax, y - 0.13, r.get("S_heat_vs_val"), st.COLORS["stress_light"], "^", filled=False,
             label="$S_{heat}$")
        held += bool(r.get("H2"))
    _axes(ax, [lab for lab, _ in rows], r"$\Delta\rho$ against validation NSE")
    ax.set_title(f"Electricity demand: H2 holds\nat {held} of {len(rows)} levels")
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax.legend(uniq.values(), uniq.keys(), loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2,
              handletextpad=0.3)
    verdict = "pass" if g.get("gate3_pass") else "fail"
    claim = g.get("claim")
    st.note(ax, f"Gate 3: {verdict}" + (f"; claim {claim}." if claim else "."), x=0.0, y=-0.36)


def make(R: Results):
    import matplotlib.pyplot as plt
    st.apply()
    fig, axes = plt.subplots(2, 2, figsize=(st.WIDTH, 5.6), gridspec_kw=dict(width_ratios=[1, 1]))
    fig.subplots_adjust(left=0.2, right=0.985, wspace=0.95, hspace=1.0, bottom=0.12)
    panel_a(axes[0, 0], R) if R.has("zoo_synthetic") else st.empty(axes[0, 0])
    panel_b(axes[0, 1], R) if R.has("gate2") else st.empty(axes[0, 1])
    panel_c(axes[1, 0], R, fig) if R.has("gate2") else st.empty(axes[1, 0])
    panel_d(axes[1, 1], R) if R.has("gate3") else st.empty(axes[1, 1])
    for ax, s in zip(axes.flat, "abcd"):
        st.letter(ax, s, dx=-0.62)
    st.standin(fig, R)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    print(st.save(make(Results(a.results)), a.out, "fig3"))


if __name__ == "__main__":
    main()
