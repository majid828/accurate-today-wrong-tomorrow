"""Fig. 4: why accuracy cannot see the failure.

a, 200 linear models fitted to one band-limited training input: validation NSE against error under the
shifted input; equally accurate models (within 0.02 of the best) in blue; b, among the equally accurate
models, the share of the variance of shifted error carried by each term of Proposition 2 (gain, frequencies
the training input excited, frequencies it did not); dashed, H3's threshold of one half; c, local certificates
of LSTMs and Transformers at placements that pass the linearity check, against the worst error found by
derivative-free search (the certificate is a lower bound: points lie on or below the line).

Reads theory/linear_suite.{csv,json} and theory/certificates_<family>.csv.
    python -m figures.fig4_theory [--results results] [--out paper/figures]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from figures import style as st
from figures.layout import Results

TERMS = [("gain", "Gain"), ("in_support", "Excited"), ("off_support", "Unexcited")]
FAMILY = {"lstm": "LSTM", "transformer": "Transformer", "s4d": "S4D", "tcn": "TCN", "mlp": "Lagged MLP"}
FAM_STYLE = [("o", True), ("s", False), ("^", False), ("D", False), ("v", False)]


def panel_a(ax, R):
    d = R.csv("linear_suite")
    k = d["equally_accurate"].astype(bool)
    ax.plot(d.loc[~k, "validation_nse"], d.loc[~k, "ood_mse"], "o", ms=2.6, color=st.COLORS["null"], ls="none",
            label="less accurate", zorder=2)
    ax.plot(d.loc[k, "validation_nse"], d.loc[k, "ood_mse"], "o", ms=2.8, color=st.COLORS["stress"], ls="none",
            alpha=0.8, label="equally accurate", zorder=3)
    e_all = d["ood_mse"][d["ood_mse"] > 0]
    if len(e_all) and e_all.max() / e_all.min() > 20:          # log only where the spread needs it
        from matplotlib.ticker import FuncFormatter
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Validation NSE")
    ax.set_ylabel("Shifted-input error (MSE)")
    e = d.loc[k, "ood_mse"]
    ratio = float(e.max() / e.min()) if len(e) and e.min() > 0 else np.nan
    ax.set_title(f"Equal accuracy, a {ratio:.1f}-fold\nrange of shifted error" if st.finite(ratio)
                 else "Linear models")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.25), ncol=1, handletextpad=0.2)
    ax.margins(x=0.05)


def panel_b(ax, R):
    j = R.json("linear_suite_json")
    share = j["variance_share"]
    vals = [share[t] for t, _ in TERMS]
    cols = [st.COLORS["null"], st.COLORS["stress_light"], st.COLORS["stress"]]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=cols, height=0.6, edgecolor=[st.COLORS["val"], st.COLORS["stress"], st.COLORS["stress"]],
            lw=0.8)
    for yi, v in zip(y, vals):
        ax.text(max(v, 0) + 0.03, yi, f"{v:.2f}", ha="left", va="center", fontsize=st.SIZES[2])
    ax.axvline(0.5, color=st.COLORS["line"], lw=0.8, ls=(0, (3, 2)))
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in TERMS])
    ax.set_xlabel("Share of variance\nof shifted error")
    ax.set_xlim(min(0, min(vals) - 0.05), max(1.0, max(vals)) + 0.25)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"Unexcited frequencies\ncarry {share['off_support']:.0%} of the spread")


def panel_c(ax, R):
    files = R.glob("certificates")
    lo, hi, conf, n = np.inf, 0.0, [], 0
    for (mk, fill), f in zip(FAM_STYLE, files):
        fam = f.stem.replace("certificates_", "")
        d = pd.read_csv(f)
        q = d[d["qualifies"].astype(bool) & np.isfinite(d["W_search"])]
        n += len(q)
        if not len(q):
            continue
        conf.append(q["confirmed"].astype(bool).values)
        lab = f"{FAMILY.get(fam, fam)}, {d['qualifies'].mean():.0%} qualify"
        ax.plot(q["W_search"], q["C"], mk, ms=3.2, color=st.COLORS["stress"], mfc=st.COLORS["stress"] if fill else "white",
                mew=0.8, ls="none", alpha=0.8, label=lab)
        lo = min(lo, q["W_search"].min(), q["C"][q["C"] > 0].min() if (q["C"] > 0).any() else np.inf)
        hi = max(hi, q["W_search"].max(), q["C"].max())
    if not np.isfinite(lo):
        st.empty(ax, "no qualifying placements")
        return
    lim = (0, hi * 1.08)
    ax.plot(lim, lim, color=st.COLORS["line"], lw=0.8, zorder=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Worst error found by search")
    ax.set_ylabel("Certified lower bound")
    share = float(np.concatenate(conf).mean()) if conf else np.nan
    ax.set_title(f"Certificates hold at {share:.0%}\nof {n} placements")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.25), ncol=1, handletextpad=0.2)


def make(R: Results):
    import matplotlib.pyplot as plt
    st.apply()
    fig, axes = plt.subplots(1, 3, figsize=(st.WIDTH, 2.9), gridspec_kw=dict(width_ratios=[1.1, 0.8, 1.1]))
    fig.subplots_adjust(left=0.1, right=0.975, wspace=0.8, bottom=0.3, top=0.82)
    panel_a(axes[0], R) if R.has("linear_suite") else st.empty(axes[0])
    panel_b(axes[1], R) if R.has("linear_suite_json") else st.empty(axes[1])
    panel_c(axes[2], R) if R.has("certificates") else st.empty(axes[2])
    for ax, s in zip(axes, "abc"):
        st.letter(ax, s, dx={"a": -0.38, "b": -0.5, "c": -0.3}[s])
    st.standin(fig, R)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    print(st.save(make(Results(a.results)), a.out, "fig4"))


if __name__ == "__main__":
    main()
