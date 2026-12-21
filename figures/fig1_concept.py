"""Fig. 1b-e: two equally accurate seeds, and the spread across seeds in every catchment.

b, response of the two seeds (exemplar.py's choice) to a small rain pulse, per unit of pulse; c, their
response to a warm spell (+3 C for 10 days); d, their streamflow in one year under shift S1, with the
observed flow; e, per catchment, the across-seed SD of S1 NSE against the coefficient of variation of the
water returned by a small pulse (regional configurations A and B, all seeds).

Reads gate1/exemplar.npz (b-d) and gate1/primary/gate1_scores.csv (e).
    python -m figures.fig1_concept [--results results] [--out paper/figures]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from figures import style as st
from figures.layout import Results

PULSE_DAYS, WARM_DAYS = 90, 90


def _seed(run: str) -> str:
    s = str(run)
    return f"seed {int(s.split('_seed')[1][:3])}" if "_seed" in s else s


def spread(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (g, b), d in scores.groupby(["group", "basin"]):
        t1 = d["T1_returned"].astype(float)
        cv = t1.std(ddof=1) / abs(t1.mean()) if abs(t1.mean()) > 0 else np.nan
        rows.append(dict(group=g, basin=b, sd_S1=d["nse_S1"].std(ddof=1), cv_returned=cv))
    return pd.DataFrame(rows)


def make(R: Results):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    st.apply()
    fig, axes = plt.subplots(2, 2, figsize=(st.WIDTH, 4.6))
    fig.subplots_adjust(left=0.13, right=0.96, wspace=0.45, hspace=0.62, top=0.86, bottom=0.1)
    (ax_b, ax_c), (ax_d, ax_e) = axes
    cols, dash = [st.COLORS["seed_a"], st.COLORS["seed_b"]], ["-", (0, (4, 2))]
    if R.has("exemplar"):
        z = np.load(R.path("exemplar"), allow_pickle=False)
        runs = [str(r) for r in z["runs"]]
        lab = [f"{_seed(r)}: validation NSE {z['val_nse'][i]:.3f}, S1 NSE {z['nse_S1'][i]:.2f}" for i, r in enumerate(runs)]
        if "pulse" in z.files:
            r = z["pulse"][:PULSE_DAYS] / float(z["pulse_alpha"])
            for i in range(2):
                ax_b.plot(np.arange(len(r)), r[:, i], color=cols[i], ls=dash[i], lw=1.3)
            st.zero_line(ax_b, 0, vertical=False)
            ax_b.set_xlabel("Days after the pulse")
            ax_b.set_ylabel("Response per unit pulse")
            ax_b.set_title("Response to a small rain pulse")
        else:
            st.empty(ax_b, "no pulse placement")
        if "warm" in z.files:
            w = z["warm"][:WARM_DAYS]
            ax_c.axvspan(0, 10, color="#eeeeee", zorder=0, lw=0)
            for i in range(2):
                ax_c.plot(np.arange(len(w)), w[:, i], color=cols[i], ls=dash[i], lw=1.3)
            st.zero_line(ax_c, 0, vertical=False)
            ax_c.set_xlabel("Days after the start of the spell")
            ax_c.set_ylabel("Response (mm per day)")
            ax_c.set_title("Response to a warm spell, +3 °C for 10 days")
        else:
            st.empty(ax_c, "no warm-spell placement")
        d = pd.to_datetime(z["dates"])
        h0, = ax_d.plot(d, z["obs_S1"], color=st.COLORS["truth"], lw=0.7)
        hs = [ax_d.plot(d, z["sim_S1"][:, i], color=cols[i], ls=dash[i], lw=1.0)[0] for i in range(2)]
        ax_d.set_ylabel("Streamflow (mm per day)")
        ax_d.set_title(f"One year under S1, catchment {z['basin']}")
        ax_d.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(10, 1, 4, 7)))
        ax_d.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax_d.set_ylim(bottom=0)
        ax_d.margins(x=0.01, y=0.06)
        fig.legend([h0] + hs, ["observed under S1"] + lab, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=3,
                   handlelength=2.0, columnspacing=1.0, fontsize=st.SIZES[2])
    else:
        for ax in (ax_b, ax_c, ax_d):
            st.empty(ax, "exemplar not yet computed")
    if R.has("gate1_scores"):
        sc = R.csv("gate1_scores")
        sp = spread(sc[sc["group"].str.contains("regional")])
        for g, fill in (("gate1_regional_A", True), ("gate1_regional_B", False)):
            q = sp[sp["group"] == g]
            if len(q):
                ax_e.plot(q["cv_returned"], q["sd_S1"], "o", ms=3.2, ls="none", color=st.COLORS["stress"],
                          mfc=st.COLORS["stress"] if fill else "white", mew=0.8, alpha=0.8,
                          label="64 units" if g.endswith("A") else "128 units")
        ax_e.set_xlabel("Across-seed CV of the water a pulse returns")
        ax_e.set_ylabel("Across-seed SD of S1 NSE")
        ax_e.set_title("Spread across seeds, every catchment")
        ax_e.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.1)
        ax_e.margins(0.06)
    else:
        st.empty(ax_e)
    for ax, s in zip(axes.flat, "bcde"):
        st.letter(ax, s, dx=-0.3, dy=1.1)
    st.standin(fig, R)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    print(st.save(make(Results(a.results)), a.out, "fig1bcde"))


if __name__ == "__main__":
    main()
