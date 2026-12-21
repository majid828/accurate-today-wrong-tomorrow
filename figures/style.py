"""One look for every figure: full page width (183 mm), three type sizes, open frames, PNG at 400 dpi.

Plain matplotlib, so the scripts run on any machine. Colours: the stress score is the one saturated blue;
validation NSE is grey; other baselines are muted; the two example seeds of Fig. 1 are orange (solid) and
teal (dashed); the alarm red is not used for any series.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402

WIDTH = 7.2                          # inches, a full page width
SIZES = (9, 8, 7)                    # titles and labels, legends and notes, ticks
COLORS = dict(stress="#1b4f8a", stress_light="#7fa6d1", val="#6b6b6b", other="#9c7a3c", other2="#6a8f5a",
              seed_a="#c2571a", seed_b="#1f7a85", truth="#111111", null="#cfcfcf", line="#9a9a9a")
MARKERS = dict(S="o", SP="s", Snm="^", seed="o", zoo="D", architecture="s")


def apply():
    base, mid, small = SIZES
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "legend.frameon": False, "legend.handlelength": 1.4, "axes.titlelocation": "left",
        "axes.titleweight": "normal", "axes.titlepad": 4, "lines.linewidth": 1.2, "lines.markersize": 4.5,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42})


def letter(ax, s: str, dx: float = -0.2, dy: float = 1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=SIZES[0] + 1, fontweight="bold", va="bottom", ha="left")


def note(ax, text: str, x: float = 0.02, y: float = 0.98, ha: str = "left", va: str = "top", **kw):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=SIZES[1], color="#555555", ha=ha, va=va, **kw)


def standin(fig, results):
    if results.standin:
        fig.text(0.99, -0.01, "stand-in data", ha="right", va="top", fontsize=SIZES[2], color="#b0b0b0")


def empty(ax, text: str = "not yet computed"):
    """A panel whose results do not exist yet: a labelled empty box, so the layout can still be checked."""
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#d0d0d0"); s.set_linestyle((0, (3, 3)))
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=SIZES[1], color="#8a8a8a")


def interval(ax, y, est, lo, hi, color, marker="o", filled=True, size=4.5, lw=1.2, label=None, z=3):
    """A horizontal estimate with its interval at height y."""
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.plot([est], [y], marker=marker, ms=size, color=color, mfc=color if filled else "white", mew=1.0,
            ls="none", zorder=z + 1, label=label)


def zero_line(ax, x: float = 0.0, vertical: bool = True, dashed: bool = False):
    kw = dict(color=COLORS["line"], lw=0.8, ls=(0, (3, 2)) if dashed else "-", zorder=1)
    (ax.axvline if vertical else ax.axhline)(x, **kw)


def ci(v) -> tuple[float, float]:
    """[lo, hi] from a list or a JSON-in-CSV string."""
    if isinstance(v, str):
        import json
        v = json.loads(v)
    return float(v[0]), float(v[1])


def save(fig, out: Path, name: str) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p)
    return p


def finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False
