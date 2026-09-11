"""
Parameter-influence (sensitivity) bar chart from the surrogate's ARD-RBF
lengthscales.  Relevance is taken as 1/lengthscale: a short lengthscale means
the log-likelihood varies fast with that coefficient (influential); a long one
means the data barely sees it.  Source: viz/artifacts/<param_set>/summary.json.

Defaults to the richest available set (near_wall4 if present, else a1_betaStar).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from _common import load_summary, have, set_style, save, plt, FS


def pick_default():
    for ps in ("near_wall4", "all11", "a1_betaStar"):
        if have(ps):
            return ps
    return "a1_betaStar"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("param_set", nargs="?", default=None)
    args = parser.parse_args()
    param_set = args.param_set or pick_default()

    if not have(param_set):
        print(f"  no artifacts for {param_set}; run run_calibration.py first")
        return

    set_style()
    meta = load_summary(param_set)
    names = meta["names"]
    ls = np.array([meta["surrogate"]["ard_lengthscales"][n] for n in names])
    relevance = 1.0 / ls
    relevance = relevance / relevance.max()         # normalise to the top driver

    order = np.argsort(relevance)
    fig, ax = plt.subplots(figsize=(7.0, 0.62 * len(names) + 2.2))
    y = np.arange(len(names))
    FS.barh(ax, y, relevance[order], 0.42, color=FS.SLOT_BLUE)
    # An inert coefficient has relevance zero and so draws no bar at all.
    # Stub it on the axis, or "the data never sees it" is indistinguishable
    # from "this row is missing", and inertness is the finding here.
    for yi, r in zip(y, relevance[order]):
        if r <= 1e-6:
            ax.barh([yi], [0.016], 0.42, color=FS.SLOT_BLUE, alpha=0.6,
                    edgecolor=FS.SURFACE, linewidth=1.0, zorder=2)
    for yi, r, l in zip(y, relevance[order], ls[order]):
        ax.text(max(r, 0.016) + 0.018, yi,
                f"{r:.2f}   lengthscale {l:,.2f}",
                va="center", fontsize=8, color=FS.SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels(np.array(names)[order])
    ax.set_xlabel("normalised relevance,  1 / ARD lengthscale")
    ax.set_xlim(0, 1.34)
    ax.yaxis.grid(False)
    ax.set_title(f"Which coefficients the channel $C_f$ data constrains "
                 f"({param_set})\n"
                 "a longer bar means the likelihood moves faster with that "
                 "coefficient",
                 color=FS.INK, loc="left", pad=10)
    save(fig, f"sensitivity_{param_set}.png")


if __name__ == "__main__":
    main()
