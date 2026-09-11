"""Figures for the cross-flow (channel to Couette) evidence package.

Reads the curated finding_numbers_corrected.json committed next to this
script, so the figures regenerate from the same file every quoted value traces
to and need no production run.

    python3 UQ-RANS_research/step2_couette/make_couette_figures.py
"""
import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "python"))

from UQ.figstyle import FigureStyle as FS
import matplotlib.pyplot as plt

FIGS = os.path.join(_HERE, "figures")
METHODS = ("standard", "tempered", "conformal")
# The rotation case the memo quotes for the localisation cost.
ROTATING_CASE = 15.0
COMPONENTS = ("uu", "vv", "ww", "uv", "uw", "vw")


def fig_crossflow(d, out):
    """Held-out Couette coverage, one panel per observation-sigma band."""
    level = d["config"]["level"]
    bands = sorted(d["cross_flow"]["bands"], key=float)

    fig, axes = plt.subplots(1, len(bands), figsize=(9.6, 4.2), sharey=True)
    for ax, band in zip(np.atleast_1d(axes), bands):
        rows = d["cross_flow"]["bands"][band]
        x = np.arange(len(rows))
        w = 0.78 / len(METHODS)
        for i, name in enumerate(METHODS):
            off = (i - (len(METHODS) - 1) / 2.0) * w
            FS.bars(ax, x + off, [r[f"{name}_coverage"] for r in rows],
                    w * 0.92, name=name, label=FS.label(name))
        FS.reference(ax, level, label=f"nominal {level:.2f}")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['re']:.0f}" for r in rows])
        ax.set_xlabel(r"Couette  $Re_\tau$")
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.grid(False)
        ax.set_title(f"observation sigma {100 * float(band):.1f} percent",
                     color=FS.INK, loc="left", pad=8)

    axes[0].set_ylabel(f"empirical coverage at nominal {level:.2f}")
    fig.suptitle("Cross-flow transfer: calibrated on channel DNS, "
                 "evaluated on held-out Couette",
                 color=FS.INK, x=0.02, ha="left", y=1.04, fontsize=11)
    # One legend for both panels, below the axis labels: no bar, threshold or
    # title can reach into that band.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=4, frameon=False, fontsize=8.5,
               labelcolor=FS.SECONDARY)
    fig.tight_layout()
    return FS.save(fig, out)


def fig_rotating(d, out):
    """Per-component band width against the single global band that covers it.

    One series, so the story is emphasis rather than identity: the component
    the global correction cannot reach carries the slot colour and every other
    component recedes to muted ink.
    """
    rec = next(r for r in d["companions"]["rotating"]
               if r["ro_tau"] == ROTATING_CASE)
    per = rec["band_per_component"]
    heights = [per[c] for c in COMPONENTS]
    # The global band is the single width that covers the worst component.
    glob = max(heights)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    x = np.arange(len(COMPONENTS))
    colors = [FS.SLOT_BLUE if c == "uw" else FS.AXIS for c in COMPONENTS]
    FS.bars(ax, x, heights, 0.62, color=colors)
    FS.reference(ax, glob, label="global band, set by the worst component")

    for xi, h, c in zip(x, heights, COMPONENTS):
        FS.annotate(ax, f"{h:.2f}", (xi, h), offset=(0, 5), fontsize=8,
                    color=FS.SLOT_BLUE if c == "uw" else FS.SECONDARY)

    # The finding is the ratio, so put it on the chart rather than only in
    # the caption: how far the global band overshoots the component it is
    # structurally unable to target.
    cost = rec["localisation_cost"]
    ax.annotate(f"{cost:.1f}x the median component",
                xy=(1.6, glob), xytext=(0, -14),
                textcoords="offset points", fontsize=8.5, ha="left",
                color=FS.SECONDARY)
    FS.annotate(ax, r"$b_{13}=-C_\mu S_{13}=0$" "\nby construction",
                (4, per["uw"]), offset=(0, 26), fontsize=8,
                color=FS.SLOT_BLUE)

    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\langle {c[0]}{c[1]} \\rangle$"
                        for c in COMPONENTS])
    ax.set_ylabel("per-component band width needed at 0.90")
    ax.set_ylim(0, glob * 1.32)
    ax.xaxis.grid(False)
    ax.set_title(f"Streamwise-rotating channel, "
                 f"$Ro_\\tau$ = {ROTATING_CASE:.0f}\n"
                 "a single global correction inflates diffusely: it cannot "
                 "target the one component the closure misses",
                 color=FS.INK, loc="left", pad=10)
    FS.legend(ax, loc="upper right")
    return FS.save(fig, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("numbers", nargs="?",
                        default="finding_numbers_corrected.json")
    parser.add_argument("--suffix", default="_corrected")
    args = parser.parse_args()

    path = args.numbers if os.path.isabs(args.numbers) \
        else os.path.join(_HERE, args.numbers)
    with open(path) as fh:
        d = json.load(fh)

    conflict = FS.conflicts(METHODS)
    if conflict:
        print(f"  refusing to draw: excluded color pair {conflict}")
        return 1

    FS.apply()
    os.makedirs(FIGS, exist_ok=True)
    for maker, stem in ((fig_crossflow, "crossflow_coverage"),
                        (fig_rotating, "rotating_diffuse_inflation")):
        out = os.path.join(FIGS, f"{stem}{args.suffix}.png")
        print(f"  wrote {maker(d, out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
