"""Figures for the plane-channel evidence package.

Reads the curated finding_numbers_corrected.json committed next to this script,
so the figures regenerate from the same file every quoted value traces to and
need no production run. Pass a numbers file to render a different one:

    python3 UQ-RANS_research/step1_plane_channel/make_channel_figures.py
    python3 UQ-RANS_research/step1_plane_channel/make_channel_figures.py \
        finding_numbers.json --suffix ""

The PIT histograms are not produced here: the per-station PIT values are not
part of the curated numbers file, so that pair regenerates only from a
production run of reproduce_channel.py.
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


def fig_in_distribution(d, out):
    """Per-case coverage at the nominal level, one group per Reynolds number."""
    level = d["config"]["level"]
    per_case = d["in_distribution"]["per_case"]
    # Label the groups with the nominal case Reynolds numbers the memo
    # tables use, not the solved values, so figure and table read alike.
    re_tau = d["config"]["cases"]
    values = {
        "standard": [r["standard_coverage"] for r in per_case],
        "tempered": [r["tempered_coverage"] for r in per_case],
        "conformal": [r["conformal_coverage"] for r in per_case],
    }

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(len(per_case))
    # Group width 0.78 over three series; the surface-colored bar edge is the
    # 2px gap, so adjacent bars separate without an outline around each mark.
    w = 0.78 / len(METHODS)
    for i, name in enumerate(METHODS):
        off = (i - (len(METHODS) - 1) / 2.0) * w
        FS.bars(ax, x + off, values[name], w * 0.92, name=name,
                label=FS.label(name))
        # A measured zero draws no bar. Stub it and say so, or the reader
        # cannot tell "covered nothing" from "not run".
        for xi, v in zip(x + off, values[name]):
            if v == 0.0:
                FS.zero_ticks(ax, [xi], [0.0], w * 0.92, FS.color(name))
                FS.annotate(ax, "0.00", (xi, 0.0), offset=(0, 5),
                            fontsize=7.5, color=FS.color(name))

    FS.reference(ax, level, label=f"nominal {level:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r:.0f}" for r in re_tau])
    ax.set_xlabel(r"friction Reynolds number  $Re_\tau$")
    ax.set_ylabel(f"empirical coverage at nominal {level:.2f}")
    ax.set_ylim(0, 1.14)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.grid(False)
    ax.set_title("In-distribution coverage on channel DNS\n"
                 "standard Bayes is overconfident at every Reynolds number, "
                 "both corrections recover the nominal level",
                 color=FS.INK, loc="left", pad=10)
    # Legend under the axis label: the only band of the figure no bar, no
    # threshold line and no title can ever reach into.
    FS.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4)
    return FS.save(fig, out)


def fig_reliability(d, out):
    """Empirical against nominal coverage, mean over cases with the spread."""
    ev = d["evaluation"]
    keys = sorted(ev, key=lambda k: int(k))
    nominal = np.asarray(ev[keys[0]]["nominal"], dtype=float)
    curves = {
        "standard": np.array([ev[k]["reliability_standard"] for k in keys]),
        "tempered": np.array([ev[k]["reliability_tempered"] for k in keys]),
    }

    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    ax.plot([0, 1], [0, 1], color=FS.INK, lw=1.0, ls="--", zorder=1.5,
            label="ideal")
    for name in ("standard", "tempered"):
        st = FS.series(name)
        # Per-case curves recede behind the mean: they carry the spread
        # without competing with the line the caption is about.
        for row in curves[name]:
            ax.plot(nominal, row, color=st["color"], lw=0.9, alpha=0.28,
                    zorder=2)
        ax.plot(nominal, curves[name].mean(axis=0), color=st["color"],
                marker=st["marker"], lw=2.0, ms=6,
                markeredgecolor=FS.SURFACE, markeredgewidth=1.2,
                zorder=3, label=st["label"])

    # Direct-label the endpoint of each mean curve; the legend names the
    # series, the endpoint says how far apart they finish.
    for name, dy in (("standard", -14), ("tempered", 10)):
        m = curves[name].mean(axis=0)
        FS.annotate(ax, f"{m[-1]:.2f}", (nominal[-1], m[-1]), offset=(2, dy),
                    ha="left", color=FS.color(name), fontsize=8.5,
                    fontweight="bold")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    FS.title(ax, "Channel reliability, mean over Reynolds number",
             "thin lines are the five individual cases")
    FS.legend(ax, loc="upper left")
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
    for maker, stem in ((fig_in_distribution, "coverage_in_distribution"),
                        (fig_reliability, "reliability")):
        out = os.path.join(FIGS, f"{stem}{args.suffix}.png")
        print(f"  wrote {maker(d, out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
