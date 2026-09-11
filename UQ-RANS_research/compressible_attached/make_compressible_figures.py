"""Figures for the compressible attached-flow evidence package.

Reads results/compressible/finding_numbers.json (the fixed-seed production
output of reproduce_compressible.py) and writes the four evidence figures.
Every plotted number traces to that JSON; nothing is computed here beyond
layout.
"""
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "python"))

from UQ.figstyle import FigureStyle as FS
import matplotlib.pyplot as plt

from UQ.datasets import GVChannelDNS

LEVEL = 0.9
METHODS = ("standard", "tempered", "conformal")


def load(results):
    with open(os.path.join(results, "finding_numbers.json")) as fh:
        return json.load(fh)


def mach_of(tag):
    return GVChannelDNS.parse_tag(tag)[1]


def fig_in_distribution(numbers, outdir):
    rec = numbers["in_distribution"]
    tags = sorted(rec, key=mach_of)
    mach = [mach_of(t) for t in tags]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    FS.reference(ax, LEVEL, label=f"nominal {LEVEL:.2f}")
    for name, key in (("standard", "standard_thermal_coverage"),
                      ("tempered", "tempered_thermal_coverage")):
        st = FS.series(name)
        ax.plot(mach, [rec[t][key] for t in tags], ls="none",
                marker=st["marker"], color=st["color"], ms=7,
                markeredgecolor=FS.SURFACE, markeredgewidth=1.2,
                label=st["label"], zorder=3)
    ax.set_xlabel(r"centreline Mach number  $M_{CLx}$")
    ax.set_ylabel("held-out thermal coverage")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title("In-distribution coverage of the held-out thermal block",
                 color=FS.INK, loc="left", pad=10)
    # Below the axis: at upper left the nominal rule struck through the
    # second legend entry.
    FS.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    return FS.save(fig, os.path.join(
        outdir, "in_distribution_thermal_coverage.png"))


def fig_cross_mach(numbers, outdir):
    rec = numbers["cross_mach"]["primary"]
    tags = sorted(rec, key=mach_of)
    mach = [mach_of(t) for t in tags]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    FS.reference(ax, LEVEL, label=f"nominal {LEVEL:.2f}")
    for name, key in (("standard", "standard_thermal_coverage"),
                      ("tempered", "tempered_thermal_coverage"),
                      ("conformal", "conformal_thermal_coverage")):
        st = FS.series(name)
        vals = [rec[t][key] for t in tags]
        pts = ax.scatter(mach, vals, marker=st["marker"], s=52,
                         color=st["color"], zorder=3, label=st["label"])
        # Coverage here takes only a handful of discrete levels, so most
        # markers land exactly on top of each other. The surface ring keeps
        # a stack legible as a stack.
        FS.ring(pts)

    # The pile on the floor is the finding, and a pile cannot be counted by
    # eye. Say how many cases sit there for each method.
    floor = []
    for name, key in (("standard", "standard_thermal_coverage"),
                      ("tempered", "tempered_thermal_coverage"),
                      ("conformal", "conformal_thermal_coverage")):
        n = sum(1 for t in tags if rec[t][key] == 0.0)
        floor.append(f"{FS.label(name)} {n}/{len(tags)}")
    ax.annotate("cases at exactly zero coverage:  " + ",  ".join(floor),
                xy=(0.5, -0.005), xycoords=("axes fraction", "data"),
                xytext=(0, -12), textcoords="offset points",
                ha="center", va="top", fontsize=8, color=FS.SECONDARY)

    ax.set_xlabel(r"held-out centreline Mach number  $M_{CLx}$")
    ax.set_ylabel("held-out thermal coverage")
    ax.set_ylim(-0.12, 1.06)
    ax.set_title(r"Cross-Mach transfer: calibrate $M < 1$, "
                 r"predict $M \geq 1.47$",
                 color=FS.INK, loc="left", pad=10)
    FS.legend(ax, loc="upper left", ncol=2)
    fig.tight_layout()
    return FS.save(fig, os.path.join(
        outdir, "crossmach_thermal_coverage.png"))


def fig_prt(numbers, outdir):
    plate = numbers["plate"]
    post = plate["prt_posterior"]
    rows = [(tag, rec) for tag, rec in plate.items()
            if isinstance(rec, dict) and "measured_prt" in rec]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    # The posterior band is context, so it recedes: at the old opacity it
    # washed out the very intervals the figure exists to compare it against.
    ax.axvspan(post["q05"], post["q95"], color=FS.AXIS, alpha=0.35,
               lw=0, zorder=0.5, label="pooled $Pr_t$ posterior, 5 to 95")
    ax.axvline(post["mean"], color=FS.MUTED, lw=1.5, zorder=1.5,
               label=f"posterior mean {post['mean']:.2f}")
    FS.reference(ax, 0.9, axis="x", label="fixed 0.9 convention")

    for y, (tag, rec) in enumerate(rows):
        m = rec["measured_prt"]
        ax.plot([m["q25"], m["q75"]], [y, y], color=FS.SLOT_BLUE, lw=3,
                solid_capstyle="round", zorder=3)
        ax.plot(m["median"], y, "o", color=FS.SLOT_BLUE, ms=7,
                markeredgecolor=FS.SURFACE, markeredgewidth=1.2, zorder=4)
        # The measured median is written out beside its interval.
        ax.text(m["q75"] + 0.012, y, f"{m['median']:.2f}", va="center",
                ha="left", fontsize=8, color=FS.SECONDARY)

    # Case identity in the left gutter. It used to sit outside the right
    # spine while the legend covered the topmost interval entirely.
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{tag}  ($T_w/T_r$ {rec['tw_tr']:g})"
                        for tag, rec in rows], fontsize=8.5)
    ax.set_xlabel("turbulent Prandtl number  $Pr_t$")
    ax.set_xlim(0.45, 1.55)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.yaxis.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("Inferred $Pr_t$ against the measured plate profiles\n"
                 "the posterior spans the whole prior, the measurements "
                 "cluster tightly near 0.9",
                 color=FS.INK, loc="left", pad=10)
    # Below the axis: the one band no interval and no rule can reach into.
    FS.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)
    fig.tight_layout()
    return FS.save(fig, os.path.join(
        outdir, "prt_posterior_vs_measured.png"))


def fig_plate(numbers, outdir):
    plate = numbers["plate"]
    rows = [(tag, rec) for tag, rec in plate.items()
            if isinstance(rec, dict) and "standard_coverage" in rec]
    rows.sort(key=lambda r: r[1]["tw_tr"])
    x = [r[1]["tw_tr"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    FS.reference(ax, LEVEL, label=f"nominal {LEVEL:.2f}")
    for name, key in (("standard", "standard_coverage"),
                      ("tempered", "tempered_coverage")):
        st = FS.series(name)
        ax.plot(x, [r[1][key] for r in rows], ls="none", marker=st["marker"],
                color=st["color"], ms=7, markeredgecolor=FS.SURFACE,
                markeredgewidth=1.2, label=st["label"], zorder=3)
    # The Mach of each case labels its own column, clear of the data band.
    for xi, (tag, rec) in zip(x, rows):
        ax.annotate(f"M{rec['m_inf']:g}", (xi, 1.10),
                    xytext=(0, 0), textcoords="offset points",
                    fontsize=8, ha="center", va="center",
                    color=FS.SECONDARY)
    ax.set_xlabel("wall-to-recovery temperature ratio  $T_w/T_r$")
    ax.set_ylabel("heat-flux-profile coverage")
    ax.set_ylim(-0.04, 1.18)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("Wall-cooling axis: plate heat-flux profile coverage",
                 color=FS.INK, loc="left", pad=10)
    FS.legend(ax, loc="center left")
    fig.tight_layout()
    return FS.save(fig, os.path.join(
        outdir, "plate_wallcooling_coverage.png"))


def main():
    conflict = FS.conflicts(METHODS)
    if conflict:
        print(f"  refusing to draw: excluded color pair {conflict}")
        return 1
    FS.apply()
    results = sys.argv[1] if len(sys.argv) > 1 else "results/compressible"
    outdir = sys.argv[2] if len(sys.argv) > 2 else \
        "UQ-RANS_research/compressible_attached/figures"
    os.makedirs(outdir, exist_ok=True)
    numbers = load(results)
    fig_in_distribution(numbers, outdir)
    fig_cross_mach(numbers, outdir)
    fig_prt(numbers, outdir)
    fig_plate(numbers, outdir)
    print(f"figures written to {outdir}")


if __name__ == "__main__":
    main()
