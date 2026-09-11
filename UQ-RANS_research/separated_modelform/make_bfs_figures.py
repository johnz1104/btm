"""Figures for the backward-facing-step model-form evidence memo.

Reads the curated finding_numbers.json in this directory and writes the memo
figures to figures/. Colors, chrome and mark specifications come from the
shared house style, so a series keeps its colour across every study in the
programme; the aqua and yellow slots sit below 3:1 contrast on the light
surface, so every interval carries a visible direct label and every quoted
value also lives in the memo tables.

Run from the repo root:
  python3 UQ-RANS_research/separated_modelform/make_bfs_figures.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from UQ.figstyle import FigureStyle as FS
import matplotlib.pyplot as plt

FIG = os.path.join(HERE, "figures")
SERIES = ("flow", "gauss", "eigenspace")


def fig_intervals(d, out):
    """Propagated reattachment: predictive bands and envelopes vs the truth."""
    po = d["aposteriori"]
    truth = po["baseline"]["reattachment_dns"]
    base = po["baseline"]["reattachment"]
    fr = po["ensembles"]["flow"]["reattachment"]
    gr = po["ensembles"]["gauss"]["reattachment"]
    e5, e1 = po["eigenspace"]["0.5"], po["eigenspace"]["1.0"]

    def converged(kind):
        return [m["reattachment"] for m in po["ensembles"][kind]["members"]
                if m["status"] == "Converged"]

    rows = [
        (f"{FS.label('flow')}, 90% band", fr["band"], fr["mean"],
         FS.color("flow"), converged("flow")),
        (f"{FS.label('gauss')}, 90% band", gr["band"], gr["mean"],
         FS.color("gauss"), converged("gauss")),
        (r"eigenspace envelope, $\Delta_B$ = 0.5", e5["envelope"], None,
         FS.color("eigenspace"), list(e5["corners"].values())),
        (r"eigenspace envelope, $\Delta_B$ = 1.0", e1["envelope"], None,
         FS.color("eigenspace"), list(e1["corners"].values())),
    ]

    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    for i, (name, band, mean, color, pts) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot(band, [y, y], color=color, lw=3, solid_capstyle="round",
                zorder=2)
        pt = ax.scatter(pts, np.full(len(pts), y), s=14, color=color,
                        alpha=0.55, zorder=3)
        # A surface ring instead of a drawn border, so piled members read as
        # separate marks rather than one smear.
        pt.set_edgecolor(FS.SURFACE)
        pt.set_linewidth(0.5)
        if mean is not None:
            ax.scatter([mean], [y], s=46, color=color,
                       edgecolors=FS.SURFACE, linewidths=1.0, zorder=4)
        # The interval is the value, so the bracket is the only direct label
        # and it sits clear of the rightmost member mark.
        ax.text(max(band[1], max(pts)) + 0.09, y,
                f"[{band[0]:.2f}, {band[1]:.2f}]", va="center", ha="left",
                fontsize=8, color=FS.SECONDARY)

    ax.axvline(truth, color=FS.INK, lw=1.2, ls="--", zorder=1)
    ax.axvline(base, color=FS.MUTED, lw=1.2, ls=":", zorder=1)
    # Reference labels go beside their rule, never centred on it.
    ax.text(truth - 0.07, len(rows) - 0.42, f"DNS {truth:.2f}", fontsize=8.5,
            color=FS.INK, ha="right", va="center")
    ax.text(base + 0.07, len(rows) - 0.42, f"baseline SST {base:.2f}",
            fontsize=8.5, color=FS.MUTED, ha="left", va="center")

    # Row identity lives in the y tick labels: a left gutter cannot collide
    # with a mark, a rule or another label.
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    for tick, row in zip(ax.get_yticklabels(), reversed(rows)):
        tick.set_color(row[3])
        tick.set_fontsize(8.5)
    ax.set_xlim(4.6, 10.1)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlabel("reattachment length  $x_r / h$")
    ax.yaxis.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("Propagated reattachment against the DNS truth\n"
                 "every method's band is wide, none is centred on the truth",
                 color=FS.INK, loc="left", pad=10)
    return FS.save(fig, out)


def fig_apriori(d, out):
    """A-priori anisotropy coverage, leave-one-station-out."""
    loso = d["apriori"]["leave_one_station_out"]
    xs = sorted(float(k) for k in loso)
    idx = np.arange(len(xs))
    cov = {k: [np.mean(list(loso[str(x)][k]["coverage"].values())) for x in xs]
           for k in ("flow", "gauss")}

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    FS.reference(ax, 0.9, label="nominal 0.90")
    for kind in ("flow", "gauss"):
        other = cov["gauss" if kind == "flow" else "flow"]
        st = FS.series(kind)
        ax.plot(idx, cov[kind], color=st["color"], marker=st["marker"],
                lw=2.0, ms=6, markeredgecolor=FS.SURFACE, markeredgewidth=1.0,
                label=st["label"], zorder=3)
        # Selective direct labels: the two endpoints and the extreme. A
        # number on every point put the two series' labels on top of each
        # other wherever the curves crossed.
        marks = {0, len(cov[kind]) - 1, int(np.argmin(cov[kind]))}
        for i in sorted(marks):
            # Outside of the pair, so a crossing cannot stack the labels.
            dy = 8 if cov[kind][i] >= other[i] else -14
            FS.annotate(ax, f"{cov[kind][i]:.2f}", (i, cov[kind][i]),
                        offset=(0, dy), fontsize=8, color=st["color"])

    ax.set_xticks(idx)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.set_xlabel("held-out station  $x/h$")
    ax.set_ylabel("coverage at nominal 0.90")
    ax.set_ylim(0.35, 1.06)
    ax.xaxis.grid(False)
    ax.set_title("A-priori anisotropy coverage, leave-one-station-out",
                 color=FS.INK, loc="left", pad=10)
    FS.legend(ax, loc="lower right")
    return FS.save(fig, out)


def main():
    conflict = FS.conflicts(SERIES)
    if conflict:
        print(f"  refusing to draw: excluded color pair {conflict}")
        return 1
    FS.apply()
    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(HERE, "finding_numbers.json")) as fh:
        d = json.load(fh)
    print(f"  wrote {fig_intervals(d, os.path.join(FIG, 'bfs_reattachment_intervals.png'))}")
    print(f"  wrote {fig_apriori(d, os.path.join(FIG, 'bfs_apriori_coverage.png'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
