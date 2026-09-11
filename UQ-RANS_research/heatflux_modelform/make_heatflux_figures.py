"""Figures for the heat-flux model-form evidence package.

Consumes the production outputs of python/UQ/reproduce_heatflux_modelform.py
(results/heatflux/finding_numbers.json and figure_arrays.npz, fixed seeds) and
writes the committed figures next to this script. Colors, chrome and mark
specifications come from the shared house style. Run from the repo root:

    python3 UQ-RANS_research/heatflux_modelform/make_heatflux_figures.py

Pass --numbers to redraw the three JSON-only figures from the curated copy
committed beside this script. The PIT panel needs the per-station arrays,
which are not part of the curated file, so it is skipped when they are absent.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "python"))

from UQ.figstyle import FigureStyle as FS
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
# anchor the run-output directory to this script's own repo root, not the
# process cwd: both the primary checkout and the worktree accumulate a
# gitignored results/heatflux, so a cwd-relative path could silently rebuild
# the committed figures from the OTHER checkout's run
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(REPO, "results", "heatflux")

# Canonical slots, so "flow" and "Gaussian" wear the same colours here as in
# the separated and shock-interaction packages.
KIND_STYLE = {
    "flow": dict(color=FS.color("flow"), marker=FS.marker("flow"),
                 label="conditional flow"),
    "gauss": dict(color=FS.color("gauss"), marker=FS.marker("gauss"),
                  label="conditional Gaussian"),
    "pooled": dict(color=FS.color("pooled"), marker=FS.marker("pooled"),
                   label="pooled unconditional (diagnostic)"),
}

# Two levels of one quantity, so an ordinal ramp of the sequential hue rather
# than two categorical slots: light to dark, single hue, validated --ordinal.
SIGMA_RAMP = ("#86b6ef", "#1c5cab")


def mean(rec, key):
    return rec[key]["mean"]


def fig_crossmach_coverage(d):
    """Held-out coverage at nominal 0.90 against the case Mach number."""
    asm = d["assembly"]
    gv16 = d["config"]["high_mach"]
    cm = d["cross_mach"]["wall_normal"]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    FS.reference(ax, 0.9, label="nominal 0.90")
    FS.band(ax, 0.80, 0.98, label="pre-registered band")
    for kind, st in KIND_STYLE.items():
        x = [asm[t]["m_nom"] for t in gv16]
        y = [mean(cm[kind][t], "coverage_y_0.9") for t in gv16]
        ax.plot(x, y, ls="none", ms=6, alpha=0.85, **st)
        # the in-distribution control (leave-one-case-out) as the anchor
        loco = np.mean([mean(v, "coverage_y_0.9")
                        for v in d["loco"][kind].values()])
        ax.plot([0.55], [loco], marker=st["marker"], color=st["color"],
                ms=9, mfc="none", mew=2)
    ax.annotate("open marker: leave-one-case-out control\n"
                "(low Mach, in distribution)",
                xy=(0.6, 0.60), fontsize=8, color=FS.SECONDARY, va="top")
    ax.set_xlabel(r"case centreline Mach number  $M_{CLx}$")
    ax.set_ylabel(r"per-case coverage of $\delta q_y$ at nominal 0.90")
    ax.set_ylim(-0.03, 1.03)
    # Below the axis: at centre right the legend sat on top of the grey
    # diagnostic markers it was naming.
    FS.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title("Cross-Mach transfer of the conditional heat-flux models\n"
                 r"train $M_{CLx} < 1.0$, seed means",
                 color=FS.INK, loc="left", pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "heatflux_crossmach_coverage.png"),
                dpi=160)
    plt.close(fig)


def fig_conformal_scores(d):
    """The secondary axis: normalized conformal re-scoring."""
    asm = d["assembly"]
    gv16 = sorted(d["config"]["high_mach"],
                  key=lambda t: asm[t]["m_nom"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    ax = axes[0]
    scores = ("absolute", "bq_base", "semilocal")
    width = 0.35
    for i, (rel, shade) in enumerate(zip(("rel0.005", "rel0.01"), SIGMA_RAMP)):
        vals = [d["conformal"][rel][s]["level0.9"]["mean_coverage"]
                for s in scores]
        FS.bars(ax, np.arange(3) + (i - 0.5) * width, vals, width * 0.94,
                color=shade, label=f"observation sigma {rel[3:]}")
        for xi, v in zip(np.arange(3) + (i - 0.5) * width, vals):
            FS.annotate(ax, f"{v:.2f}", (xi, v), offset=(0, 4), fontsize=7.5)
    FS.reference(ax, 0.9)
    FS.band(ax, 0.80, 0.98)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["absolute\n(control)", "$B_q$-normalized\n(primary)",
                        "semi-local\n(sensitivity)"], fontsize=8)
    ax.set_ylabel("held-out thermal conformal coverage at 0.90")
    ax.set_ylim(0, 1.08)
    ax.xaxis.grid(False)
    FS.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Score normalization alone, mean over the\n16 held-out"
                 " cases (global-correction residuals)",
                 color=FS.INK, loc="left", pad=8)

    ax = axes[1]
    for (rel, shade), mk in zip(zip(("rel0.005", "rel0.01"), SIGMA_RAMP),
                                ("o", "s")):
        per = d["conformal"][rel]["bq_base"]["level0.9"]["per_case"]
        x = [asm[t]["m_nom"] for t in gv16]
        y = [per[t]["coverage"] for t in gv16]
        pts = ax.scatter(x, y, marker=mk, s=44, color=shade, zorder=3,
                         label=f"$B_q$-normalized, sigma {rel[3:]}")
        FS.ring(pts)
    FS.reference(ax, 0.9)
    ax.set_xlabel(r"case centreline Mach number  $M_{CLx}$")
    ax.set_ylabel("per-case thermal coverage at 0.90")
    ax.set_ylim(0, 1.08)
    FS.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("The residual failure after scale normalization\n"
                 "grows with Mach (shape, not scale)",
                 color=FS.INK, loc="left", pad=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "heatflux_conformal_scores.png"), dpi=160)
    plt.close(fig)


def fig_family_scores(d):
    """The family clause on the joint leg: flow against Gaussian per case."""
    j = d["cross_mach"]["joint_xy"]
    gv16 = d["config"]["high_mach"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0))
    for ax, metric, label in ((axes[0], "energy_score", "energy score"),
                              (axes[1], "crps_y", "wall-normal CRPS")):
        f = np.array([mean(j["flow"][t], metric) for t in gv16])
        g = np.array([mean(j["gauss"][t], metric) for t in gv16])
        lim = (0, 1.1 * max(f.max(), g.max()))
        ax.plot(lim, lim, color=FS.INK, lw=1.0, ls="--", zorder=1.5,
                label="parity")
        pts = ax.scatter(g, f, marker="o", s=44, color=FS.color("flow"),
                         alpha=0.85, zorder=3)
        # Cases pile up near the origin; a surface ring keeps a stack legible.
        FS.ring(pts)
        ax.set_xlabel(f"Gaussian {label}")
        ax.set_ylabel(f"flow {label}")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        wins = int(np.sum(f < g))
        # The count used to live in the panel title, where the two titles
        # overlapped and the right one was clipped mid-word.
        ax.set_title(label, color=FS.INK, loc="left", pad=8)
        ax.annotate(f"flow better on {wins} of {len(gv16)} cases\n"
                    "(below the parity line)",
                    xy=(0.04, 0.96), xycoords="axes fraction",
                    va="top", ha="left", fontsize=8.5,
                    color=FS.SECONDARY)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "heatflux_family_scores.png"), dpi=160)
    plt.close(fig)


def fig_pit(d, arrays):
    """Wall-normal PIT histograms: in sample, the LOCO control, cross-Mach."""
    gv = set(d["assembly"]["gv"])
    panels = (("in_sample_wall_normal", "in sample (train on all)", None),
              ("loco", "leave-one-case-out control", None),
              ("cross_mach_wall_normal", "cross-Mach held out (GV)", gv))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, (stage, title, keep) in zip(axes, panels):
        for kind, st in (("flow", KIND_STYLE["flow"]),
                         ("gauss", KIND_STYLE["gauss"])):
            pit = [v for k, v in arrays.items()
                   if k.startswith(f"{stage}/{kind}/seed0/")
                   and (keep is None or k.split("/")[3] in keep)]
            if not pit:
                continue
            pit = np.concatenate(pit)
            ax.hist(pit, bins=10, range=(0, 1), density=True,
                    histtype="step", lw=1.8, color=st["color"],
                    label=st["label"])
        FS.reference(ax, 1.0)
        ax.set_title(title, color=FS.INK, loc="left", pad=8)
        ax.set_xlabel(r"PIT of $\delta q_y$")
    axes[0].set_ylabel("density (flat = calibrated)")
    FS.legend(axes[0])
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "heatflux_pit.png"), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--numbers",
                        default=os.path.join(RESULTS, "finding_numbers.json"),
                        help="numbers file to render; defaults to the "
                             "production output. Point it at the curated "
                             "copy committed beside this script to redraw "
                             "from the file every quoted value traces to.")
    parser.add_argument("--arrays",
                        default=os.path.join(RESULTS, "figure_arrays.npz"),
                        help="per-station PIT arrays; the PIT panel is the "
                             "only figure that needs them.")
    args = parser.parse_args()

    conflict = FS.conflicts(("flow", "gauss"))
    if conflict:
        print(f"  refusing to draw: excluded color pair {conflict}")
        return 1
    FS.apply()
    os.makedirs(FIGS, exist_ok=True)
    with open(args.numbers) as fh:
        d = json.load(fh)
    fig_crossmach_coverage(d)
    fig_conformal_scores(d)
    fig_family_scores(d)
    if os.path.exists(args.arrays):
        fig_pit(d, dict(np.load(args.arrays)))
        print(f"wrote 4 figures to {FIGS}")
        return 0
    # The PIT values are not part of the curated numbers file, so this panel
    # regenerates only from a production run.
    print(f"wrote 3 figures to {FIGS}; PIT panel skipped, "
          f"no {args.arrays}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
