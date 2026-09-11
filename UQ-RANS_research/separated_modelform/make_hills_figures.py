"""Curation and figures for the periodic-hills and cross-geometry evidence.

Reads the regenerable production outputs (results/separated/
crossgeom_numbers.json and hills_aposteriori_numbers.json), writes the curated
hills_numbers.json in this directory (per-member probe vectors stripped; the
probe scores they feed are kept), and renders the memo figures to figures/.
The within-first-geometry anchors come from the committed finding_numbers.json.
Colors are the validated categorical slots (blue, aqua, yellow); every interval
carries a direct label and every quoted value also lives in the memo tables.

Run from the repo root, after the two production scripts:
  python3 UQ-RANS_research/separated_modelform/make_hills_figures.py
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from UQ.figstyle import FigureStyle as FS
import matplotlib.pyplot as plt

FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "..", "..", "results", "separated")

C_FLOW, C_GAUSS, C_EIGEN = (FS.color("flow"), FS.color("gauss"),
                            FS.color("eigenspace"))
INK, MUTED = FS.INK, FS.SECONDARY


def curate():
    """Assemble the curated numbers file every quoted hills value traces to."""
    cg = json.load(open(os.path.join(RES, "crossgeom_numbers.json")))
    po = json.load(open(os.path.join(RES, "hills_aposteriori_numbers.json")))
    for section in (po.get("ensembles", {}), po.get("cross_geometry", {})):
        for rec in section.values():
            for leg in ([rec] + list(rec.values())
                        if isinstance(rec, dict) else [rec]):
                if isinstance(leg, dict) and "members" in leg:
                    for m in leg["members"]:
                        m.pop("u_probe", None)
    out = {
        "note": "curated production numbers for the periodic-hills and "
                "cross-geometry legs; regenerate via "
                "reproduce_separated_crossgeom.py and "
                "reproduce_separated_hills_aposteriori.py (fixed seed 0)",
        "crossgeom": cg,
        "aposteriori": po,
    }
    path = os.path.join(HERE, "hills_numbers.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out, path


def _cov(rec):
    return float(np.mean(list(rec["coverage"].values())))


def _shp(rec):
    return float(np.mean(list(rec["sharpness"].values())))


def fig_lobo(d):
    """Within-hills leave-one-band-out coverage, flow vs Gaussian."""
    lobo = d["crossgeom"]["within_hills"]["leave_one_band_out"]
    bands = sorted(lobo, key=float)
    cov_f = [_cov(lobo[b]["flow"]) for b in bands]
    cov_g = [_cov(lobo[b]["gauss"]) for b in bands]
    idx = np.arange(len(bands))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    FS.reference(ax, 0.9)
    ax.text(len(bands) - 0.52, 0.905, "nominal 0.90", fontsize=8.5, color=INK,
            ha="right")
    ax.plot(idx, cov_f, color=C_FLOW, marker=FS.marker("flow"), lw=2, ms=6,
            markeredgecolor=FS.SURFACE, markeredgewidth=1.0,
            label=FS.label("flow"))
    ax.plot(idx, cov_g, color=C_GAUSS, marker=FS.marker("gauss"), lw=2, ms=6,
            markeredgecolor=FS.SURFACE, markeredgewidth=1.0,
            label=FS.label("gauss"))
    # Selective direct labels: the endpoints and each series' extreme. A
    # number on every point put the two labels on top of each other wherever
    # the curves crossed.
    for vals, other, color in ((cov_f, cov_g, C_FLOW),
                               (cov_g, cov_f, C_GAUSS)):
        for i in sorted({0, len(vals) - 1, int(np.argmax(vals))}):
            # Put each label on the outside of the pair: a fixed side
            # collided wherever the two curves crossed.
            dy = 8 if vals[i] >= other[i] else -14
            ax.annotate(f"{vals[i]:.2f}", (i, vals[i]),
                        textcoords="offset points", xytext=(0, dy),
                        fontsize=8, color=color, ha="center")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"{int(float(b))}" for b in bands])
    ax.set_xlabel("held-out streamwise band")
    ax.set_ylabel("coverage at nominal 0.90")
    ax.set_ylim(0.35, 1.05)
    ax.set_title("Periodic hills: a-priori anisotropy coverage, "
                 "leave-one-band-out", fontsize=10, color=INK)
    FS.legend(ax, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hills_apriori_coverage.png"), dpi=150)
    plt.close(fig)


def fig_transfer(d):
    """Cross-geometry a-priori transfer: coverage with interval width labels.

    Left panel scores on the hills points (within-hills against the
    first-geometry-trained transfer); right panel scores on the first
    geometry's points (within against the hills-trained transfer). The width
    labels carry the widening-versus-coverage reading.
    """
    bfs = json.load(open(os.path.join(HERE, "finding_numbers.json")))
    wi_h = d["crossgeom"]["within_hills"]["in_distribution"]
    wi_b = bfs["apriori"]["in_distribution"]
    cg = d["crossgeom"]["cross_geometry"]

    panels = [
        ("scored on the hills points",
         [("within-hills", wi_h),
          ("transfer", {k: cg[k]["bfs_to_hills"] for k in ("flow", "gauss")})]),
        ("scored on the step points",
         [("within-step", wi_b),
          ("transfer", {k: cg[k]["hills_to_bfs"] for k in ("flow", "gauss")})]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    for ax, (title, cols) in zip(axes, panels):
        FS.reference(ax, 0.9)
        for j, (label, recs) in enumerate(cols):
            for kind, color, dx in (("flow", C_FLOW, -0.09),
                                    ("gauss", C_GAUSS, 0.09)):
                r = recs[kind]
                # Marker shape as well as hue: identity is never colour alone.
                ax.scatter([j + dx], [_cov(r)], s=52, color=color,
                           marker=FS.marker(kind), edgecolors=FS.SURFACE,
                           linewidths=0.8, zorder=3)
                ax.annotate(f"{_cov(r):.2f}\nw {_shp(r):.3f}", (j + dx, _cov(r)),
                            textcoords="offset points", xytext=(0, 8),
                            fontsize=7, color=color, ha="center")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c[0] for c in cols], fontsize=9)
        ax.set_title(title, color=INK, loc="left", pad=8)
        ax.set_ylim(0.25, 1.1)
    axes[0].set_ylabel("coverage at nominal 0.90")
    axes[0].scatter([], [], color=C_FLOW, marker=FS.marker("flow"),
                    label=FS.label("flow"))
    axes[0].scatter([], [], color=C_GAUSS, marker=FS.marker("gauss"),
                    label=FS.label("gauss"))
    FS.legend(axes[0], loc="lower left")
    fig.suptitle("Cross-geometry a-priori transfer "
                 "(w = mean 90 percent interval width)",
                 fontsize=10.5, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(FIG, "hills_crossgeom_transfer.png"), dpi=150)
    plt.close(fig)


def fig_intervals(d):
    """Propagated hills reattachment: bands, envelopes and transfer vs DNS."""
    po = d["aposteriori"]
    truth = po["baseline"]["truths_dns"]["reattachment"]
    base = po["baseline"]["reattachment"]
    rows = []
    for kind, color, label in (("flow", C_FLOW, "generative flow"),
                               ("gauss", C_GAUSS, "Gaussian model-form")):
        r = po["ensembles"][kind]["reattachment"]
        pts = [m["reattachment"] for m in po["ensembles"][kind]["members"]
               if m["status"] == "Converged"
               and np.isfinite(m["reattachment"])]
        rows.append((f"{label} (90% band)", r.get("band"), r.get("mean"),
                     color, pts))
    for delta in ("0.5", "1.0"):
        e = po["eigenspace"][delta]["reattachment"]
        rows.append((f"eigenspace envelope, $\\Delta_B$ = {delta}",
                     e.get("envelope"), None, C_EIGEN,
                     list(e.get("corners", {}).values())))
    for kind, color, label in (("flow", C_FLOW, "step-trained flow"),
                               ("gauss", C_GAUSS, "step-trained Gaussian")):
        r = po["cross_geometry"][kind]["bfs_to_hills"]["reattachment"]
        pts = [m["reattachment"]
               for m in po["cross_geometry"][kind]["bfs_to_hills"]["members"]
               if m["status"] == "Converged"
               and np.isfinite(m["reattachment"])]
        rows.append((f"{label} (transfer, 90% band)", r.get("band"),
                     r.get("mean"), color, pts))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    kept = [row for row in rows if row[1]]
    for i, (name, band, mean, color, pts) in enumerate(kept):
        y = len(kept) - 1 - i
        ax.plot(band, [y, y], color=color, lw=3, solid_capstyle="round",
                zorder=2)
        ax.scatter(pts, np.full(len(pts), y), s=14, color=color, alpha=0.55,
                   edgecolors=FS.SURFACE, linewidths=0.4, zorder=3)
        if mean is not None:
            ax.scatter([mean], [y], s=46, color=color, edgecolors=FS.SURFACE,
                       linewidths=0.8, zorder=4)
        right = max([band[1]] + list(pts)) if pts else band[1]
        ax.text(right + 0.10, y, f"[{band[0]:.2f}, {band[1]:.2f}]",
                va="center", ha="left", fontsize=8, color=FS.SECONDARY)
    ax.axvline(truth, color=INK, lw=1.2, ls="--", zorder=1)
    ax.axvline(base, color=FS.MUTED, lw=1.2, ls=":", zorder=1)
    # Reference labels beside their rule, never centred on it.
    ax.text(truth - 0.12, len(kept) - 0.42, f"DNS {truth:.2f}", fontsize=8.5,
            color=INK, ha="right", va="center")
    ax.text(base + 0.12, len(kept) - 0.42, f"baseline SST {base:.2f}",
            fontsize=8.5, color=FS.MUTED, ha="left", va="center")
    # Row identity in the left gutter: it cannot collide with a mark or rule,
    # and the axis no longer needs dead space to the right for label text.
    ax.set_yticks(range(len(kept)))
    ax.set_yticklabels([r[0] for r in reversed(kept)])
    for tick, row in zip(ax.get_yticklabels(), reversed(kept)):
        tick.set_color(row[3])
        tick.set_fontsize(8)
    ax.set_xlim(0.5, 9.6)
    ax.set_ylim(-0.6, len(kept) - 0.25)
    ax.set_xlabel("reattachment length  $x_r / h$")
    ax.set_title("Periodic hills: propagated reattachment vs the DNS truth",
                 fontsize=10, color=INK)
    ax.yaxis.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hills_reattachment_intervals.png"), dpi=150)
    plt.close(fig)


def load_curated(name):
    """Redraw from the curated file committed beside this script.

    The production outputs under results/separated are regenerable and
    gitignored; the curated file is the one every quoted hills value traces
    to, so it is the right source when the figures are redrawn without a
    production run.
    """
    path = os.path.join(HERE, name)
    with open(path) as fh:
        return json.load(fh), path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-curated", nargs="?", const="hills_numbers.json",
                        default=None, metavar="FILE",
                        help="redraw from the curated numbers file committed "
                             "beside this script instead of re-curating from "
                             "the production outputs")
    args = parser.parse_args()

    conflict = FS.conflicts(("flow", "gauss", "eigenspace"))
    if conflict:
        print(f"  refusing to draw: excluded color pair {conflict}")
        return 1
    FS.apply()
    os.makedirs(FIG, exist_ok=True)
    if args.from_curated is None:
        d, path = curate()
        print(f"curated {path}")
    else:
        d, path = load_curated(args.from_curated)
        print(f"redrawing from {path}")
    fig_lobo(d)
    fig_transfer(d)
    fig_intervals(d)
    print(f"wrote figures to {FIG}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
