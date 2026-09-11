"""
Validation figure: simulated skin friction against the empirical correlation
the solver is validated on, for the channel (Dean 1978) and flat plate
(Schoenherr).  Source: viz/artifacts/cpp_validation.json (the solver CLI's own
reported numbers, captured by run_cpp_validation.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from _common import ARTIFACTS, load_json, set_style, save, plt, FS


def main():
    path = ARTIFACTS / "cpp_validation.json"
    if not path.exists():
        print(f"  missing {path}; run: python3 viz/run_cpp_validation.py")
        return
    data = load_json(path)
    set_style()

    cases = [data["channel"], data["plate"]]
    labels = ["channel\n(Dean 1978)", "flat plate\n(Schoenherr)"]

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(len(cases))
    # Narrow bars with a surface gap: the old pair filled the group and the
    # two value labels ran into the error annotation above them.
    w = 0.3
    sim = [c["cf_sim"] for c in cases]
    ref = [c["cf_ref"] for c in cases]

    b1 = FS.bars(ax, x - w / 2, sim, w * 0.9, color=FS.SLOT_BLUE,
                 label="SST simulation")
    FS.bars(ax, x + w / 2, ref, w * 0.9, color=FS.AXIS,
            label="Reference correlation")

    # The value sits inside each bar and the error above the pair, so the
    # three numbers of a group occupy three separate bands.
    for xi, v in zip(x - w / 2, sim):
        ax.annotate(f"{v:.5f}", xy=(xi, v), xytext=(0, -12),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=7.5, color=FS.SURFACE, zorder=5)
    for xi, v in zip(x + w / 2, ref):
        ax.annotate(f"{v:.5f}", xy=(xi, v), xytext=(0, -12),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=7.5, color=FS.INK, zorder=5)
    for c, xi in zip(cases, x):
        top = max(c["cf_sim"], c["cf_ref"])
        ax.annotate(f"{c['rel_error_pct']:.1f} percent from the correlation",
                    xy=(xi, top), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8.5, color=FS.SECONDARY)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("skin-friction coefficient  $C_f$")
    ax.xaxis.grid(False)
    ax.set_title("Solver validation against the empirical correlations",
                 color=FS.INK, loc="left", pad=10)
    FS.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_ylim(0, max(max(sim), max(ref)) * 1.25)

    save(fig, "validation_cf.png")


if __name__ == "__main__":
    main()
