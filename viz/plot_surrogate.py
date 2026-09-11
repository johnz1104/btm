"""
GP surrogate diagnostics on held-out ensemble points: predicted vs true
log-likelihood (with the GP's own predictive uncertainty as error bars) and the
residuals.  Source: viz/artifacts/<param_set>/surrogate_holdout.npz.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from _common import load_holdout, have, set_style, save, plt, FS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("param_set", nargs="?", default="a1_betaStar")
    args = parser.parse_args()

    if not have(args.param_set):
        print(f"  no artifacts for {args.param_set}; run run_calibration.py first")
        return

    set_style()
    h = load_holdout(args.param_set)
    y_true = h["y_true"]
    y_pred = h["y_pred"]
    y_sd = np.sqrt(np.maximum(h["y_var"], 0.0))
    rmse = float(h["rmse"])

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    ax = axes[0]
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=FS.INK,
            ls="--", lw=1.0, zorder=1.5, label="parity")
    ax.errorbar(y_true, y_pred, yerr=y_sd, fmt="o", color=FS.SLOT_BLUE,
                ecolor=FS.AXIS, elinewidth=1.4, capsize=0, ms=6,
                markeredgecolor=FS.SURFACE, markeredgewidth=1.0, zorder=3,
                label="held-out points, GP 1-sigma")
    ax.set_xlabel("true log-likelihood from the solver")
    ax.set_ylabel("surrogate-predicted log-likelihood")
    ax.set_aspect("equal")
    ax.set_title("Surrogate accuracy on the holdout", color=FS.INK,
                 loc="left", pad=10)
    ax.annotate(f"RMSE {rmse:.2f},  $R^2$ {r2:.3f},  n = {len(y_true)}",
                xy=(0.03, 0.97), xycoords="axes fraction", va="top",
                ha="left", fontsize=8.5, color=FS.SECONDARY)
    FS.legend(ax, loc="lower right")

    ax2 = axes[1]
    resid = y_pred - y_true
    FS.reference(ax2, 0.0)
    # A stem per point is the honest form here: the index carries no order,
    # so a connecting line would imply a trend that is not in the data.
    ax2.vlines(np.arange(len(resid)), 0, resid, color=FS.AXIS, lw=1.4,
               zorder=2)
    ax2.plot(np.arange(len(resid)), resid, "o", color=FS.SLOT_BLUE, ms=6,
             markeredgecolor=FS.SURFACE, markeredgewidth=1.0, zorder=3)
    ax2.set_xlabel("holdout point index")
    ax2.set_ylabel("residual, predicted minus true")
    ax2.xaxis.grid(False)
    ax2.set_title("Surrogate residuals", color=FS.INK, loc="left", pad=10)

    fig.suptitle(f"Gaussian-process surrogate diagnostics "
                 f"({args.param_set})", fontsize=11, color=FS.INK,
                 x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, f"surrogate_{args.param_set}.png")


if __name__ == "__main__":
    main()
