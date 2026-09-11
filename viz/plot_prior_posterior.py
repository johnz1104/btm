"""
Prior-versus-posterior comparison per coefficient: the truncated-normal prior
(Menter mean, 15% std) overlaid on the posterior marginal histogram from the
real chain.  Shows which coefficients the data moved and tightened, and which
stayed at the prior.  Source: viz/artifacts/<param_set>/.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from _common import (load_chain, load_summary, have, set_style, save, plt,
                     PRIOR_REL_STD, FS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("param_set", nargs="?", default="a1_betaStar")
    args = parser.parse_args()

    if not have(args.param_set):
        print(f"  no artifacts for {args.param_set}; run run_calibration.py first")
        return

    set_style()
    meta = load_summary(args.param_set)
    flat = load_chain(args.param_set)["flat"]
    names = meta["names"]
    ndim = len(names)

    fig, axes = plt.subplots(1, ndim, figsize=(4.2 * ndim, 3.8), squeeze=False)
    for i, name in enumerate(names):
        ax = axes[0][i]
        s = flat[:, i]
        post = meta["posterior"][name]
        mu0 = post["prior_mean"]
        sd0 = PRIOR_REL_STD * abs(mu0)

        # The posterior is the result, so it takes the slot colour; the
        # prior is context and takes muted ink. Red is reserved for status.
        ax.hist(s, bins=45, density=True, color=FS.SLOT_BLUE, alpha=0.6,
                label="posterior", zorder=2)
        grid = np.linspace(min(s.min(), mu0 - 3 * sd0),
                           max(s.max(), mu0 + 3 * sd0), 400)
        prior_pdf = np.exp(-0.5 * ((grid - mu0) / sd0) ** 2) / (sd0 * np.sqrt(2 * np.pi))
        ax.plot(grid, prior_pdf, color=FS.MUTED, lw=1.8, label="prior",
                zorder=3)
        ax.axvline(mu0, color=FS.MUTED, ls=":", lw=1.0, zorder=1.5,
                   label="prior mean")
        ax.axvline(post["mean"], color=FS.SLOT_BLUE, ls="--", lw=1.2,
                   zorder=1.5, label="posterior mean")

        tighten = 100.0 * (1.0 - post["std"] / sd0)
        ax.set_title(name, color=FS.INK, loc="left", pad=20)
        # The summary sits above the axes, not inside them: in the panel it
        # crossed the posterior-mean rule wherever the mean ran high.
        ax.text(0.0, 1.02,
                f"{post['mean']:.4f} +/- {post['std']:.4f},  "
                f"shift {post['shift']:+.2f} sigma,  "
                f"width {tighten:+.0f} percent vs prior",
                transform=ax.transAxes, va="bottom", ha="left",
                fontsize=7.5, color=FS.SECONDARY)
        ax.set_xlabel(name)
        if i == 0:
            ax.set_ylabel("density")
            FS.legend(ax, loc="upper left")

    fig.suptitle(f"What the channel $C_f$ data moved: prior against "
                 f"posterior ({args.param_set})",
                 fontsize=11, color=FS.INK, x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, f"prior_posterior_{args.param_set}.png")


if __name__ == "__main__":
    main()
