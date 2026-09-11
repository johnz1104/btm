"""House visualization style for the research-program figures.

One place fixes the things a reader of the evidence packages depends on: a
series keeps the same color in every study that mentions it, the categorical
slots are the validated colorblind-safe ordering rather than whatever
matplotlib cycles to, reference lines never wear a series color, and marks are
thin with a surface gap instead of a stroked border.

The slot values and the checks behind them come from the data-visualization
palette reference. Two invariants are load-bearing and are pinned by
``tests/python/test_figstyle.py``:

  1. Color follows the entity, not the figure. ``FigureStyle.series`` is the
     only place a study picks a color, so "generalized Bayes" is the same
     orange in the channel, cross-flow and compressible packages.
  2. Orange (slot 2) and yellow (slot 4) never appear together. That pair
     measures normal-vision Delta E 13.7, below the 15 floor, so a
     full-color reader cannot separate them. It holds by construction because
     orange belongs to the uncertainty-correction family and yellow to the
     model-form family, and those never share an axis; ``conflicts`` makes the
     violation detectable rather than silent.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class FigureStyle:
    """Palette, chrome and mark specifications shared by every figure maker."""

    # Validated categorical slots. The ordering is the colorblind-safety
    # mechanism, not decoration: adjacent-pair CVD Delta E 9.1 (OKLab x100)
    # against an 8 target, normal-vision Delta E 22.9 against a 15 floor.
    SLOT_BLUE = "#2a78d6"        # slot 1
    SLOT_ORANGE = "#eb6834"      # slot 2
    SLOT_AQUA = "#1baf7a"        # slot 3
    SLOT_YELLOW = "#eda100"      # slot 4

    # Chart chrome and ink. Never a series color.
    SURFACE = "#fcfcfb"
    INK = "#0b0b0b"
    SECONDARY = "#52514e"
    MUTED = "#898781"
    GRID = "#e1e0d9"
    AXIS = "#c3c2b7"

    # Entity to slot. Adding a study means adding an alias here, never a new
    # hex in the figure script.
    SERIES = {
        # Uncertainty-correction family (channel, cross-flow, compressible).
        "standard": dict(color=SLOT_BLUE, marker="o",
                         label="standard Bayes"),
        "tempered": dict(color=SLOT_ORANGE, marker="s",
                         label="generalized Bayes"),
        "conformal": dict(color=SLOT_AQUA, marker="^",
                          label="conformal"),
        # Model-form family (separated, heat flux, shock interaction).
        "flow": dict(color=SLOT_BLUE, marker="o",
                     label="generative flow"),
        "gauss": dict(color=SLOT_AQUA, marker="s",
                      label="Gaussian model-form"),
        "eigenspace": dict(color=SLOT_YELLOW, marker="D",
                           label="eigenspace envelope"),
        # A diagnostic reference, deliberately not a peer series: it wears
        # muted ink so it never competes with the two models under test.
        "pooled": dict(color=MUTED, marker="v",
                       label="pooled unconditional"),
    }

    # The pair a full-color reader cannot separate (see the module docstring).
    _EXCLUSIVE = (SLOT_ORANGE, SLOT_YELLOW)

    # Diverging poles: warm against cool, so the two ends read as opposite,
    # with the palette's neutral gray at the midpoint so zero reads as
    # nothing. A hue at the midpoint, or two cool poles, would not.
    DIVERGING_LOW = "#2a78d6"
    DIVERGING_MID = "#f0efec"
    DIVERGING_HIGH = "#d03b3b"

    @staticmethod
    def diverging():
        """The house blue-to-red diverging colormap with a gray midpoint."""
        from matplotlib.colors import LinearSegmentedColormap
        return LinearSegmentedColormap.from_list(
            "house_diverging",
            [FigureStyle.DIVERGING_LOW, FigureStyle.DIVERGING_MID,
             FigureStyle.DIVERGING_HIGH])

    @staticmethod
    def apply():
        """Install the house rcParams. Call once at the top of a maker."""
        plt.rcParams.update({
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "figure.facecolor": FigureStyle.SURFACE,
            "axes.facecolor": FigureStyle.SURFACE,
            "savefig.facecolor": FigureStyle.SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial",
                                "DejaVu Sans"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.titlecolor": FigureStyle.INK,
            "axes.labelcolor": FigureStyle.SECONDARY,
            "text.color": FigureStyle.INK,
            # Recessive chrome: two spines, hairline solid grid one shade off
            # the surface. Dashing is reserved for reference lines, so a grid
            # never reads as a threshold.
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": FigureStyle.AXIS,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": FigureStyle.GRID,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 1.0,
            "xtick.color": FigureStyle.MUTED,
            "ytick.color": FigureStyle.MUTED,
            "xtick.labelcolor": FigureStyle.SECONDARY,
            "ytick.labelcolor": FigureStyle.SECONDARY,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            # Thin marks.
            "lines.linewidth": 2.0,
            "lines.markersize": 6.0,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": FigureStyle.SECONDARY,
        })

    @staticmethod
    def series(name):
        """Style dict for one entity: color, marker and its canonical label."""
        return dict(FigureStyle.SERIES[name])

    @staticmethod
    def color(name):
        return FigureStyle.SERIES[name]["color"]

    @staticmethod
    def marker(name):
        return FigureStyle.SERIES[name]["marker"]

    @staticmethod
    def label(name):
        return FigureStyle.SERIES[name]["label"]

    @staticmethod
    def conflicts(names):
        """Return the excluded color pairs present in ``names``, empty if none.

        A figure that puts slot 2 beside slot 4 fails the normal-vision floor.
        Makers call this before drawing so the violation surfaces at build
        time rather than in a reviewer's eye.
        """
        used = {FigureStyle.color(n) for n in names}
        if set(FigureStyle._EXCLUSIVE).issubset(used):
            return [FigureStyle._EXCLUSIVE]
        return []

    @staticmethod
    def reference(ax, value, axis="y", label=None, secondary=False, **kw):
        """A threshold, ideal or truth line. Ink, dashed, never a series hue."""
        color = FigureStyle.MUTED if secondary else FigureStyle.INK
        style = dict(color=color, lw=1.0,
                     ls=":" if secondary else "--", zorder=1.5)
        style.update(kw)
        line = ax.axhline(value, **style) if axis == "y" \
            else ax.axvline(value, **style)
        if label is not None:
            line.set_label(label)
        return line

    @staticmethod
    def band(ax, lo, hi, axis="y", label=None):
        """An acceptance band. A neutral wash, never a status green or red."""
        span = ax.axhspan if axis == "y" else ax.axvspan
        return span(lo, hi, color=FigureStyle.AXIS, alpha=0.28, lw=0,
                    zorder=0.5, label=label)

    @staticmethod
    def bars(ax, x, heights, width, name=None, color=None, **kw):
        """Bars with a surface gap instead of a stroked border.

        The 1pt surface-colored edge is the gap: adjacent bars and stacked
        segments separate without a drawn outline around each mark.
        """
        style = dict(color=color or FigureStyle.color(name),
                     edgecolor=FigureStyle.SURFACE, linewidth=1.0, zorder=2)
        style.update(kw)
        return ax.bar(x, heights, width, **style)

    @staticmethod
    def barh(ax, y, widths, height, name=None, color=None, **kw):
        """Horizontal bars with the same surface gap as ``bars``."""
        style = dict(color=color or FigureStyle.color(name),
                     edgecolor=FigureStyle.SURFACE, linewidth=1.0, zorder=2)
        style.update(kw)
        return ax.barh(y, widths, height, **style)

    @staticmethod
    def zero_ticks(ax, x, heights, width, color, tol=1e-12):
        """Mark measured zeros so they do not read as missing data.

        A bar of height zero draws nothing, which is the difference between
        "this method covered nothing" and "this case was not run". A short
        stub on the baseline says the value was measured and it was zero.
        """
        stub = 0.018 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        marked = []
        for xi, h in zip(x, heights):
            if abs(h) <= tol:
                ax.bar([xi], [stub], width, color=color,
                       edgecolor=FigureStyle.SURFACE, linewidth=1.0,
                       zorder=2, alpha=0.55)
                marked.append(xi)
        return marked

    @staticmethod
    def legend(ax, loc="best", ncol=1, **kw):
        """Frameless legend in secondary ink."""
        style = dict(loc=loc, ncol=ncol, frameon=False,
                     handletextpad=0.6, columnspacing=1.4,
                     labelcolor=FigureStyle.SECONDARY)
        style.update(kw)
        return ax.legend(**style)

    @staticmethod
    def title(ax, text, subtitle=None):
        """Title in primary ink with an optional secondary-ink second line."""
        if subtitle is None:
            ax.set_title(text, color=FigureStyle.INK, loc="left")
            return
        ax.set_title(f"{text}\n{subtitle}", color=FigureStyle.INK, loc="left")

    @staticmethod
    def annotate(ax, text, xy, offset=(0, 8), color=None, **kw):
        """A selective direct label. Secondary ink unless a series is named."""
        style = dict(xytext=offset, textcoords="offset points",
                     fontsize=8, ha="center",
                     color=color or FigureStyle.SECONDARY, zorder=4)
        style.update(kw)
        return ax.annotate(text, xy=xy, **style)

    @staticmethod
    def ring(collection):
        """A 2px surface ring on overlapping markers, in place of a border."""
        collection.set_edgecolor(FigureStyle.SURFACE)
        collection.set_linewidth(1.4)
        return collection

    @staticmethod
    def save(fig, path):
        fig.savefig(path, bbox_inches="tight",
                    facecolor=FigureStyle.SURFACE)
        plt.close(fig)
        return path
