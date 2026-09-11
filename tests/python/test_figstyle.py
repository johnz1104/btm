"""
House figure style.

The figure makers across the evidence packages used to pick their own hexes,
so the same entity wore a different colour in each study: "standard Bayes" was
blue in the channel package and red in the compressible one, "conditional
flow" was blue beside orange in the heat-flux package and blue beside aqua in
the separated one. These tests pin the two invariants that keeps that from
coming back.

Tests
-----
  * Every series colour comes from a declared validated slot, and the
    entity-to-slot mapping is fixed (a reader who learns a colour in one
    package keeps it in the next).
  * Slot 2 and slot 4 are never used together. That pair measures
    normal-vision Delta E 13.7, below the 15 floor, so a full-colour reader
    cannot separate it; ``conflicts`` makes the violation detectable, and the
    sets each maker actually draws are checked to be clear of it.
  * Identity is never carried by colour alone: every series also owns a
    distinct marker within the family it is drawn with.
  * ``apply`` installs recessive chrome (solid hairline grid, two spines) so
    a gridline never reads as a threshold.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from UQ.figstyle import FigureStyle as FS

# The sets the makers actually put on one axis. The uncertainty-correction
# family and the model-form family never share a figure, which is why the
# excluded pair can be avoided by construction.
DRAWN_TOGETHER = {
    "uncertainty correction": ("standard", "tempered", "conformal"),
    "model form": ("flow", "gauss", "eigenspace"),
    "conditional model form": ("flow", "gauss", "pooled"),
}

SLOTS = (FS.SLOT_BLUE, FS.SLOT_ORANGE, FS.SLOT_AQUA, FS.SLOT_YELLOW, FS.MUTED)


def test_every_series_colour_is_a_declared_slot():
    for name in FS.SERIES:
        assert FS.color(name) in SLOTS, name


@pytest.mark.parametrize("name,expected", [
    ("standard", FS.SLOT_BLUE),
    ("tempered", FS.SLOT_ORANGE),
    ("conformal", FS.SLOT_AQUA),
    ("flow", FS.SLOT_BLUE),
    ("gauss", FS.SLOT_AQUA),
    ("eigenspace", FS.SLOT_YELLOW),
    ("pooled", FS.MUTED),
])
def test_colour_follows_the_entity(name, expected):
    """Changing one of these repaints published figures; do it deliberately."""
    assert FS.color(name) == expected


def test_excluded_pair_is_detected():
    assert FS.conflicts(("tempered", "eigenspace")) == [
        (FS.SLOT_ORANGE, FS.SLOT_YELLOW)]


@pytest.mark.parametrize("label", sorted(DRAWN_TOGETHER))
def test_drawn_sets_avoid_the_excluded_pair(label):
    assert FS.conflicts(DRAWN_TOGETHER[label]) == []


@pytest.mark.parametrize("label", sorted(DRAWN_TOGETHER))
def test_drawn_sets_are_distinct_in_colour_and_marker(label):
    names = DRAWN_TOGETHER[label]
    assert len({FS.color(n) for n in names}) == len(names)
    assert len({FS.marker(n) for n in names}) == len(names)


def test_apply_installs_recessive_chrome():
    FS.apply()
    # A dashed grid reads as a threshold; reference lines own the dashes.
    assert plt.rcParams["grid.linestyle"] == "-"
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["axes.spines.right"] is False
    assert plt.rcParams["legend.frameon"] is False
    assert plt.rcParams["axes.grid"] is True


def test_reference_and_band_never_wear_a_series_colour():
    FS.apply()
    fig, ax = plt.subplots()
    line = FS.reference(ax, 0.9, label="nominal")
    band = FS.band(ax, 0.8, 0.98)
    series = {FS.color(n) for n in FS.SERIES if n != "pooled"}
    assert matplotlib.colors.to_hex(line.get_color()) not in series
    assert matplotlib.colors.to_hex(band.get_facecolor()) not in series
    plt.close(fig)


def test_zero_ticks_mark_only_measured_zeros():
    """A zero-height bar draws nothing, so a measured zero needs a stub."""
    FS.apply()
    fig, ax = plt.subplots()
    ax.set_ylim(0, 1)
    marked = FS.zero_ticks(ax, [0, 1, 2], [0.0, 0.5, 0.0], 0.3, FS.SLOT_BLUE)
    assert marked == [0, 2]
    plt.close(fig)


def test_diverging_map_has_a_neutral_midpoint():
    cmap = FS.diverging()
    lo = matplotlib.colors.to_hex(cmap(0.0))
    mid = matplotlib.colors.to_hex(cmap(0.5))
    hi = matplotlib.colors.to_hex(cmap(1.0))
    assert lo == FS.DIVERGING_LOW
    assert hi == FS.DIVERGING_HIGH
    # The midpoint must read as "nothing": near-neutral, not a third hue.
    r, g, b = matplotlib.colors.to_rgb(mid)
    assert max(r, g, b) - min(r, g, b) < 0.05
