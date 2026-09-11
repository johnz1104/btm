"""
Shared helpers for the presentation figure scripts: artifact paths, loaders,
and the repository's house matplotlib style.  Every figure script reads from ``viz/artifacts/``
(produced by ``run_calibration.py`` / ``run_cpp_validation.py``) and writes to
``viz/figures/``.  Nothing here generates data; it only loads and styles.
"""

import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "python"))

from UQ.figstyle import FigureStyle as FS
import matplotlib.pyplot as plt

ARTIFACTS = SCRIPT_DIR / "artifacts"
FIGURES = SCRIPT_DIR / "figures"

# Prior standard deviation as a fraction of the mean (matches
# make_prior_from_param_set's default relative_std).
PRIOR_REL_STD = 0.15


def set_style():
    """Install the shared house style used by every figure in the repository."""
    FS.apply()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_summary(param_set):
    return load_json(ARTIFACTS / param_set / "summary.json")


def load_chain(param_set):
    return np.load(ARTIFACTS / param_set / "chain.npz")


def load_holdout(param_set):
    return np.load(ARTIFACTS / param_set / "surrogate_holdout.npz")


def have(param_set):
    return (ARTIFACTS / param_set / "summary.json").exists()


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / name
    FS.save(fig, out)
    print(f"  wrote {out}")
    return out
