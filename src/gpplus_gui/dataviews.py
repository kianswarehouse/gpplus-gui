"""View sets for the Data tab: compare data subsets (all, train, test, folds) variable by variable.

A view set is a group of checkboxes: which subsets of rows to show (Both, Train (all), Test,
Fold 1 ... Fold n) and which plots to show (one per variable, plus the train/test split).
Each ticked subset becomes one series on every variable plot, so you can see, for example,
whether fold 1 covers the same range of x1 as the test data before you preprocess and train.

Everything here is plain data and numpy; ``app.py`` turns it into checkboxes and charts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .data import split_folds
from .preprocess import split_indices
from .spec import ModelSpec
from .viz import SPLIT_FOLDS, SPLIT_TEST

ALL, TRAIN, TEST = "all", "train", "test"
SPLIT_PLOT = "__split__"  # the train/test split chart (not a variable, so subsets do not apply)
N_DEFAULT_SETS = 3

SUBSET_COLOURS = {ALL: "#4f6fd9", TRAIN: "#8e24aa", TEST: SPLIT_TEST}


def fold_key(k: int) -> str:
    return f"fold_{k}"


@dataclass
class Subset:
    key: str
    label: str
    mask: np.ndarray  # bool, one per row of the data frame
    colour: str


@dataclass
class ViewSet:
    """One group of checkboxes. ``plots`` None means the default: every used variable and the split."""

    enabled: bool = False
    subsets: set[str] = field(default_factory=lambda: {ALL})
    plots: Optional[set[str]] = None
    share: bool = True  # compare subsets as % of each subset's rows (they differ in size), else counts


def default_sets(n: int = N_DEFAULT_SETS) -> list[ViewSet]:
    sets = [ViewSet() for _ in range(n)]
    sets[0].enabled = True
    return sets


def _used_rows(df: pd.DataFrame, spec: ModelSpec) -> np.ndarray:
    """Rows the model would keep (no missing value in a used column), as build_design does."""
    used = spec.continuous + spec.categorical + spec.sources + ([spec.output] if spec.output else [])
    if not used:
        return np.ones(len(df), dtype=bool)
    sub = df[used].copy()
    for c in spec.continuous + ([spec.output] if spec.output else []):
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    return sub.notna().all(axis=1).to_numpy()


def subsets(df: pd.DataFrame, spec: ModelSpec) -> list[Subset]:
    """The subsets the data offers, in checkbox order.

    With a train/test label column: Both, Train (all), Test, and Fold k (rows labelled train_k).
    Without one: Both, plus Train and Test from the random split in the Preprocessing step.
    """
    n = len(df)
    out = [Subset(ALL, "Both", np.ones(n, dtype=bool), SUBSET_COLOURS[ALL])]
    col = spec.split_column
    if col and col in df.columns:
        labels = df[col].astype(str).str.strip().str.lower().to_numpy()
        is_train = np.char.startswith(labels.astype(str), "train")
        out.append(Subset(TRAIN, "Train (all)", is_train, SUBSET_COLOURS[TRAIN]))
        out.append(Subset(TEST, "Test", labels == "test", SUBSET_COLOURS[TEST]))
        for i, k in enumerate(split_folds(df[col])):
            out.append(Subset(fold_key(k), f"Fold {k}", labels == f"train_{k}", SPLIT_FOLDS[i % len(SPLIT_FOLDS)]))
        return out
    pp = spec.preprocess
    keep = np.flatnonzero(_used_rows(df, spec))
    try:
        tr, te = split_indices(len(keep), pp.test_fraction, pp.shuffle, pp.seed)
    except ValueError:
        return out
    train, test = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    train[keep[tr]] = True
    test[keep[te]] = True
    out.append(Subset(TRAIN, "Train (all)", train, SUBSET_COLOURS[TRAIN]))
    if test.any():
        out.append(Subset(TEST, "Test", test, SUBSET_COLOURS[TEST]))
    return out


def plot_options(spec: ModelSpec) -> list[tuple[str, str, bool]]:
    """(key, label, ticked by default) for every plot a set can show: each variable, then the split.

    Unused ("ignore") variables are offered but start unticked; the label column itself is
    shown as the split chart rather than as a variable.
    """
    opts = [(v.name, v.name, v.role != "ignore") for v in spec.variables if v.role != "split"]
    if spec.split_column:
        opts.append((SPLIT_PLOT, "split (train / test folds)", True))
    return opts


def shown_plots(vs: ViewSet, spec: ModelSpec) -> list[str]:
    """Plot keys the set shows, in the data's column order."""
    return [k for k, _, default in plot_options(spec) if (default if vs.plots is None else k in vs.plots)]


def toggle_plot(vs: ViewSet, spec: ModelSpec, key: str, on: bool) -> None:
    if vs.plots is None:
        vs.plots = {k for k, _, default in plot_options(spec) if default}
    (vs.plots.add if on else vs.plots.discard)(key)


def compare_numeric(values: np.ndarray, subs: list[Subset], bins: int = 16, share: bool = True):
    """Histogram of one numeric column per subset, on the same bins (taken from all rows).

    Returns (bin centres, {subset key: heights}); heights are % of the subset's rows when ``share``.
    """
    v = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(v)
    if not finite.any():
        return [], {}
    lo, hi = float(v[finite].min()), float(v[finite].max())
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.linspace(lo, hi, bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    out = {}
    for s in subs:
        x = v[s.mask & finite]
        counts, _ = np.histogram(x, bins=edges)
        out[s.key] = _heights(counts, len(x), share)
    return centres.tolist(), out


def compare_categorical(values: np.ndarray, subs: list[Subset], top: int = 8, share: bool = True):
    """Level counts of one categorical column per subset, on the levels most common in all rows."""
    text = pd.Series(values).astype(str)
    levels = text.value_counts().head(top).index.tolist()
    out = {}
    for s in subs:
        x = text[s.mask]
        counts = x.value_counts().reindex(levels, fill_value=0).to_numpy()
        out[s.key] = _heights(counts, len(x), share)
    return levels, out


def split_counts(df: pd.DataFrame, spec: ModelSpec) -> tuple[list[str], list[int]]:
    """Rows per train/test label (test first, then folds in order)."""
    from .viz import split_colours

    labels = df[spec.split_column].astype(str).str.strip().str.lower()
    tally = labels.value_counts()
    order = list(split_colours(labels.tolist()))
    return order, [int(tally[k]) for k in order]


def _heights(counts: np.ndarray, n: int, share: bool) -> list[float]:
    if share:
        return [round(100.0 * c / n, 2) if n else 0.0 for c in counts]
    return [int(c) for c in counts]


# ---- display order of the variables (Data and Preprocessing tabs) -----------------------
# Only the order things are shown in; the model's column order does not change.

def all_keys(spec: ModelSpec) -> list[str]:
    return [v.name for v in spec.variables] + [SPLIT_PLOT]


def default_order(spec: ModelSpec) -> list[str]:
    """Outputs first, then the other variables in the data's order, then the split chart."""
    keys = all_keys(spec)
    outputs = [v.name for v in spec.variables if v.role == "output"]
    return outputs + [k for k in keys if k not in outputs]


def ordered(keys: list[str], order: Optional[list[str]], spec: ModelSpec) -> list[str]:
    """``keys`` sorted by ``order`` (the default order when None); keys it does not know keep their place at the end."""
    order = default_order(spec) if order is None else order
    pos = {k: i for i, k in enumerate(order)}
    return sorted(keys, key=lambda k: (pos.get(k, len(order)), keys.index(k)))


def move(order: Optional[list[str]], spec: ModelSpec, src: str, dst: str) -> list[str]:
    """The order after dragging ``src`` onto ``dst``: it takes dst's place, and dst shifts toward src's old spot."""
    full = ordered(all_keys(spec), order, spec)
    if src == dst or src not in full or dst not in full:
        return full
    i, j = full.index(src), full.index(dst)
    full.pop(i)
    full.insert(j, src)
    return full
