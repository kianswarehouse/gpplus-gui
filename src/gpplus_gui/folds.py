"""Train/test folds for any table (imported files, arrays from Python): a fixed test set plus nested folds.

This is the scheme the GP-vs-TabPFN experiments use, applied to existing rows instead of
generated points:

1. Shuffle the row numbers once with ``seed``.
2. The first ``n_test`` shuffled rows are the test set. It does not depend on the folds.
3. The next ``n_train`` rows are fold 1, the next ``n_train`` fold 2, and so on.

Fold k is the same whether you ask for 5 or 20 folds, no row is in two folds, and no
training row is a test row. Rows left over are labelled "unused" (with a large file you
usually train on a small part of it: exact GP training slows down past a few thousand rows).

The result is the same label column as generated data has ("test", "train" or
"train_1" ... "train_K", plus "unused"), so the Data view, the matrix and the trainer
read it unchanged. The column is not written into your file: the settings are kept in
the model spec, and the GUI and the exported script rebuild the same labels from them.
``split_labels`` is copied into the script, so the two always agree.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_COLUMN = "split"
UNUSED = "unused"
DEFAULT_TEST_CAP = 5000  # suggested test set at most this big (predicting on more is slow and adds little)
DEFAULT_TRAIN_CAP = 1000  # suggested training rows per fold at most this many (exact GP cost grows as n^3)


def split_labels(n_rows: int, n_test: int, n_train: int, n_folds: int, seed: int = 42) -> np.ndarray:
    """Labels for ``n_rows`` rows: "test", "train" (one fold) or "train_1".."train_K", and "unused"."""
    n_rows, n_test, n_train, n_folds = int(n_rows), int(n_test), int(n_train), int(n_folds)
    if n_test < 0 or n_train < 1 or n_folds < 1:
        raise ValueError("Use at least 0 test rows, 1 fold and 1 training row per fold.")
    need = n_test + n_folds * n_train
    if need > n_rows:
        raise ValueError(f"{n_test} test rows + {n_folds} folds x {n_train} training rows = {need} rows, "
                         f"but the data has {n_rows}.")
    order = np.random.default_rng(int(seed)).permutation(n_rows)
    labels = np.full(n_rows, "unused", dtype=object)
    labels[order[:n_test]] = "test"
    for k in range(n_folds):
        rows = order[n_test + k * n_train: n_test + (k + 1) * n_train]
        labels[rows] = "train" if n_folds == 1 else f"train_{k + 1}"
    return labels


@dataclass
class FoldSpec:
    """Settings of the fold column added to an imported table (kept in ``DataSpec.folds``)."""

    n_test: int = 200
    n_train: int = 100  # training rows per fold
    n_folds: int = 5
    seed: int = 42
    column: str = DEFAULT_COLUMN  # name of the added label column

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["FoldSpec"]:
        if not d:
            return None
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def labels(self, n_rows: int) -> np.ndarray:
        return split_labels(n_rows, self.n_test, self.n_train, self.n_folds, self.seed)

    def need(self) -> int:
        return int(self.n_test) + int(self.n_folds) * int(self.n_train)

    def summary(self, n_rows: int) -> str:
        unused = n_rows - self.need()
        folds = "1 training set" if self.n_folds == 1 else f"{self.n_folds} folds"
        text = f"{self.n_test:,} test rows, {folds} of {self.n_train:,} rows"
        return text + (f", {unused:,} rows unused" if unused > 0 else "")


def suggest(n_rows: int, n_folds: int = 5, seed: int = 42, column: str = DEFAULT_COLUMN) -> FoldSpec:
    """Sensible first settings for a table of ``n_rows`` rows.

    Test set: 20% of the rows, at most ``DEFAULT_TEST_CAP``. Training: the rest shared
    evenly over the folds, at most ``DEFAULT_TRAIN_CAP`` rows per fold. Fewer folds are
    used when the table is too small for ``n_folds`` folds of at least 2 rows.
    """
    n_rows = int(n_rows)
    n_test = min(int(round(0.2 * n_rows)), DEFAULT_TEST_CAP)
    rest = n_rows - n_test
    n_folds = max(1, min(int(n_folds), rest // 2))
    n_train = max(1, min(rest // n_folds, DEFAULT_TRAIN_CAP))
    return FoldSpec(n_test=n_test, n_train=n_train, n_folds=n_folds, seed=int(seed), column=column)


def free_column_name(df: pd.DataFrame, wanted: str = DEFAULT_COLUMN) -> str:
    """``wanted``, or ``wanted_folds``, ``wanted_folds2``, ... when the table already has that column."""
    if wanted not in df.columns:
        return wanted
    i = 1
    while (name := f"{wanted}_folds{i if i > 1 else ''}") in df.columns:
        i += 1
    return name


def add_column(df: pd.DataFrame, fs: FoldSpec) -> pd.DataFrame:
    """``df`` with the label column added (a shallow copy, and categorical labels, so big tables stay cheap)."""
    out = df.drop(columns=[fs.column]) if fs.column in df.columns else df.copy(deep=False)
    out[fs.column] = pd.Categorical(fs.labels(len(out)))
    return out
