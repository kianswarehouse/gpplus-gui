"""Train/test split and per-variable transforms.

The transform math lives in ``transforms.py``; the generated script copies those very
functions, so the GUI preview and the script always agree
(``tests/test_codegen.py`` checks it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .data import Design
from .spec import PreprocessSpec
from .transforms import FORWARD, INVERSE


def split_indices(n: int, test_fraction: float, shuffle: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    n_test = int(round(n * test_fraction))
    if n - n_test < 2:
        raise ValueError("Too few training rows; lower the test fraction.")
    return idx[n_test:], idx[:n_test]


@dataclass
class Scaler:
    """The fitted transform of each continuous input column and of y."""

    x_kinds: dict = field(default_factory=dict)  # column index -> (kind, params, state)
    y_kind: str = "none"
    y_params: dict = field(default_factory=dict)
    y_state: dict = field(default_factory=dict)

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        return INVERSE[self.y_kind](np.asarray(y_scaled, dtype=float), self.y_state)


@dataclass
class Prepared:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray
    scaler: Scaler
    Y_train: Optional[np.ndarray] = None  # (n_train, T) every output of a multi-output model, each transformed
    Y_test: Optional[np.ndarray] = None
    y_scalers: Optional[list] = None  # per output: (kind, params, state); inverse_y_j uses them


def transform_column(kind: str, params: dict, train: np.ndarray, test: np.ndarray):
    return FORWARD[kind](np.asarray(train, dtype=float), np.asarray(test, dtype=float), **params)


def prepare(design: Design, pp: PreprocessSpec, continuous: list[str], output: str) -> Prepared:
    """Split, fit each transform on the training rows only, and transform both sets."""
    if design.split_labels is not None:  # the data says which rows are train (of this fold) and test
        train_idx = np.flatnonzero(design.train_mask(pp.train_fold))
        test_idx = np.flatnonzero(design.is_test)
        if len(train_idx) < 2:
            raise ValueError(f"Fewer than 2 rows are labelled for training (fold {pp.train_fold}).")
    else:
        train_idx, test_idx = split_indices(len(design.y), pp.test_fraction, pp.shuffle, pp.seed)
    X_train = design.X[train_idx].astype(float)
    X_test = design.X[test_idx].astype(float)
    scaler = Scaler()
    for j, name in zip(design.cont_cols, continuous):
        kind, params = pp.transform_for(name)
        X_train[:, j], X_test[:, j], state = transform_column(kind, params, X_train[:, j], X_test[:, j])
        scaler.x_kinds[j] = (kind, params, state)
    kind, params = pp.transform_for(output, is_output=True)
    y_train, y_test, state = transform_column(kind, params, design.y[train_idx], design.y[test_idx])
    scaler.y_kind, scaler.y_params, scaler.y_state = kind, params, state
    if design.Y is None:
        return Prepared(X_train, y_train, X_test, y_test, train_idx, test_idx, scaler)
    Ytr, Yte, ys = [], [], []
    for j, name in enumerate(design.outputs):  # each output gets its own transform, fitted on its training rows
        kind_j, params_j = pp.transform_for(name, is_output=True)
        a, b, st = transform_column(kind_j, params_j, design.Y[train_idx, j], design.Y[test_idx, j])
        Ytr.append(a)
        Yte.append(b)
        ys.append((kind_j, params_j, st))
    return Prepared(X_train, y_train, X_test, y_test, train_idx, test_idx, scaler,
                    np.column_stack(Ytr), np.column_stack(Yte), ys)


def inverse_output(prepared: Prepared, j: int, values: np.ndarray) -> np.ndarray:
    """Output ``j`` of a multi-output model back in original units."""
    kind, _params, state = prepared.y_scalers[j]
    return INVERSE[kind](np.asarray(values, dtype=float), state)


def advice(design: Design, pp: PreprocessSpec, continuous: list[str], output: str) -> list[str]:
    """Short hints shown on the preprocessing screen."""
    tips = []
    y = design.y
    y_kind, _ = pp.transform_for(output, is_output=True)
    if y_kind == "none" and (abs(y.mean()) > 10 * (y.std() or 1) or y.std() > 100 or y.std() < 1e-2):
        tips.append("y is far from mean 0 and std 1; standardizing it usually makes training much easier.")
    if y_kind != "log" and np.all(y > 0) and y.max() / max(y.min(), 1e-300) > 1e3:
        tips.append("y spans more than 3 orders of magnitude; consider the log transform.")
    raw = [name for j, name in zip(design.cont_cols, continuous) if pp.transform_for(name)[0] == "none"]
    if raw:
        tips.append(f"{', '.join(raw)} {'is' if len(raw) == 1 else 'are'} not scaled; scaled inputs give "
                    "lengthscales a common starting point.")
    if (int(design.train_mask(pp.train_fold).sum()) if design.split_labels is not None
            else len(y) * (1 - pp.test_fraction)) > 3000:
        tips.append("More than 3000 training rows: exact GP training will be slow.")
    return tips
