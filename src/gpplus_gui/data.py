"""Loading data and turning a table into the X / y arrays a GP needs.

Everything here is plain pandas / numpy (no torch, no GUI), so it is easy to test and
the code exporter can write the very same steps into a script.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import re

import numpy as np
import pandas as pd

from .spec import ModelSpec, VariableSpec

TABLE_SUFFIXES = {".csv", ".txt", ".tsv", ".xlsx", ".xls", ".npy", ".npz"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def excel_sheets(path: str | Path) -> list[str]:
    return list(pd.ExcelFile(path).sheet_names)


def arrays_to_frame(arrays: dict[str, np.ndarray]) -> pd.DataFrame:
    """Stack named 1D/2D arrays side by side.

    A 2D array ``X`` with 3 columns becomes columns ``X0, X1, X2``; a 1D array ``y``
    becomes column ``y``. Keys ``X``/``x`` are listed first and ``y``/``Y`` last.
    """
    def order(key: str) -> int:
        return 0 if key in ("X", "x") else 2 if key in ("y", "Y") else 1

    cols: dict[str, np.ndarray] = {}
    n_rows = None
    for key in sorted(arrays, key=order):
        arr = np.asarray(arrays[key])
        if arr.ndim == 0:
            continue
        if arr.ndim == 1:
            arr = arr[:, None]
            names = [key]
        elif arr.ndim == 2:
            names = [key] if arr.shape[1] == 1 else [f"{key}{i}" for i in range(arr.shape[1])]
        else:
            raise ValueError(f"Array {key!r} has {arr.ndim} dimensions; only 1D and 2D arrays can be loaded.")
        if n_rows is None:
            n_rows = arr.shape[0]
        elif arr.shape[0] != n_rows:
            raise ValueError(f"Array {key!r} has {arr.shape[0]} rows, expected {n_rows}.")
        for i, name in enumerate(names):
            cols[name] = arr[:, i]
    if not cols:
        raise ValueError("No 1D or 2D arrays found.")
    return pd.DataFrame(cols)


def load_table(path: str | Path, sheet: Optional[str] = None, header_row: int = 0) -> pd.DataFrame:
    """Read CSV, Excel, .npy or .npz into a DataFrame."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".txt", ".tsv", ".xlsx", ".xls", ".npy", ".npz"):
        raise ValueError(f"Unsupported file type {suffix!r}. Use CSV, Excel, .npy or .npz.")
    if not path.exists():
        raise ValueError(f"{path} does not exist.")
    if path.stat().st_size == 0:
        raise ValueError(f"{path.name} is empty.")
    try:
        if suffix in (".csv", ".txt"):
            df = pd.read_csv(path, header=header_row, sep=None, engine="python")
        elif suffix == ".tsv":
            df = pd.read_csv(path, header=header_row, sep="\t")
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(path, sheet_name=sheet if sheet else 0, header=header_row)
        elif suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
            df = arrays_to_frame({"x": arr}) if arr.ndim == 2 else arrays_to_frame({"y": arr})
        else:
            with np.load(path, allow_pickle=False) as z:
                df = arrays_to_frame({k: z[k] for k in z.files})
    except UnicodeDecodeError:
        raise ValueError(f"{path.name} is not a text table (it could not be read as text). Save it as CSV (UTF-8) "
                         "or Excel.") from None
    except Exception as exc:  # noqa: BLE001  (pandas / numpy say many things; one clear message)
        raise ValueError(f"Could not read {path.name} as a table: {exc}") from exc
    if df.shape[0] == 0:
        raise ValueError(f"{path.name} has column names but no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def frame_from_arrays(X, y=None, x_names: Optional[Sequence[str]] = None, y_name: str = "y") -> pd.DataFrame:
    """Build a DataFrame from Python arrays (numpy, torch, lists, or a DataFrame)."""
    if isinstance(X, pd.DataFrame):
        df = X.copy()
    else:
        if hasattr(X, "detach"):  # torch tensor
            X = X.detach().cpu().numpy()
        X = np.asarray(X)
        if X.ndim == 1:
            X = X[:, None]
        names = list(x_names) if x_names is not None else [f"x{i}" for i in range(X.shape[1])]
        if len(names) != X.shape[1]:
            raise ValueError(f"Got {len(names)} names for {X.shape[1]} columns.")
        df = pd.DataFrame(X, columns=names)
    if y is not None:
        if hasattr(y, "detach"):
            y = y.detach().cpu().numpy()
        y = np.asarray(y).reshape(len(df), -1)
        if y.shape[1] == 1:
            df[y_name] = y[:, 0]
        else:
            for i in range(y.shape[1]):
                df[f"{y_name}{i}"] = y[:, i]
    df.columns = [str(c) for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Guessing roles
# ---------------------------------------------------------------------------
MAX_CATEGORY_LEVELS = 10


def looks_categorical(series: pd.Series) -> Optional[str]:
    """Why a column looks categorical (text, or a few whole-number codes), or None."""
    s = series.dropna()
    n_unique = s.nunique()
    if len(s) == 0 or n_unique <= 1:
        return None
    if not pd.api.types.is_numeric_dtype(s):
        return f"it holds text ({n_unique} distinct values)"
    if pd.api.types.is_bool_dtype(s):
        return "it holds true/false values"
    values = s.to_numpy(dtype=float)
    whole = np.all(np.isclose(values, np.round(values)))
    if whole and n_unique <= MAX_CATEGORY_LEVELS and n_unique <= max(2, len(s) // 4):
        levels = ", ".join(f"{v:g}" for v in sorted(np.unique(values))[:6])
        return f"it holds only {n_unique} whole-number values ({levels}{', ...' if n_unique > 6 else ''})"
    return None


_FOLD = re.compile(r"^train_(\d+)$")


def is_split_column(series: pd.Series) -> bool:
    """Values are only "test" and "train" or "train_1", "train_2", ... (any case), plus "unused"."""
    if pd.api.types.is_numeric_dtype(series):
        return False
    values = set(series.dropna().astype(str).str.strip().str.lower().unique())
    trains = {v for v in values if v == "train" or _FOLD.match(v)}
    return bool(trains) and values <= trains | {"test", "unused"}


def split_folds(series: pd.Series) -> list[int]:
    """Fold numbers in a train/test label column ([] when it just says "train")."""
    values = series.dropna().astype(str).str.strip().str.lower().unique()
    return sorted(int(m.group(1)) for v in values if (m := _FOLD.match(v)))


def guess_role(series: pd.Series) -> str:
    """A first guess the user can change: text or a few integer codes -> categorical."""
    if is_split_column(series):
        return "split"
    n_unique = series.nunique(dropna=True)
    if n_unique <= 1:
        return "ignore"
    if not pd.api.types.is_numeric_dtype(series):
        return "categorical" if n_unique <= 50 else "ignore"
    if looks_categorical(series):
        return "categorical"
    return "continuous"


def categorical_warnings(df: pd.DataFrame, spec: ModelSpec) -> dict[str, str]:
    """Variables that look categorical but are treated as continuous numbers (or as y)."""
    out = {}
    for v in spec.variables:
        if v.role in ("continuous", "output") and v.name in df.columns:
            why = looks_categorical(df[v.name])
            if why:
                what = "the output" if v.role == "output" else "a continuous input"
                out[v.name] = (f"{v.name} looks categorical because {why}, but it is used as {what}, so it "
                               "will be scaled like a number. Set it to 'Input (categorical)' to one-hot "
                               "encode it instead.")
    return out


def default_variables(df: pd.DataFrame, output: Optional[str] = None) -> list[VariableSpec]:
    """Guess a role per column; the output is the named column, a column called y, or the last numeric one."""
    variables = [VariableSpec(name=c, role=guess_role(df[c])) for c in df.columns]
    if output is None:
        lowered = {c.lower(): c for c in df.columns}
        output = next((lowered[k] for k in ("y", "output", "target") if k in lowered), None)
    if output is None:
        numeric = [v.name for v in variables if v.role == "continuous"]
        output = numeric[-1] if numeric else None
    for v in variables:
        if v.name == output:
            v.role = "output"
    return variables


# ---------------------------------------------------------------------------
# Summaries for the GUI
# ---------------------------------------------------------------------------
def column_summary(series: pd.Series) -> dict:
    s = series.dropna()
    info = {"name": series.name, "missing": int(series.isna().sum()), "unique": int(s.nunique())}
    if pd.api.types.is_numeric_dtype(series) and len(s):
        info.update(kind="numeric", min=float(s.min()), max=float(s.max()), mean=float(s.mean()), std=float(s.std(ddof=0)))
    else:
        info.update(kind="text", levels=[str(v) for v in s.astype(str).value_counts().index[:10]])
    return info


def histogram(values: np.ndarray, bins: int = 20) -> tuple[list[float], list[int]]:
    """Bin centres and counts, ignoring NaN."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [], []
    lo, hi = float(v.min()), float(v.max())
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    return [float(c) for c in centres], [int(c) for c in counts]


def correlation(df: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    num = df[list(names)].apply(pd.to_numeric, errors="coerce")
    return num.corr().fillna(0.0).to_numpy()


# ---------------------------------------------------------------------------
# Table -> design matrix
# ---------------------------------------------------------------------------
@dataclass
class Design:
    """The numeric arrays a GP is trained on, plus how the columns map back."""

    X: np.ndarray  # (n, d) continuous columns first, then one-hot blocks
    y: np.ndarray  # (n,)
    cont_cols: list[int]
    cat_cols: list[list[int]]  # one list of one-hot columns per categorical variable
    source_cols: list[int]
    feature_names: list[str]
    levels: dict[str, list[str]]  # categorical / source variable -> its levels, in one-hot order
    dropped_rows: int
    split_labels: Optional[np.ndarray] = None  # lower-case train/test labels, if there is a label column
    Y: Optional[np.ndarray] = None  # (n, T) every output of a multi-output model (y is its first column)
    outputs: Optional[list] = None  # their names

    @property
    def is_test(self) -> Optional[np.ndarray]:
        return None if self.split_labels is None else self.split_labels == "test"

    def train_mask(self, fold: int = 1) -> Optional[np.ndarray]:
        """Rows of the training set: label "train", or "train_<fold>" when the data has folds."""
        if self.split_labels is None:
            return None
        if np.any(self.split_labels == "train"):
            return self.split_labels == "train"
        return self.split_labels == f"train_{int(fold)}"


def build_design(df: pd.DataFrame, spec: ModelSpec) -> Design:
    """Select the used columns, drop rows with missing values, one-hot encode categoricals."""
    if spec.output is None:
        raise ValueError("Pick one column as the output (y).")
    split = [spec.split_column] if spec.split_column else []
    outs = spec.outputs if spec.is_multi_output else [spec.output]
    used = spec.continuous + spec.categorical + spec.sources + outs + split
    sub = df[used].copy()
    for c in spec.continuous + outs:
        before_nan = sub[c].isna()
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
        if sub[c].isna().all() and not before_nan.all():
            example = df[c][~before_nan].iloc[0]
            what = "output" if c in outs else "input"
            raise ValueError(f"The {what} column {c!r} is not numeric (e.g. {example!r}). "
                             + ("Pick a numeric column as the output." if c in outs else
                                "Make it categorical, or mark it Not used."))
    before = len(sub)
    sub = sub.dropna()
    dropped = before - len(sub)
    if len(sub) == 0:
        raise ValueError("No rows left after removing missing values.")

    blocks = [sub[spec.continuous].to_numpy(dtype=float)] if spec.continuous else []
    names = list(spec.continuous)
    cont_cols = list(range(len(spec.continuous)))
    cat_cols: list[list[int]] = []
    source_cols: list[int] = []
    levels: dict[str, list[str]] = {}
    col = len(cont_cols)
    for c in spec.categorical + spec.sources:
        values = sub[c].astype(str)
        lv = sorted(values.unique())
        levels[c] = lv
        onehot = (values.to_numpy()[:, None] == np.array(lv)[None, :]).astype(float)
        blocks.append(onehot)
        idx = list(range(col, col + len(lv)))
        col += len(lv)
        names += [f"{c}={level}" for level in lv]
        if c in spec.categorical:
            cat_cols.append(idx)
        else:
            source_cols.extend(idx)
    X = np.hstack(blocks) if blocks else np.empty((len(sub), 0))
    y = sub[spec.output].to_numpy(dtype=float)
    labels = sub[spec.split_column].astype(str).str.strip().str.lower().to_numpy() if split else None
    Y = sub[outs].to_numpy(dtype=float) if spec.is_multi_output else None
    return Design(X=X, y=y, cont_cols=cont_cols, cat_cols=cat_cols, source_cols=source_cols,
                  feature_names=names, levels=levels, dropped_rows=dropped, split_labels=labels,
                  Y=Y, outputs=outs if spec.is_multi_output else None)
