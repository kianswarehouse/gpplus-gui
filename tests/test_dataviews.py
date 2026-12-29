import numpy as np
import pandas as pd

from gpplus_gui import dataviews as dv
from gpplus_gui.data import default_variables
from gpplus_gui.spec import ModelSpec


def _spec(df):
    spec = ModelSpec()
    spec.variables = default_variables(df)
    return spec


def _df_with_folds():
    labels = ["test"] * 4 + ["train_1"] * 3 + ["train_2"] * 3
    return pd.DataFrame({"x1": np.arange(10.0), "mat": list("ababababab"), "y": np.arange(10.0) ** 2, "split": labels})


def test_subsets_from_label_column_with_folds():
    df = _df_with_folds()
    subs = {s.key: s for s in dv.subsets(df, _spec(df))}
    assert list(subs) == ["all", "train", "test", "fold_1", "fold_2"]
    assert subs["all"].mask.sum() == 10 and subs["train"].mask.sum() == 6 and subs["test"].mask.sum() == 4
    assert np.flatnonzero(subs["fold_2"].mask).tolist() == [7, 8, 9]


def test_subsets_without_label_column_use_random_split():
    df = pd.DataFrame({"x1": np.arange(20.0), "y": np.arange(20.0)})
    spec = _spec(df)
    spec.preprocess.test_fraction = 0.25
    subs = {s.key: s for s in dv.subsets(df, spec)}
    assert list(subs) == ["all", "train", "test"]
    assert subs["test"].mask.sum() == 5 and not (subs["train"].mask & subs["test"].mask).any()


def test_plot_options_default_and_toggle():
    df = _df_with_folds()
    spec = _spec(df)
    keys = [k for k, _, on in dv.plot_options(spec) if on]
    assert keys == ["x1", "mat", "y", dv.SPLIT_PLOT]
    vs = dv.ViewSet(enabled=True)
    dv.toggle_plot(vs, spec, "mat", False)
    assert dv.shown_plots(vs, spec) == ["x1", "y", dv.SPLIT_PLOT]


def test_compare_numeric_shares_use_common_bins():
    df = _df_with_folds()
    subs = [s for s in dv.subsets(df, _spec(df)) if s.key in ("test", "fold_1")]
    centres, h = dv.compare_numeric(df["x1"].to_numpy(), subs, bins=5, share=True)
    assert len(centres) == 5
    assert abs(sum(h["test"]) - 100) < 1e-6 and abs(sum(h["fold_1"]) - 100) < 1e-6
    _, counts = dv.compare_numeric(df["x1"].to_numpy(), subs, bins=5, share=False)
    assert sum(counts["test"]) == 4 and sum(counts["fold_1"]) == 3


def test_compare_categorical_and_split_counts():
    df = _df_with_folds()
    spec = _spec(df)
    subs = dv.subsets(df, spec)
    levels, h = dv.compare_categorical(df["mat"].to_numpy(), subs, share=False)
    assert sorted(levels) == ["a", "b"] and sum(h["test"]) == 4
    assert dv.split_counts(df, spec) == (["test", "train_1", "train_2"], [4, 3, 3])


def test_output_first_by_default_and_drag_to_reorder():
    df = _df_with_folds()
    spec = _spec(df)
    keys = [k for k, _, _ in dv.plot_options(spec)]
    assert dv.ordered(keys, None, spec) == ["y", "x1", "mat", dv.SPLIT_PLOT]
    order = dv.move(None, spec, "y", dv.SPLIT_PLOT)  # drag y to the end
    assert dv.ordered(keys, order, spec) == ["x1", "mat", dv.SPLIT_PLOT, "y"]
    order = dv.move(order, spec, "mat", "x1")  # drag mat to the front
    assert dv.ordered(["x1", "y", "mat"], order, spec) == ["mat", "x1", "y"]
