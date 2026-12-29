import numpy as np

from gpplus_gui.viz import Column, matrix_svg


def test_small_matrix_has_every_cell():
    X = [Column(f"x{j}", np.arange(4.0) + j) for j in range(3)]
    svg = matrix_svg(X, [Column("y", np.arange(4.0), "output")])
    assert svg.count("<rect") == 4 * 3 + 4 and "⋮" not in svg


def test_large_matrix_is_abbreviated_with_sizes():
    X = [Column(f"x{j}", np.random.rand(200)) for j in range(30)]
    Y = [Column("y1", np.random.rand(200), "output"), Column("y2", np.random.rand(200), "output")]
    svg = matrix_svg(X, Y, max_rows=10, max_cols=12)
    assert "⋮" in svg and "⋯" in svg and "⋱" in svg
    assert "200 × 30" in svg and "200 × 2" in svg and "200 rows" in svg
    assert svg.count("<rect") == 10 * 12 + 10 * 2


def test_categorical_text_column():
    svg = matrix_svg([Column("mat", np.array(["al", "ti", "al"]), "categorical")], [])
    assert "mat, row 2: ti" in svg


def test_split_bar_stacks_folds_with_counts():
    labels = np.array(["test"] * 5 + ["Train_1"] * 2 + ["train_2"] * 3)
    X = [Column("x1", np.arange(10.0))]
    svg = matrix_svg(X, [Column("y", np.arange(10.0), "output")], split=labels)
    assert svg.count("<rect") == 10 + 10 + 3 + 3  # X, y, split bar segments, legend swatches
    assert "train_1: 2 rows (20%)" in svg and "test: 5 rows (50%)" in svg and "test <tspan" in svg and "train_2 <tspan" in svg


def test_split_colours_put_test_first_and_folds_in_order():
    from gpplus_gui.viz import SPLIT_TEST, split_colours
    colours = split_colours(["train_10", "train_2", "test", "train_1"])
    assert list(colours) == ["test", "train_1", "train_2", "train_10"] and colours["test"] == SPLIT_TEST
    assert len(set(colours.values())) == 4
