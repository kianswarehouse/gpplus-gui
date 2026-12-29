import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gpplus_gui import folds
from gpplus_gui.codegen import generate_script
from gpplus_gui.data import build_design, is_split_column, split_folds
from gpplus_gui.preprocess import prepare
from gpplus_gui.spec import ModelSpec
from gpplus_gui.state import AppState
from gpplus_gui.viz import SPLIT_UNUSED, split_colours


def test_labels_are_nested_disjoint_and_seeded():
    a = folds.split_labels(1000, 100, 50, 5, seed=42)
    b = folds.split_labels(1000, 100, 50, 12, seed=42)
    assert (a == "test").sum() == 100 and (a == "unused").sum() == 1000 - 100 - 250
    for k in range(1, 6):
        assert (a == f"train_{k}").sum() == 50
        assert np.array_equal(a == f"train_{k}", b == f"train_{k}")  # fold k does not depend on how many folds
    assert np.array_equal(a == "test", b == "test")
    assert not np.array_equal(a, folds.split_labels(1000, 100, 50, 5, seed=7))
    assert np.array_equal(a, folds.split_labels(1000, 100, 50, 5, seed=42))


def test_one_fold_is_plain_train_and_too_many_rows_is_refused():
    lab = folds.split_labels(30, 10, 20, 1)
    assert set(lab) == {"test", "train"}
    with pytest.raises(ValueError, match="but the data has 30"):
        folds.split_labels(30, 10, 11, 2)


def test_suggest_caps_sizes_for_big_tables():
    fs = folds.suggest(1_000_000)
    assert fs.n_test == folds.DEFAULT_TEST_CAP and fs.n_train == folds.DEFAULT_TRAIN_CAP and fs.n_folds == 5
    small = folds.suggest(12)
    assert small.need() <= 12 and small.n_train >= 1


def test_label_column_reads_as_a_split_column():
    s = pd.Series(folds.split_labels(200, 20, 30, 3))
    assert is_split_column(s) and split_folds(s) == [1, 2, 3]
    colours = split_colours(s.tolist())
    assert list(colours)[0] == "test" and list(colours)[-1] == "unused" and colours["unused"] == SPLIT_UNUSED


@pytest.fixture
def state(mixed_df, mixed_spec):
    st = AppState()
    st.set_frame(mixed_df, path=mixed_spec.data.path)
    st.spec.set_role("src", "source")
    st.spec.train.num_inits = 1
    return st


def test_state_adds_and_removes_the_column(state):
    n_cols = len(state.df.columns)
    state.set_folds(folds.FoldSpec(n_test=10, n_train=8, n_folds=3, seed=42))
    assert state.spec.split_column == "split" and state.fold_spec is not None and state.file_split_column is None
    assert state.spec.preprocess.n_folds == 3
    p = state.prepared()
    assert len(p.test_idx) == 10 and len(p.train_idx) == 8
    with pytest.raises(ValueError):
        state.set_folds(folds.FoldSpec(n_test=10, n_train=20, n_folds=3))
    assert state.fold_spec.n_train == 8  # a refused change leaves the folds as they were
    state.set_folds(None)
    assert state.spec.split_column is None and len(state.df.columns) == n_cols
    assert state.spec.role_of("split") is None


def test_existing_split_column_is_respected(mixed_df):
    df = mixed_df.copy()
    df["split"] = ["test"] * 10 + ["train"] * 30
    st = AppState()
    st.set_frame(df)
    assert st.file_split_column == "split" and st.fold_spec is None
    st.spec.set_role("split", "ignore")  # the user switches it off and makes folds instead
    st.set_folds(folds.FoldSpec(n_test=5, n_train=10, n_folds=2))
    assert st.spec.split_column == "split_folds" and "split" in st.df.columns


def test_project_reopen_rebuilds_the_column(state, tmp_path):
    state.set_folds(folds.FoldSpec(n_test=10, n_train=8, n_folds=3, seed=3))
    want = state.df["split"].astype(str).to_numpy()
    path = state.spec.save(tmp_path / "p.gpplus.json")
    other = AppState()
    other.open_project(str(path))
    assert np.array_equal(other.df["split"].astype(str).to_numpy(), want)
    assert other.spec.split_column == "split" and other.spec.preprocess.n_folds == 3


def test_script_rebuilds_the_same_folds(state, tmp_path):
    """The exported script needs no split column in the file and gets the GUI's exact training rows."""
    state.set_folds(folds.FoldSpec(n_test=10, n_train=8, n_folds=3, seed=5))
    state.spec.preprocess.train_fold = 2
    text = generate_script(state.spec)
    assert "def split_labels(" in text and "N_FOLDS = 3" in text
    probe = text.split("    # 6. Build the GP")[0].rsplit("    # ----", 1)[0]
    probe += "    np.save('xtr.npy', X_train.numpy()); np.save('ytr.npy', y_train_scaled.numpy())\n\nmain(2)\n"
    (tmp_path / "probe.py").write_text(probe, encoding="utf-8")
    subprocess.run([sys.executable, "probe.py"], cwd=tmp_path, check=True, capture_output=True)
    p = prepare(build_design(state.df, state.spec), state.spec.preprocess, state.spec.continuous, state.spec.output)
    assert len(p.train_idx) == 8
    assert np.allclose(np.load(tmp_path / "xtr.npy"), p.X_train)
    assert np.allclose(np.load(tmp_path / "ytr.npy"), p.y_train)
