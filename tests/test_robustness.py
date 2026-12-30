"""Awkward data gets plain-language messages, not tracebacks."""
import numpy as np
import pandas as pd
import pytest

from gpplus_gui.data import load_table
from gpplus_gui.state import AppState


def _state(tmp_path, df):
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    s = AppState(project_dir=tmp_path)
    s.load_file(str(p))
    return s


@pytest.mark.parametrize("name,raw,msg", [
    ("x.png", b"\x89PNG", "Unsupported file type"),
    ("e.csv", b"", "is empty"),
    ("h.csv", b"a,b,y\n", "no data rows"),
    ("g.csv", b"\x00\xff\xfe garbage\n\x01", "not a text table"),
])
def test_bad_files(tmp_path, name, raw, msg):
    p = tmp_path / name
    p.write_bytes(raw)
    with pytest.raises(ValueError, match=msg):
        load_table(p)


def test_too_few_rows_and_text_output(tmp_path):
    x = np.linspace(0, 1, 10)
    s = _state(tmp_path, pd.DataFrame({"a": x[:1], "y": x[:1]}))
    assert "at least 3" in s.problems()[0]
    s = _state(tmp_path, pd.DataFrame({"a": x, "b": x ** 2, "y": [f"v{i}" for i in range(10)]}))
    s.spec.set_role("y", "output")
    assert any("not numeric" in p for p in s.problems())


def test_missing_values_and_categorical_only_are_fine(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"c": rng.choice(list("rgb"), 30), "y": rng.normal(size=30)})
    s = _state(tmp_path, df)
    assert s.problems() == [] and s.prepared().X_train.shape[1] == 3
    df2 = pd.DataFrame({"a": rng.normal(size=30), "y": rng.normal(size=30)})
    df2.loc[::4, "a"] = np.nan
    s2 = _state(tmp_path, df2)
    assert s2.problems() == [] and s2.design().dropped_rows == 8
