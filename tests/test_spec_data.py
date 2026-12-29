import numpy as np
import pandas as pd
import pytest

from gpplus_gui.data import build_design, frame_from_arrays, load_table
from gpplus_gui.preprocess import prepare
from gpplus_gui.spec import ModelSpec


def test_roles_guessed(mixed_spec):
    assert mixed_spec.continuous == ["a", "b"]
    assert mixed_spec.categorical == ["mat"]
    assert mixed_spec.sources == ["src"]
    assert mixed_spec.output == "y"
    assert mixed_spec.problems() == []


def test_spec_json_roundtrip(mixed_spec, tmp_path):
    path = mixed_spec.save(tmp_path / "p.gpplus.json")
    again = ModelSpec.load(path)
    assert again.to_dict() == mixed_spec.to_dict()


def test_only_one_output(mixed_spec):
    mixed_spec.set_role("a", "output")
    assert mixed_spec.output == "a"
    assert mixed_spec.role_of("y") == "ignore"


@pytest.mark.parametrize("suffix", [".csv", ".xlsx", ".npz", ".npy"])
def test_loaders(tmp_path, suffix):
    X = np.arange(12, dtype=float).reshape(4, 3)
    y = np.array([1.0, 2.0, 3.0, 4.0])
    path = tmp_path / f"d{suffix}"
    if suffix == ".csv":
        frame_from_arrays(X, y).to_csv(path, index=False)
    elif suffix == ".xlsx":
        frame_from_arrays(X, y).to_excel(path, index=False)
    elif suffix == ".npz":
        np.savez(path, X=X, y=y)
    else:
        np.save(path, np.column_stack([X, y]))
    df = load_table(path)
    assert df.shape == (4, 4)
    assert np.allclose(df.to_numpy(dtype=float)[:, :3], X)


def test_design_onehot(mixed_df, mixed_spec):
    d = build_design(mixed_df, mixed_spec)
    assert d.cont_cols == [0, 1]
    assert d.cat_cols == [[2, 3, 4]]
    assert d.source_cols == [5, 6]
    assert np.allclose(d.X[:, 2:5].sum(1), 1) and np.allclose(d.X[:, 5:7].sum(1), 1)


def test_missing_rows_dropped(mixed_df, mixed_spec):
    mixed_df.loc[3, "a"] = np.nan
    assert build_design(mixed_df, mixed_spec).dropped_rows == 1


@pytest.mark.parametrize("xs,ys", [("standardize", "standardize"), ("minmax", "log"), ("none", "none"),
                                   ("yeo_johnson", "yeo_johnson"), ("beta", "unit")])
def test_scaling(mixed_df, mixed_spec, xs, ys):
    mixed_spec.preprocess.x_scaling, mixed_spec.preprocess.y_scaling = xs, ys
    d = build_design(mixed_df, mixed_spec)
    p = prepare(d, mixed_spec.preprocess, mixed_spec.continuous, mixed_spec.output)
    Xc = p.X_train[:, :2]
    if xs in ("standardize", "yeo_johnson"):
        assert np.allclose(Xc.mean(0), 0) and np.allclose(Xc.std(0), 1)
    if xs == "minmax":
        assert np.allclose(Xc.min(0), -1) and np.allclose(Xc.max(0), 1)
    if xs == "beta":
        assert Xc.min() > -1 and Xc.max() < 1
    assert np.allclose(p.X_train[:, 2:], d.X[p.train_idx, 2:])  # one-hot untouched
    assert np.allclose(p.scaler.inverse_y(p.y_train), d.y[p.train_idx])


def test_override_and_defaults(mixed_df, mixed_spec):
    pp = mixed_spec.preprocess
    assert pp.transform_for("a") == ("minmax", {}) and pp.transform_for("y", True) == ("standardize", {})
    pp.overrides["b"] = {"kind": "log", "params": {"shift": 5.0}}
    d = build_design(mixed_df, mixed_spec)
    p = prepare(d, pp, mixed_spec.continuous, mixed_spec.output)
    logb = np.log(d.X[p.train_idx, 1] + 5.0)
    assert np.allclose(p.X_train[:, 1], (logb - logb.mean()) / logb.std())
    pp.overrides["y"] = {"kind": "beta", "params": {}}
    assert any("output" in m for m in mixed_spec.problems())


@pytest.mark.parametrize("kind,params", [("yeo_johnson", {"lam": 0.0}), ("yeo_johnson", {"lam": 2.0}),
                                         ("yeo_johnson", {"lam": -0.7}), ("log", {"shift": 1.0}), ("minmax", {})])
def test_inverse_roundtrip(kind, params):
    from gpplus_gui.transforms import FORWARD, INVERSE

    y = np.random.default_rng(0).normal(size=50) * 3
    tr, te, st = FORWARD[kind](y, y[:5], **params) if kind != "log" else FORWARD[kind](np.abs(y), np.abs(y[:5]), **params)
    assert np.allclose(INVERSE[kind](tr, st), y if kind != "log" else np.abs(y))


def test_categorical_detection_and_warning():
    from gpplus_gui.data import categorical_warnings, default_variables, looks_categorical

    df = pd.DataFrame({"x": np.linspace(0, 1, 40), "grade": np.tile([1, 2, 3, 4], 10),
                       "mat": ["a", "b"] * 20, "y": np.arange(40.0)})
    assert looks_categorical(df["grade"]) and looks_categorical(df["mat"]) and not looks_categorical(df["x"])
    spec = ModelSpec(variables=default_variables(df))
    assert spec.role_of("grade") == "categorical" and spec.role_of("mat") == "categorical"
    assert categorical_warnings(df, spec) == {}
    spec.set_role("grade", "continuous")
    assert "grade" in categorical_warnings(df, spec)
