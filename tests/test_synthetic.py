"""Synthetic problems and the train/test label column."""
import subprocess
import sys

import numpy as np
import pytest

from gpplus_gui import synthetic
from gpplus_gui.codegen import generate_script
from gpplus_gui.data import build_design, default_variables
from gpplus_gui.preprocess import prepare
from gpplus_gui.runfile import load_run
from gpplus_gui.spec import ModelSpec


@pytest.mark.parametrize("problem", list(synthetic.PROBLEMS))
@pytest.mark.parametrize("sampling", list(synthetic.SAMPLINGS))
def test_generate(problem, sampling):
    g = synthetic.GenSpec(problem=problem, dims=3, n_train=17, n_test=33, train_noise=0.1, same_noise=False,
                          sampling=sampling, seed=4)
    df = synthetic.generate(g)
    assert len(df) == 50 and (df.split == "train").sum() == 17 and (df.split == "test").sum() == 33
    X = df.drop(columns=["y", "split"]).to_numpy()
    p = synthetic.PROBLEMS[problem]
    bounds = np.array(p.bounds if p.dims else [p.bounds] * g.n_inputs)
    assert X.shape[1] == g.n_inputs and np.all(X >= bounds[:, 0]) and np.all(X <= bounds[:, 1])
    assert np.all(np.isfinite(df.y))
    assert synthetic.generate(g).equals(df)  # the seed makes it reproducible
    test = df[df.split == "test"]
    assert np.allclose(test.y, p.fn(test.drop(columns=["y", "split"]).to_numpy()))  # test noise 0 by default


def test_lhs_is_stratified():
    rng = np.random.default_rng(0)
    U = synthetic.unit_samples(10, 2, "lhs", rng)
    for j in range(2):
        assert sorted(np.floor(U[:, j] * 10).astype(int).tolist()) == list(range(10))


def test_split_column_end_to_end(tmp_path):
    g = synthetic.GenSpec(problem="sine_1d", n_train=12, n_test=50, train_noise=0.02, same_noise=False, seed=1)
    df = synthetic.generate(g)
    path = tmp_path / "gen.csv"
    df.to_csv(path, index=False)
    spec = ModelSpec(name="gen", variables=default_variables(df))
    spec.data.path, spec.data.generator = str(path), g.to_dict()
    spec.train.num_inits = 16
    assert spec.split_column == "split" and spec.continuous == ["x"] and spec.output == "y"
    p = prepare(build_design(df, spec), spec.preprocess, spec.continuous, spec.output)
    assert len(p.train_idx) == 12 and len(p.test_idx) == 50
    (tmp_path / "gen.py").write_text(generate_script(spec), encoding="utf-8")
    out = subprocess.run([sys.executable, "gen.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test NIS" in out.stdout and "Train rows: 12, test rows: 50" in out.stdout
    run = load_run(tmp_path / "gen.gprun")
    assert run["train_idx"].tolist() == p.train_idx.tolist()
    m = run.test_metrics
    assert m["rrmse"] < 0.3 and m["nis"] > 0
    printed = float(out.stdout.split("Test NIS: ")[1].split()[0])
    assert printed == pytest.approx(m["nis"], rel=1e-3)
    from gpplus_gui import trainviz
    assert trainviz.fit_1d_chart(run)["series"]


@pytest.mark.parametrize("sampling", list(synthetic.SAMPLINGS))
def test_folds_are_nested_and_disjoint(sampling):
    base = dict(problem="ackley", dims=3, n_train=16, n_test=64, train_noise=0.05, sampling=sampling)
    five = synthetic.generate(synthetic.GenSpec(n_folds=5, **base))
    ten = synthetic.generate(synthetic.GenSpec(n_folds=10, **base))
    assert ten.iloc[: len(five)].equals(five)  # test set and folds 1-5 identical, noise included
    assert sorted(ten.split.unique()) == sorted(["test"] + [f"train_{k}" for k in range(1, 11)])
    X = ten[["x1", "x2", "x3"]].to_numpy()
    assert len(np.unique(X.round(12), axis=0)) == len(X)  # no point used twice


def test_same_noise():
    g = synthetic.GenSpec(problem="sine_1d", n_train=10, n_test=400, train_noise=0.1, test_noise=0.0, seed=3)
    test = synthetic.generate(g).query("split == 'test'")
    clean = synthetic.PROBLEMS["sine_1d"].fn(test[["x"]].to_numpy())
    assert np.std(test.y - clean) > 0.05  # same_noise (default) gives the test rows train's noise
    g.same_noise = False
    test = synthetic.generate(g).query("split == 'test'")
    assert np.allclose(test.y, synthetic.PROBLEMS["sine_1d"].fn(test[["x"]].to_numpy()))


def test_fold_script(tmp_path):
    from gpplus_gui.state import AppState

    df = synthetic.generate(synthetic.GenSpec(problem="sine_1d", n_train=12, n_folds=3, n_test=40, train_noise=0.02))
    df.to_csv(tmp_path / "f.csv", index=False)
    st = AppState(project_dir=tmp_path)
    st.load_file(str(tmp_path / "f.csv"))
    st.spec.name, st.spec.train.num_inits = "f", 4
    assert st.spec.preprocess.n_folds == 3
    st.spec.preprocess.train_fold = 2
    st.changed()
    p = st.prepared()
    assert set(df.split.iloc[p.train_idx]) == {"train_2"} and len(p.test_idx) == 40
    (tmp_path / "f.py").write_text(generate_script(st.spec), encoding="utf-8")
    out = subprocess.run([sys.executable, "f.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    runs = [load_run(tmp_path / f"f_fold{k}.gprun") for k in (1, 2, 3)]
    assert runs[1]["train_idx"].tolist() == p.train_idx.tolist()
    assert all(r["test_idx"].tolist() == p.test_idx.tolist() for r in runs)
    assert "Mean" in out.stdout


def test_folds_live_and_combined_view(tmp_path):
    import os

    from gpplus_gui import trainlayout, trainviz
    from gpplus_gui.livetrace import ENV, LiveRun
    from gpplus_gui.multirun import MultiRun, combine
    from gpplus_gui.state import AppState

    df = synthetic.generate(synthetic.GenSpec(problem="sine_1d", n_train=12, n_folds=3, n_test=40, train_noise=0.02))
    df.to_csv(tmp_path / "f.csv", index=False)
    st = AppState(project_dir=tmp_path)
    st.load_file(str(tmp_path / "f.csv"))
    st.spec.name, st.spec.train.num_inits = "f", 3
    st.changed()
    (tmp_path / "f.py").write_text(generate_script(st.spec), encoding="utf-8")
    live = tmp_path / "live"
    live.mkdir()
    out = subprocess.run([sys.executable, "f.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                         env=dict(os.environ, **{ENV: str(live)}))
    assert out.returncode == 0, out.stderr[-2000:]
    lr = LiveRun(live)
    lr.poll()
    assert lr.fold == 3 and lr.n_folds == 3 and lr.n_restarts == 3  # the last fold, not a mix
    assert lr.status().startswith("Fold 3 of 3")
    paths = [tmp_path / f"f_fold{k}.gprun" for k in (1, 2, 3)]
    runs = [load_run(p) for p in paths]
    assert [r.manifest["fold"] for r in runs] == [1, 2, 3]
    m = combine([paths[0], paths[2]], [1, 3])
    assert isinstance(m, MultiRun) and m.n_restarts == 6 and len(m.selected_set) == 2
    assert m.fold_of(4) == 3 and m.highlight_color(0) != m.highlight_color(5)
    charts = trainlayout.all_charts(m)
    assert {"loss", "rrmse_vs_iter", "finals", "parity"} <= set(charts)  # parity: every fold's test points
    colors = {s["lineStyle"]["color"] for s in charts["loss"]["series"] if s["lineStyle"]["width"] > 2}
    assert len(colors) == 2  # one highlight colour per fold
    dep = trainlayout.all_charts(m, deployment=True)
    assert "rrmse_vs_iter" not in dep and "loss" in dep  # no test data while training
    rows = dict(m.summary_rows())
    assert rows["Folds shown"] == "1, 3" and "±" in rows["Test RRMSE (mean over folds)"]
    assert isinstance(combine([paths[1]], [2]), type(runs[0]))
    assert dict(trainviz.summary_rows(runs[0]))
