import numpy as np
import pandas as pd

from gpplus_gui.state import AppState


def mo_state(tmp_path, n=40):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (n, 2))
    df = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "y1": np.sin(3 * x[:, 0]), "y2": np.sin(3 * x[:, 0]) + x[:, 1]})
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    s = AppState(project_dir=tmp_path)
    s.load_file(str(p))
    s.spec.kernel.multitask = True
    for c in ("y1", "y2"):
        s.spec.set_role(c, "output")
    for c in ("a", "b"):
        s.spec.set_role(c, "continuous")
    return s


def test_spec_design_and_preprocessing(tmp_path):
    s = mo_state(tmp_path)
    assert s.spec.outputs == ["y1", "y2"] and s.spec.is_multi_output and s.problems() == []
    d, p = s.design(), s.prepared()
    assert d.Y.shape == (40, 2) and d.outputs == ["y1", "y2"]
    assert p.Y_train.shape == (32, 2) and p.Y_test.shape == (8, 2) and len(p.y_scalers) == 2
    from gpplus_gui.preprocess import inverse_output

    assert np.allclose(inverse_output(p, 1, p.Y_test[:, 1]), d.Y[p.test_idx, 1])
    s.spec.kernel.multitask = False  # one output again: the others stay outputs but only the first is used
    assert s.spec.outputs == ["y1"] and not s.spec.is_multi_output


def test_problems_for_multi_output(tmp_path):
    s = mo_state(tmp_path)
    s.spec.set_role("y2", "ignore")
    assert any("at least two output" in p for p in s.problems())


def test_script_trains_mtgpr_and_saves_a_multi_output_run(tmp_path):
    import subprocess
    import sys

    from gpplus_gui.codegen import generate_script
    from gpplus_gui.runfile import GPRun

    s = mo_state(tmp_path, n=50)
    s.spec.train.num_inits = 2
    s.spec.train.recording = "full"
    text = generate_script(s.spec)
    assert "MTGPR(" in text and "MultitaskKernel" in text
    (tmp_path / "m.py").write_text(text, encoding="utf-8")
    import os
    from pathlib import Path

    import gpplus_gui

    here = str(Path(gpplus_gui.__file__).resolve().parents[1])  # this checkout's code, not an installed copy
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([here, *[str(Path(p).resolve()) for p in
                                                                os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]])}
    out = subprocess.run([sys.executable, "m.py"], cwd=tmp_path, capture_output=True, text=True, timeout=900, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "y1: Test RRMSE" in out.stdout and "y2: Test RRMSE" in out.stdout
    run = GPRun(tmp_path / f"{s.spec.name}.gprun")
    assert run.is_multi_output and run.outputs == ["y1", "y2"]
    v = run.output_view(1)
    assert v["y_test"].shape == (10,) and v.prediction("test_mean_original").shape == (10,)
    assert v.test_metrics["rrmse"] < 0.5 and run.test_metrics["rrmse"] is not None
    from gpplus_gui import trainlayout

    charts = trainlayout.all_charts(v)  # the Training view's plots work on one output
    assert "parity" in charts and "loss" in charts
    from gpplus_gui import metrics

    from gpplus_gui import predictnew

    pred = predictnew.predict_file(s.df.iloc[:12], v, s.spec, s.design(), s.prepared())
    assert {"y1_pred_mean", "y2_pred_upper95"} <= set(pred.table.columns) and pred.scores["rrmse[y1]"] < 0.5
    vals = metrics.values(metrics.model_rows([run.path], ["mo"]), ["rrmse", "nis"])
    assert [r["row"] for r in vals] == ["mo · y1", "mo · y2"]
    assert abs(vals[1]["rrmse"] - v.test_metrics["rrmse"]) < 1e-3


def test_task_covariance_and_kron_picture():
    import numpy as np

    from gpplus_gui import matrixflow

    W, raw = np.array([[1.0], [0.5]]), np.array([0.0, 0.0])
    B = matrixflow.task_covariance({"covar_module.task_covar_module.covar_factor": W,
                                    "covar_module.task_covar_module.raw_var": raw})
    assert np.allclose(B, W @ W.T + np.log(2) * np.eye(2))
    Kx = np.exp(-np.subtract.outer(np.arange(900.0), np.arange(900.0)) ** 2 / 50)
    svg = matrixflow.multitask_svg(Kx[:800, :800], B, ["a", "b"], 1, True, n_total=900)
    assert "1600 × 1600" in svg and "800 × 800" in svg and "2 × 2" in svg and "800 of 900 rows" in svg


def test_tables_and_study_summary_per_output(tmp_path):
    import numpy as np

    from gpplus_gui import metrics, study, tabledesign
    class FakeRun:
        is_multi_output, outputs = True, ["a", "b"]

        def output_view(self, j):
            return ("view", j)

    rows = metrics.per_output([("m", FakeRun(), None)])
    assert [r[0] for r in rows] == ["m · a", "m · b"] and rows[1][1] == ("view", 1)

    flat = [{"dataset": "d", "model": "mo", "RRMSE": 0.2, "RRMSE[a]": 0.1, "RRMSE[b]": 0.3, "coverage[a]": 0.9},
            {"dataset": "d", "model": "mo", "RRMSE": 0.4, "RRMSE[a]": 0.3, "RRMSE[b]": 0.5, "coverage[a]": 1.0}]
    orig = study.flat_rows
    study.flat_rows = lambda jobs: flat
    try:
        s = study.summary([])
    finally:
        study.flat_rows = orig
    assert np.isclose(s[0]["RRMSE_median[a]"], 0.2) and np.isclose(s[0]["coverage_mean[a]"], 0.95)
    reg = tabledesign.study_columns(s)
    assert reg["RRMSE_median[b]"].label == "RRMSE (median) · b" and reg["RRMSE_median[b]"].better == "lower"
