import json
"""The .gprun file: written by generated scripts, read back with numpy only."""
import subprocess
import sys

import numpy as np
import pytest

from gpplus_gui.codegen import generate_script
from gpplus_gui.runfile import add_json, fold_of, load_run, save_run, script_runs, summarize_runs


def test_roundtrip(tmp_path):
    arrays = {"theta_init": np.ones((2, 3)), "trace_offsets": np.array([0, 2, 3], np.int32),
              "trace_iter": np.array([1, 2, 1], np.int32), "trace_loss": np.zeros(3, np.float32),
              "trace_theta": np.arange(9, dtype=np.float32).reshape(3, 3), "state/a.b": np.array(1.5)}
    manifest = {"hypers": [{"name": f"h{i}", "label": f"h{i}"} for i in range(3)],
                "restarts": [{"restart": 0, "loss": 1.0}, {"restart": 1, "loss": float("nan")}], "selected": 0}
    p = save_run(tmp_path / "x.gprun", manifest, arrays)
    run = load_run(p)
    assert run.restarts[1]["loss"] is None  # NaN stored as null
    it, loss, theta = run.trace(1)
    assert it.tolist() == [1] and theta.tolist() == [[6, 7, 8]]
    assert float(run.state_dict()["a.b"]) == 1.5
    add_json(p, "spec.json", {"name": "x"})
    assert load_run(p).spec == {"name": "x"}


@pytest.mark.parametrize("optimizer", ["lbfgs", "adam"])
def test_script_writes_run_file(mixed_spec, tmp_path, optimizer):
    mixed_spec.train.num_inits = 3
    mixed_spec.train.optimizer = optimizer
    mixed_spec.train.num_epochs = 30
    (tmp_path / "m.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    out = subprocess.run([sys.executable, "m.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    run = load_run(tmp_path / f"{mixed_spec.name}.gprun")
    R, P = run.n_restarts, len(run.hypers)
    assert R == 3 and run["theta_final"].shape == (R, P) and run["trace_theta"].shape[1] == P
    assert run.selected == int(np.argmin([r["loss"] for r in run.restarts]))
    it, loss, theta = run.trace(run.selected)
    assert len(it) > 1 and np.all(np.diff(it) > 0)
    if optimizer == "lbfgs":  # the last L-BFGS iterate is the restart's result
        assert np.allclose(theta[-1], run["theta_final"][run.selected], atol=1e-4)
        assert loss[-1] == pytest.approx(run.restarts[run.selected]["loss"], rel=1e-4)
    assert any("Lengthscale" in lbl and lbl.endswith(", a") for lbl in run.hyper_labels)
    m = run.test_metrics
    assert m["rrmse"] > 0 and 0 <= m["coverage95"] <= 1 and np.isfinite(m["nlpd"])
    assert run["test_mean"].shape == (1, len(run["test_idx"]))  # the selected restart's predictions only
    assert run.manifest["test"]["prediction_rows"] == "selected" and run.manifest["version"] == 2
    assert "X_test" not in run  # nD: the data file has the test rows at test_idx
    assert run["y_test"].dtype == np.float32 and run.prediction("test_std").shape == (len(run["test_idx"]),)
    assert run.restarts[run.selected]["test_rrmse"] == pytest.approx(m["rrmse"], rel=1e-5)
    assert np.isfinite(run.restarts[0]["init_loss"])
    assert summarize_runs([run.path]).shape[0] == 1


def test_training_charts(mixed_spec, tmp_path):
    import json

    from gpplus_gui import trainviz

    mixed_spec.train.num_inits = 3
    (tmp_path / "m.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    subprocess.run([sys.executable, "m.py"], cwd=tmp_path, check=True, capture_output=True, timeout=600)
    run = load_run(tmp_path / f"{mixed_spec.name}.gprun")
    opts = [trainviz.loss_chart(run), trainviz.trajectory_chart(run, 0), trainviz.finals_chart(run),
            trainviz.restart_test_chart(run), trainviz.parity_chart(run), trainviz.zscore_chart(run)]
    for o in opts:
        assert o is not None and o["series"]
        json.dumps(o, allow_nan=False)  # the browser needs strict JSON
    assert dict(trainviz.summary_rows(run))["Selected restart"].startswith(f"#{run.selected}")


def test_deployment_mode(mixed_spec, tmp_path):
    import os

    from gpplus_gui import trainviz
    from gpplus_gui.livetrace import ENV

    mixed_spec.train.num_inits = 3
    mixed_spec.train.deployment_mode = True
    (tmp_path / "m.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    live = tmp_path / "live"
    live.mkdir()
    subprocess.run([sys.executable, "m.py"], cwd=tmp_path, check=True, capture_output=True, timeout=600,
                   env=dict(os.environ, **{ENV: str(live)}))
    assert list(live.glob("r*.jsonl"))
    for f in live.glob("s*.jsonl"):  # only the kernel flow rho (training data): never a live test score
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.startswith("[")]
        assert rows and all(r[1] is None and r[2] is None and r[3] is not None for r in rows)
    run = load_run(tmp_path / f"{mixed_spec.name}.gprun")
    assert run.manifest["test"]["per_restart"] is False
    assert run["test_mean"].shape[0] == 1  # predictions of the selected restart only
    scored = [r for r in run.restarts if "test_rrmse" in r]
    assert [r["restart"] for r in scored] == [run.selected]
    assert run.test_metrics["rrmse"] == pytest.approx(scored[0]["test_rrmse"], rel=1e-5)
    assert run["trace_theta"].shape[0] > 0  # training histories of every restart are kept
    assert trainviz.restart_test_chart(run) is None
    assert trainviz.parity_chart(run) is not None and trainviz.zscore_chart(run) is not None


def test_live_files_and_timing(mixed_spec, tmp_path):
    import os

    from gpplus_gui import trainviz
    from gpplus_gui.livetrace import ENV, MAX_POINTS, LiveRun

    mixed_spec.train.num_inits = 3
    (tmp_path / "m.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    live = tmp_path / "live"
    live.mkdir()
    out = subprocess.run([sys.executable, "m.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                         env=dict(os.environ, **{ENV: str(live)}))
    assert out.returncode == 0, out.stderr[-2000:]
    assert "recording the history took" in out.stdout
    run = load_run(tmp_path / f"{mixed_spec.name}.gprun")
    t = run.manifest["timing"]
    assert t["fit_s"] > 0 and t["record_s"] > 0 and 0 < t["record_share"] < 1
    assert all(r["fit_s"] is not None and r["record_s"] is not None for r in run.restarts)
    lr = LiveRun(live)
    assert lr.poll() and lr.n_restarts == 3 and all(r["done"] for r in lr.restarts)
    assert lr.hyper_labels == run.hyper_labels  # same keys as the saved run, so the layout matches
    for r in range(3):  # live rows are the saved history (rounded), thinned to at most MAX_POINTS
        it, loss, theta = lr.trace(r)
        it2, loss2, theta2 = run.trace(r)
        assert len(it) == min(len(it2), MAX_POINTS) and it[0] == it2[0] and it[-1] == it2[-1]
        pos = np.searchsorted(it2, it)
        assert np.array_equal(it2[pos], it)  # every live iteration is a saved one
        assert np.allclose(loss, loss2[pos], rtol=1e-5)
    assert lr.selected == run.selected
    assert trainviz.loss_chart(lr)["series"] and trainviz.trajectory_chart(lr, 0)["series"]
    assert "3 of 3 restarts done" in lr.status()
    # test scores while training, from the main process (deployment mode is off)
    assert "Live test scores:" in out.stdout and "test_curve_offsets" in lr
    for r in range(3):
        it, rr = lr.test_curve(r, "rrmse")
        _, nis = lr.test_curve(r, "nis")
        assert it[0] == 0 and len(it) >= 2 and np.all(np.diff(it) > 0) and len(nis) == len(it)
        assert it[-1] == lr.trace(r)[0][-1]  # the final iterate is scored
        if mixed_spec.train.optimizer == "lbfgs":
            assert rr[-1] == pytest.approx(run.restarts[r]["test_rrmse"], rel=1e-2)
    from gpplus_gui import trainlayout

    assert len(trainlayout.chart(lr, "rrmse_vs_iter")["series"]) == 3
    assert not lr.poll()  # nothing new
    labels = dict(trainviz.summary_rows(run))
    assert "Recording time (not training)" in labels


def test_no_live_files_without_env(mixed_spec, tmp_path):
    mixed_spec.train.num_inits = 2
    (tmp_path / "m.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    env = {k: v for k, v in __import__("os").environ.items() if k != "GPPLUS_GUI_LIVE"}
    subprocess.run([sys.executable, "m.py"], cwd=tmp_path, check=True, capture_output=True, timeout=600, env=env)
    assert not list(tmp_path.glob("**/r000.jsonl"))


def test_test_curves_and_deployment_view(mixed_spec, tmp_path):
    from gpplus_gui import trainlayout, trainviz

    mixed_spec.train.num_inits = 3
    (tmp_path / "m.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    subprocess.run([sys.executable, "m.py"], cwd=tmp_path, check=True, capture_output=True, timeout=600)
    run = load_run(tmp_path / f"{mixed_spec.name}.gprun")
    assert run.manifest["test"]["test_curve_time_s"] >= 0
    for r in range(run.n_restarts):
        it, rr = run.test_curve(r, "rrmse")
        _, nis = run.test_curve(r, "nis")
        assert it[0] == 0 and np.all(np.diff(it) > 0) and len(it) <= 31 and len(nis) == len(it)
        if mixed_spec.train.optimizer == "lbfgs":  # the last iterate is the restart's result
            assert rr[-1] == pytest.approx(run.restarts[r]["test_rrmse"], rel=1e-3)
            assert nis[-1] == pytest.approx(run.restarts[r]["test_nis"], rel=1e-3)
    full = trainlayout.all_charts(run)
    assert {"rrmse_vs_iter", "nis_vs_iter", "rrmse_vs_loss"} <= set(full)
    assert len(full["rrmse_vs_iter"]["series"]) == run.n_restarts
    dep = trainlayout.all_charts(run, deployment=True)
    assert not {"rrmse_vs_iter", "nis_vs_iter", "rrmse_vs_loss", "nis_vs_loss"} & set(dep)
    assert "loss" in dep



def test_fold_runs_leave_out_an_older_plain_run(tmp_path):
    """A fold run writes only <name>_fold<k>.gprun: a <name>.gprun beside them is an earlier run and
    must not become a row (fold None) of the fold table, its count, its stats or a "None" checkbox."""
    import os
    import time
    from types import SimpleNamespace

    from gpplus_gui.app import MainPage

    manifest = {"hypers": [], "restarts": [{"restart": 0, "loss": 1.0}], "selected": 0}
    plain = save_run(tmp_path / "m.gprun", manifest, {})
    os.utime(plain, (time.time() - 3600,) * 2)
    started = time.time()
    folds = [save_run(tmp_path / f"m_fold{k}.gprun", {**manifest, "fold": k}, {}) for k in (2, 10, 1)]
    assert fold_of(plain) is None and [fold_of(p) for p in folds] == [2, 10, 1]
    assert [fold_of(p) for p in script_runs(tmp_path, "m", since=started)] == [1, 2, 10]
    os.utime(plain, None)  # even when the plain file looks new (e.g. no start time), folds win
    assert [fold_of(p) for p in script_runs(tmp_path, "m")] == [1, 2, 10]
    for p in folds:
        p.unlink()
    assert script_runs(tmp_path, "m", since=started) == [plain]  # a run without folds
    assert script_runs(tmp_path, "other") == []
    # a session saved by an older version may list the plain file among the folds: the table skips it
    page = SimpleNamespace(s=SimpleNamespace(fold_runs=[plain, tmp_path / "m_fold1.gprun", tmp_path / "m_fold2.gprun"]))
    assert [fold_of(p) for p in MainPage.fold_runs.fget(page)] == [1, 2]


def test_old_files_with_every_restarts_predictions(tmp_path):
    """Version 1 files (and keep_restart_predictions=True) have one prediction row per restart."""
    preds = np.arange(6, dtype=np.float32).reshape(3, 2)
    manifest = {"hypers": [], "restarts": [{"restart": r, "loss": 1.0} for r in range(3)], "selected": 2,
                "test": {"n": 2, "per_restart": True}}
    p = save_run(tmp_path / "old.gprun", manifest, {"test_mean": preds})
    assert load_run(p).prediction("test_mean").tolist() == [4, 5]
    manifest["test"]["prediction_rows"] = "selected"
    p = save_run(tmp_path / "new.gprun", manifest, {"test_mean": preds[2:]})
    assert load_run(p).prediction("test_mean").tolist() == [4, 5]


def test_light_recording_end_to_end(mixed_spec, tmp_path):
    """Light recording: every 5th iteration, no test curves; the skipped plots show a note instead."""
    from gpplus_gui import trainlayout, trainviz

    mixed_spec.train.recording = "light"
    mixed_spec.train.num_inits = 2
    (tmp_path / "m.py").write_text(generate_script(mixed_spec), encoding="utf-8")
    out = subprocess.run([sys.executable, "m.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    run = load_run(tmp_path / f"{mixed_spec.name}.gprun")
    assert trainviz.light_recording(run) and "test_curve_offsets" not in run
    charts = trainlayout.all_charts(run)
    assert "Not recorded" in charts["rrmse_vs_iter"]["graphic"][0]["style"]["text"]
    assert run.restarts and charts["parity"]["series"]
