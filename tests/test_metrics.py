"""The results table: metric registry, rows, export, NCRPS, saved columns."""

import math

import numpy as np

from gpplus_gui import metrics
from gpplus_gui.runfile import GPRun, save_run


def _run(path, rrmse=0.1, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=20)
    mu, sd = y + 0.1 * rng.normal(size=20), np.full(20, 0.3)
    arrays = {"y_test": y.astype(np.float32), "y_test_scaled": y.astype(np.float32), "test_mean": mu[None, :],
              "test_std": sd[None, :], "y_train_original": np.arange(5.0), "theta_init": np.zeros((2, 1)),
              "trace_offsets": np.array([0, 0, 0])}
    man = {"restarts": [{"restart": 0, "loss": 2.0, "n_iter": 7}, {"restart": 1, "loss": 1.0, "n_iter": 9}],
           "selected": 1, "hypers": [{"label": "a"}], "test": {"metrics": {"rrmse": rrmse, "nis": 0.5},
                                                              "prediction_rows": "selected"},
           "train_time_s": 1.5, "settings": {"OBJECTIVE": "map"}}
    return GPRun(save_run(path, man, arrays)), (y, mu, sd)


def test_registry_and_defaults():
    keys = [m.key for m in metrics.METRICS]
    assert len(keys) == len(set(keys))
    assert metrics.DEFAULT_COLUMNS == ["rrmse", "nis", "coverage", "loss", "best", "time", "per_restart"]
    from gpplus_gui.capabilities import KERNEL_FLOWS

    for k in ("ncrps", "r2", *(["kflow"] if KERNEL_FLOWS else []), "train_y_mean", "test_y_std", "train_x_max",
              "n_test"):
        assert k in metrics.BY_KEY and not metrics.BY_KEY[k].default


def test_values_and_ncrps(tmp_path):
    run, (y, mu, sd) = _run(tmp_path / "m_fold1.gprun")
    rows = metrics.fold_rows([tmp_path / "m_fold1.gprun"])
    assert rows[0][0] == "1" and rows[0][2] == 1
    v = metrics.values(rows, ["rrmse", "loss", "iterations", "objective", "train_y_mean", "n_test", "ncrps"])[0]
    assert v["rrmse"] == 0.1 and v["loss"] == 1.0 and v["iterations"] == 9 and v["objective"] == "map"
    assert v["train_y_mean"] == 2.0 and v["n_test"] == 20
    # NCRPS by brute-force numerical integration of the CRPS of each Gaussian predictive
    xs = np.linspace(-8, 8, 20001)
    crps = []
    for yi, m, s in zip(y, mu, sd):
        cdf = 0.5 * (1 + np.vectorize(math.erf)((xs - m) / (s * math.sqrt(2))))
        crps.append(np.trapezoid((cdf - (xs >= yi)) ** 2, xs) if hasattr(np, "trapezoid")
                    else np.trapz((cdf - (xs >= yi)) ** 2, xs))
    assert math.isclose(v["ncrps"], np.mean(crps) / np.std(y.astype(np.float32)), rel_tol=2e-3)


def test_export(tmp_path):
    _run(tmp_path / "m_fold1.gprun")
    _run(tmp_path / "m_fold2.gprun", rrmse=0.2, seed=1)
    rows = metrics.values(metrics.fold_rows([tmp_path / "m_fold1.gprun", tmp_path / "m_fold2.gprun"]),
                          ["rrmse", "coverage", "time"])
    csv = metrics.to_csv(rows, ["rrmse", "coverage", "time"])
    assert csv.splitlines()[0] == "Fold,Test RRMSE,95% coverage,Train time" and csv.splitlines()[2].startswith("2,0.2")
    md = metrics.to_markdown(rows, ["rrmse", "time"])
    assert "| 1 | 0.1000 | 1.50 s |" in md
    tex = metrics.to_latex(rows, ["rrmse", "coverage"])
    assert r"\begin{tabular}{lrr}" in tex and r"95\% coverage" in tex
    assert metrics.model_rows([tmp_path / "m_fold1.gprun"])[0][0] == "GP model 1"


def test_table_columns_persist(tmp_path):
    from gpplus_gui.trainlayout import Layout

    lay = Layout(path=tmp_path / "l.json")
    assert lay.table_columns is None
    lay.table_columns = ["rrmse", "ncrps"]
    lay.save()
    assert Layout.load(tmp_path / "l.json").table_columns == ["rrmse", "ncrps"]


def test_mean_median_std(tmp_path):
    runs = [_run(tmp_path / f"m_fold{k}.gprun", rrmse=r, seed=k)[0] for k, r in ((1, 0.1), (2, 0.2), (3, 0.6))]
    assert metrics.aggregate([0.1, 0.2, 0.6], "median") == (0.2, float(np.std([0.1, 0.2, 0.6])))
    assert metrics.aggregate([None, "3 of 8"], "mean") == (None, None)
    boxes = dict(metrics.summary_boxes(runs))  # defaults: as before
    assert boxes["Test RRMSE (mean over folds)"].startswith("0.3000 ±")
    assert "95% coverage (mean over folds)" not in boxes or "±" not in boxes["95% coverage (mean over folds)"]
    boxes = dict(metrics.summary_boxes(runs, {"rrmse": {"median": True, "median_std": True}}))
    assert list(boxes) == ["Test RRMSE (median over folds)"] and boxes["Test RRMSE (median over folds)"].startswith(
        "0.2000 ±")
    rows = metrics.values(metrics.fold_rows([r.path for r in runs]), ["rrmse", "time"])
    agg = metrics.aggregate_rows(rows, ["rrmse", "time"], {"rrmse": {"mean": True, "median": True, "median_std": True}})
    assert [a["row"] for a in agg] == ["Mean", "Median"] and agg[0]["time"] == "" and "±" in agg[1]["rrmse"]
    assert "±" not in agg[0]["rrmse"]
    md = metrics.to_markdown(rows + agg, ["rrmse", "time"])
    assert "| Median | 0.2000 ± " in md
    tex = metrics.to_latex(rows + agg, ["rrmse"])
    assert r"$\pm$" in tex
    assert metrics.clean_aggs({"rrmse": {"mean_std": True}, "bogus": {"mean": True}}) == {
        "rrmse": {"mean_std": True, "mean": True}}
