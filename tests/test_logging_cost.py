"""What recording the training history costs: split of the wall time, logged points, saving time and file size."""

import numpy as np

from gpplus_gui import metrics, trainviz
from gpplus_gui.recording import timing_summary
from gpplus_gui.runfile import add_json, load_run, save_run


def _results():
    return [{"trace": {"fit_s": 3.0, "record_s": 1.0, "n_logged": 40}},
            {"trace": {"fit_s": 5.0, "record_s": 1.0, "iter": np.arange(25)}},  # older trace: no n_logged
            {"trace": {}}]


def test_timing_summary_splits_the_wall_time():
    t = timing_summary(_results())
    assert t["fit_s"] == 8.0 and t["record_s"] == 2.0 and abs(t["record_share"] - 0.2) < 1e-12
    assert t["n_logged"] == 65 and "train_s" not in t
    t = timing_summary(_results(), train_wall_s=10.0)
    assert abs(t["train_s"] - 8.0) < 1e-12 and abs(t["record_wall_s"] - 2.0) < 1e-12 and t["train_wall_s"] == 10.0
    t = timing_summary([{"trace": {}}], train_wall_s=4.0)  # no recording measured: all of it is training
    assert t["train_s"] == 4.0 and t["record_wall_s"] == 0.0


def _run(tmp_path, name, manifest_extra, logging=None):
    manifest = {"hypers": [], "restarts": [{"restart": 0, "loss": 1.0, "wall_s": 6.0, "record_s": 1.0}],
                "selected": 0, "train_time_s": 12.0, "trainer": {"record_every": 5}, **manifest_extra}
    p = save_run(tmp_path / name, manifest, {"trace_offsets": np.array([0, 7], np.int32)})
    if logging is not None:
        add_json(p, "logging.json", logging)
    return load_run(p)


def test_new_run_files_report_the_costs(tmp_path):
    run = _run(tmp_path, "new.gprun", {"timing": {"fit_s": 9.0, "record_s": 1.0, "train_s": 10.8,
                                                   "train_wall_s": 12.0, "record_wall_s": 1.2, "n_logged": 7}},
               {"save_s": 2.5, "test_curve_s": 1.5, "kflow_s": 0.5, "gprun_bytes": 1234})
    log = run.log_info
    assert run.train_time_s == 10.8  # recording taken out
    assert log["log_s"] == 1.2 + 2.5 and log["save_s"] == 2.5 and log["n_logged"] == 7 and log["record_every"] == 5
    assert log["gprun_bytes"] == run.path.stat().st_size and log["train_wall_s"] == 12.0
    assert log["test_curve_s"] == 1.5 and log["kflow_s"] == 0.5
    assert run.mean_restart_time_s == 5.0  # the restart's own time without its recording
    s = run.summary()
    assert s["train_time_s"] == 10.8 and s["log_s"] == 3.7 and s["n_logged"] == 7
    boxes = dict(trainviz.summary_rows(run))
    assert boxes["Train time"] == "10.8 s" and boxes["Logging time (record + save)"] == (
        "3.7 s (saving 2.5 s, test curves 1.5 s, kernel flow 0.5 s)")
    assert boxes["Logged iterations"] == "7 (every 5)" and boxes["Run file"].endswith("KB")
    by_key = {m.key: m for m in metrics.METRICS}
    assert by_key["time"].fn(run) == 10.8 and by_key["log_time"].fn(run) == 3.7


def test_old_run_files_still_load(tmp_path):
    run = _run(tmp_path, "old.gprun", {"timing": {"fit_s": 9.0, "record_s": 1.0}})
    log = run.log_info
    assert run.train_time_s == 12.0  # files from before: the wall clock, as they saved it
    assert log["save_s"] is None and log["log_s"] is None and log["test_curve_s"] is None and log["n_logged"] == 7  # counted from the trace
    assert "Logging time (record + save)" not in dict(trainviz.summary_rows(run))


def test_study_summary_has_the_recording_costs():
    from gpplus_gui import study as S

    job = S.StudyJob.__new__(S.StudyJob)
    rows = [{"RRMSE": 0.1, "NIS": 1.0, "coverage": 0.9, "time_s": 2.0, "n_restarts": 4, "log_s": 3.0, "save_s": 2.5,
             "n_logged": 100, "gprun_bytes": 2048},
            {"RRMSE": 0.2, "NIS": 2.0, "coverage": 1.0, "time_s": 4.0, "n_restarts": 4, "log_s": 5.0, "save_s": 4.5,
             "n_logged": 300, "gprun_bytes": 4096}]
    import unittest.mock as um

    with um.patch.object(S, "flat_rows", lambda jobs: [{"dataset": "d", "model": "m", **r} for r in rows]):
        (row,) = S.summary([job])
    assert row["log_mean_s"] == 4.0 and row["save_mean_s"] == 3.5 and row["n_logged_mean"] == 200
    assert row["gprun_kb_mean"] == 3.0 and row["time_mean_s"] == 3.0
