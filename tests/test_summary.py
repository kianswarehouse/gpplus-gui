"""The experiment bar's summaries, the Runs list and the remembered window layout."""

from pathlib import Path
from types import SimpleNamespace

from gpplus_gui import summary
from gpplus_gui.spec import ModelSpec, VariableSpec
from gpplus_gui.uiprefs import CODE_WIDTHS, UiPrefs


def _spec(**train) -> ModelSpec:
    spec = ModelSpec()
    spec.variables = [VariableSpec("x1"), VariableSpec("x2"), VariableSpec("y", "output")]
    for k, v in train.items():
        setattr(spec.train, k, v)
    return spec


def _run(path, rrmse=None, nis=None, spec=None):
    return SimpleNamespace(path=Path(path), test_metrics={"rrmse": rrmse, "nis": nis}, spec=spec)


def test_texts():
    spec = _spec()
    assert summary.kernel_text(spec) == "σ² × RBF"
    assert summary.data_text(spec, None) == "No data yet"
    assert summary.data_text(spec, 1234) == "1,234 rows · 2 inputs → y · 20% test"
    spec.preprocess.n_folds = 5
    assert summary.data_text(spec, 10).endswith("5 folds")
    spec.preprocess.run_all_folds = False
    assert summary.data_text(spec, 10).endswith("fold 1 of 5")
    t = summary.trainer_text(_spec(num_inits=1, parallel=True))
    assert t.startswith("L-BFGS · MLE · 1 restart · CPU") and "parallel" not in t
    assert "Adam" in summary.trainer_text(_spec(optimizer="adam"))
    spec.kernel.mean = "zero"
    assert summary.model_text(spec) == "σ² × RBF · zero mean"


def test_kernel_text_composed():
    spec = _spec()
    spec.kernel.custom = True
    spec.kernel.expr = [{"t": "s"}, {"t": "op", "v": "*"}, {"t": "k", "kind": "gaussian"}, {"t": "op", "v": "+"},
                        {"t": "k", "kind": "periodic"}]
    assert summary.kernel_text(spec) == "σ² × RBF + Periodic"


def test_run_record_and_compare(tmp_path):
    spec = _spec()
    one = summary.run_record(_run(tmp_path / "a.gprun", 0.2, 0.5), spec, started=0)
    assert one["folds"] == 1 and one["rrmse"] == 0.2 and one["model"] == "σ² × RBF"
    folds = summary.run_record([_run(tmp_path / "b_fold1.gprun", 0.1, 1.0), _run(tmp_path / "b_fold2.gprun", 0.3)],
                               None)
    assert folds["folds"] == 2 and abs(folds["rrmse"] - 0.2) < 1e-12 and folds["nis"] == 1.0
    assert folds["model"] == ""  # an edited script: nothing claims to describe it
    saved = _spec()
    saved.kernel.kind = "matern"
    from_file = summary.run_record(_run(tmp_path / "c.gprun", 0.1, spec=saved.to_dict()), spec)
    assert from_file["model"] == "σ² × Matern"  # the run file's own spec wins

    recs = []
    for i in range(summary.MAX_RECENT + 3):
        recs = summary.add_record(recs, {"path": f"r{i}"})
    assert len(recs) == summary.MAX_RECENT and recs[0]["path"] == f"r{summary.MAX_RECENT + 2}"
    recs = summary.add_record(recs, {"path": recs[3]["path"], "new": True})
    assert recs[0].get("new") and len({r["path"] for r in recs}) == len(recs)
    again = summary.add_record(recs, {"path": recs[0]["path"], "mtime": 5.0})  # same name, a later run
    assert len(again) == len(recs) and again[0]["mtime"] == 5.0 and again[1].get("new")

    assert summary.change_text(0.08, 0.1) == "▼ 20%"
    assert summary.change_text(0.11, 0.1) == "▲ 10%"
    assert summary.change_text(0.1, 0.1) == "= same"
    assert summary.change_text(None, 0.1) == "" and summary.change_text(0.1, 0) == ""

    (tmp_path / "a.gprun").write_text("x")
    assert [r["path"] for r in summary.existing([one, folds])] == [one["path"]]
    rec = summary.run_record(_run(tmp_path / "a.gprun", 0.1), spec)
    assert not summary.overwritten(rec)
    import os
    os.utime(tmp_path / "a.gprun", (rec["mtime"] + 10, rec["mtime"] + 10))
    assert summary.overwritten(rec)


def test_ui_prefs_round_trip(tmp_path):
    path = tmp_path / "ui.json"
    p = UiPrefs.load(path)
    assert p.console_open and p.code_width in CODE_WIDTHS
    p.builder_width, p.console_open, p.code_width = 600, False, "L"
    p.save(path)
    q = UiPrefs.load(path)
    assert (q.builder_width, q.console_open, q.code_width) == (600, False, "L")
    path.write_text('{"builder_width": 5, "code_width": "XXL", "unknown": 1}')
    r = UiPrefs.load(path)
    assert r.builder_width == 320 and r.code_width == "M"
    path.write_text("not json")
    assert UiPrefs.load(path).builder_width == UiPrefs().builder_width


def test_runs_list_survives_a_restart(tmp_path):
    import numpy as np
    import pandas as pd

    from gpplus_gui.session import Session
    from gpplus_gui.state import AppState

    s = AppState(project_dir=tmp_path / "proj")
    data = tmp_path / "d.csv"
    pd.DataFrame({"x": np.linspace(0, 1, 6), "y": np.arange(6.0)}).to_csv(data, index=False)
    s.load_file(str(data))
    kept, gone = tmp_path / "kept.gprun", tmp_path / "gone.gprun"
    kept.write_bytes(b"run")
    s.recent_runs = [{"path": str(kept), "rrmse": 0.1}, {"path": str(gone), "rrmse": 0.2}]
    Session(tmp_path / "session").save(s)
    r = AppState(project_dir=tmp_path / "x")
    Session(tmp_path / "session").restore(r)
    assert [x["path"] for x in r.recent_runs] == [str(kept)]  # a run file that is gone is dropped
