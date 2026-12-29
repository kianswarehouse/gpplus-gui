from pathlib import Path

import numpy as np
import pandas as pd

from gpplus_gui.session import Session
from gpplus_gui.state import AppState


def _frame():
    x = np.linspace(0, 1, 12)
    return pd.DataFrame({"x": x, "mat": list("abc") * 4, "y": np.sin(x)})


def test_restores_spec_data_and_run(tmp_path):
    s = AppState(project_dir=tmp_path / "proj")
    data = tmp_path / "d.csv"
    _frame().to_csv(data, index=False)
    s.load_file(str(data))
    s.spec.name = "my_model"
    s.spec.train.num_inits = 7
    s.gen.n_train = 33
    s.code_override = "print('edited')"
    run = tmp_path / "proj" / "my_model.gprun"
    run.parent.mkdir(parents=True)
    run.write_bytes(b"run")
    s.run_path = run

    sess = Session(tmp_path / "session")
    assert sess.save(s) and sess.exists()
    assert not sess.save(s)  # nothing changed, nothing written

    r = AppState(project_dir=tmp_path / "elsewhere")
    sess2 = Session(tmp_path / "session")
    assert sess2.restore(r) == []
    assert r.spec.name == "my_model" and r.spec.train.num_inits == 7 and r.gen.n_train == 33
    assert r.code_override == "print('edited')"
    assert r.project_dir == s.project_dir and r.run_path == run
    pd.testing.assert_frame_equal(r.df, s.df)
    assert [v.name for v in r.spec.variables] == ["x", "mat", "y"]


def test_temp_data_and_runs_survive_cleanup(tmp_path):
    s = AppState(project_dir=tmp_path / "proj")
    s.temp_data = True
    data = s.out_dir / "data" / "gen.csv"
    data.parent.mkdir(parents=True)
    _frame().to_csv(data, index=False)
    s.load_file(str(data))
    runs = [s.out_dir / f"m_fold{k}.gprun" for k in (1, 2)]
    for p in runs:
        p.write_bytes(b"x" * 10)
    s.run_path, s.fold_runs = runs[0], list(runs)

    sess = Session(tmp_path / "session")
    sess.save(s)
    s.cleanup_temp()  # what happens when the app closes

    r = AppState(project_dir=tmp_path / "proj")
    notes = Session(tmp_path / "session").restore(r)
    assert notes == []
    assert r.spec.data.path is None and r.df is not None and len(r.df) == 12
    assert r.run_path is not None and r.run_path.parent == sess.runs_dir and r.run_path.read_bytes() == b"x" * 10
    assert [p.name for p in r.fold_runs] == ["m_fold1.gprun", "m_fold2.gprun"]
    assert r.temp_data and r.data_path_for_script()  # the script can still get a data file


def test_missing_files_are_reported(tmp_path):
    s = AppState(project_dir=tmp_path / "proj")
    data = tmp_path / "d.csv"
    _frame().to_csv(data, index=False)
    s.load_file(str(data))
    s.run_path = tmp_path / "gone.gprun"
    sess = Session(tmp_path / "session")
    sess.save(s)
    data.unlink()
    r = AppState()
    notes = Session(tmp_path / "session").restore(r)
    assert len(notes) == 2 and r.df is not None and r.run_path is None and r.spec.data.path is None


def test_clear(tmp_path):
    s = AppState(project_dir=tmp_path / "proj")
    sess = Session(tmp_path / "session")
    sess.save(s)
    sess.clear()
    assert not sess.exists()
