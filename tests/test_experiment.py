import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from gpplus_gui import experiment as E
from gpplus_gui.state import AppState


def _frame():
    x = np.linspace(0, 1, 12)
    return pd.DataFrame({"x": x, "mat": list("abc") * 4, "y": np.sin(x)})


def _state(tmp_path, runs=0):
    s = AppState(project_dir=tmp_path / "proj")
    data = tmp_path / "d.csv"
    _frame().to_csv(data, index=False)
    s.load_file(str(data))
    s.spec.name = "my_model"
    s.spec.train.num_inits = 7
    s.gen.n_train = 33
    paths = []
    for k in range(1, runs + 1):
        p = tmp_path / "proj" / f"my_model_fold{k}.gprun"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"run %d" % k)
        paths.append(p)
    if paths:
        s.run_path, s.fold_runs = paths[0], list(paths) if len(paths) > 1 else []
    return s


def test_round_trip_restores_setup_data_and_runs(tmp_path):
    s = _state(tmp_path, runs=2)
    path = E.save_experiment(tmp_path / "exps" / "wing rbf", s, notes="first try")
    assert path.name == "wing rbf.gpexp"
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
    assert {"experiment.json", "data.csv", "runs/my_model_fold1.gprun", "runs/my_model_fold2.gprun"} <= names
    info = E.read_info(path)
    assert info["trained"] and info["notes"] == "first try" and info["data"]["rows"] == 12

    (tmp_path / "d.csv").unlink()  # the original data file is gone: the experiment still opens
    r = AppState(project_dir=tmp_path / "other")
    notes = E.open_experiment(path, r, root=tmp_path / "open")
    assert notes == []
    assert r.spec.name == "my_model" and r.spec.train.num_inits == 7 and r.gen.n_train == 33
    pd.testing.assert_frame_equal(r.df, s.df)
    assert r.run_path.read_bytes() == b"run 1"
    assert [p.read_bytes() for p in r.fold_runs] == [b"run 1", b"run 2"]
    assert r.experiment_file == path.resolve() and r.project_file is None
    # opening again reuses the unpacked folder
    r2 = AppState(project_dir=tmp_path / "other")
    E.open_experiment(path, r2, root=tmp_path / "open")
    assert r2.run_path == r.run_path


def test_untrained_experiment_and_changed_data_note(tmp_path):
    s = _state(tmp_path)
    path = E.save_experiment(tmp_path / "e.gpexp", s)
    assert not E.read_info(path)["trained"]
    df = _frame()
    df.loc[0, "y"] = 99.0
    df.to_csv(tmp_path / "d.csv", index=False)
    r = AppState(project_dir=tmp_path / "p")
    notes = E.open_experiment(path, r, root=tmp_path / "open")
    assert r.run_path is None and r.fold_runs == []
    assert any("changed" in n for n in notes)
    assert r.df.loc[0, "y"] == pytest.approx(s.df.loc[0, "y"])  # the saved copy, not the edited file


def test_store_list_rename_duplicate_delete_import(tmp_path):
    s = _state(tmp_path, runs=1)
    store = E.ExperimentStore(tmp_path / "exps")
    a = E.save_experiment(store.path_for("a"), s)
    b = store.duplicate(a)
    assert b.name == "a copy.gpexp" and len(store.list()) == 2
    c = store.rename(b, "b")
    assert c.name == "b.gpexp" and not b.exists()
    with pytest.raises(FileExistsError):
        store.rename(c, "a")
    rows = {r["name"]: r for r in store.rows()}
    assert rows["a"]["trained"] and rows["a"]["data"].startswith("12 rows")
    assert rows["a"]["model"] != "?" and "7 restarts" in rows["a"]["trainer"]
    gone = store.delete(c)
    assert gone.parent.name == ".trash" and gone.exists() and [p.name for p in store.list()] == ["a.gpexp"]
    other = E.save_experiment(tmp_path / "elsewhere" / "a.gpexp", s)
    imported = store.import_(other)
    assert imported.name == "a (2).gpexp"
    bad = tmp_path / "bad.gpexp"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("experiment.json", json.dumps({"format": "something else"}))
    with pytest.raises(ValueError):
        store.import_(bad)


def test_newer_format_is_refused_and_unsafe_members_blocked(tmp_path):
    p = tmp_path / "new.gpexp"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("experiment.json", json.dumps({"format": E.FORMAT, "version": E.FORMAT_VERSION + 1}))
    with pytest.raises(ValueError, match="Update the GUI"):
        E.read_info(p)
    q = tmp_path / "evil.gpexp"
    with zipfile.ZipFile(q, "w") as z:
        z.writestr("experiment.json", json.dumps({"format": E.FORMAT, "version": 1}))
        z.writestr("../outside.txt", "x")
    with pytest.raises(ValueError, match="Unsafe"):
        E.unpack(q, root=tmp_path / "open")


def test_unpacked_paths_are_recognised(tmp_path):
    s = _state(tmp_path, runs=1)
    path = E.save_experiment(tmp_path / "e.gpexp", s)
    r = AppState(project_dir=tmp_path / "p")
    E.open_experiment(path, r, root=tmp_path / "open")
    assert E.is_unpacked(r.spec.data.path, root=tmp_path / "open")
    assert not E.is_unpacked(tmp_path / "d.csv", root=tmp_path / "open")


def test_old_projects_keep_their_recording_and_new_ones_are_light():
    from gpplus_gui.spec import ModelSpec

    assert ModelSpec().train.recording == "light" and ModelSpec().train.record
    old_on = ModelSpec.from_dict({"train": {"record": True}})
    old_off = ModelSpec.from_dict({"train": {"record": False}})
    assert old_on.train.recording == "full" and old_off.train.recording == "off" and not old_off.train.record
