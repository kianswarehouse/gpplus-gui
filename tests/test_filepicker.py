"""The file picker's listing, save target, start folder and recent list (no browser needed)."""

import os
import time

from gpplus_gui import filepicker as fp
from gpplus_gui.session import Session
from gpplus_gui.state import AppState


def _touch(p, age):
    p.write_text("x", encoding="utf-8")
    t = time.time() - age
    os.utime(p, (t, t))
    return p


def test_list_folder_filters_and_sorts(tmp_path):
    _touch(tmp_path / "old.gpplus.json", 300)
    _touch(tmp_path / "new.gpplus.json", 10)
    _touch(tmp_path / "MID.GPPLUS.JSON", 100)  # case ignored
    _touch(tmp_path / "data.csv", 5)
    _touch(tmp_path / ".hidden.gpplus.json", 1)
    (tmp_path / "zeta").mkdir()
    (tmp_path / "Alpha").mkdir()
    (tmp_path / "__pycache__").mkdir()
    entries = fp.list_folder(tmp_path, fp.KINDS["project"][1])
    assert [e.name for e in entries] == ["Alpha", "zeta", "new.gpplus.json", "MID.GPPLUS.JSON", "old.gpplus.json"]
    assert entries[0].is_dir and not entries[2].is_dir and entries[2].when
    assert [e.name for e in fp.list_folder(tmp_path, (".csv",), dirs=False)] == ["data.csv"]
    assert len(fp.list_folder(tmp_path, ())) == 2 + 4  # no extensions: every file (hidden ones left out)
    assert fp.list_folder(tmp_path / "missing", (".csv",)) == []


def test_save_target_and_start_folder(tmp_path):
    ext = fp.KINDS["project"][1]
    assert fp.save_target(tmp_path, "my model", ext) == tmp_path / "my model.gpplus.json"
    assert fp.save_target(tmp_path, "a.gpplus.json", ext) == tmp_path / "a.gpplus.json"
    assert fp.save_target(tmp_path, ' "a.json" ', ext) == tmp_path / "a.json.gpplus.json"
    other = tmp_path / "x" / "b.gpplus.json"
    assert fp.save_target(tmp_path, str(other), ext) == other  # a full path wins over the folder
    assert fp.save_target(tmp_path, "  ", ext) is None
    f = _touch(tmp_path / "d.csv", 0)
    assert fp.start_folder(None, "", tmp_path / "nope", f) == tmp_path  # a file: its folder
    assert fp.start_folder(f'"{tmp_path}"') == tmp_path
    assert fp.start_folder(tmp_path / "nope") == fp.Path.home()


def test_recent(tmp_path):
    r = fp.Recent(tmp_path / "recent.json", limit=3)
    files = [_touch(tmp_path / f"p{i}.gpplus.json", 0) for i in range(5)]
    for f in files:
        r.add("project", f)
    r.add("project", files[2])  # again: moves to the top, no duplicate
    assert r.get("project") == [files[2].resolve(), files[4].resolve(), files[3].resolve()]
    files[4].unlink()
    assert r.get("project") == [files[2].resolve(), files[3].resolve()]  # missing files left out
    assert len(r.get("project", existing=False)) == 3
    assert r.get("data") == []
    (tmp_path / "recent.json").write_text("not json", encoding="utf-8")
    assert r.get("project") == []  # a broken file starts over


def test_project_file_kept_in_session(tmp_path):
    st = AppState(project_dir=tmp_path)
    pf = tmp_path / "m.gpplus.json"
    st.spec.save(pf)
    st.open_project(str(pf))
    assert st.project_file == pf.resolve()
    sess = Session(tmp_path / "sess")
    assert sess.snapshot(st)["project_file"] == str(pf.resolve())
    sess.save(st, force=True)
    back = AppState(project_dir=tmp_path)
    sess.restore(back)
    assert back.project_file == pf.resolve()


def test_tk_dialog_script_compiles():
    compile(fp._TK_SCRIPT, "<tk>", "exec")
    label, types = fp._type_filters("data")
    assert label.startswith("Data file (*.csv;") and types[-1] == ("All files", "*.*")
