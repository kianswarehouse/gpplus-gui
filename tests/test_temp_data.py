from pathlib import Path

import numpy as np
import pandas as pd

from gpplus_gui.state import AppState


def _state(tmp_path):
    s = AppState(project_dir=tmp_path / "proj")
    s.temp_data = True
    df = pd.DataFrame({"x": np.linspace(0, 1, 10), "y": np.sin(np.linspace(0, 1, 10))})
    data = s.out_dir / "data" / "d.csv"
    data.parent.mkdir(parents=True)
    df.to_csv(data, index=False)
    s.load_file(str(data))
    return s, data


def test_outputs_go_to_temp_then_keep(tmp_path):
    s, data = _state(tmp_path)
    t = s.temp_dir
    assert t is not None and s.out_dir == t and not t.is_relative_to(s.project_dir)
    script = s.write_script()
    assert script.parent == t
    (t / "model.gprun").write_bytes(b"x")
    moved = s.keep_temp()
    assert {p.relative_to(s.project_dir).as_posix() for p in moved} == {"data/d.csv", script.name, "model.gprun"}
    assert Path(s.spec.data.path) == s.project_dir / "data" / "d.csv"
    assert s.temp_files() == []
    s.cleanup_temp()
    assert not t.exists()


def test_discard_keeps_loaded_data(tmp_path):
    s, data = _state(tmp_path)
    s.write_script()
    (s.temp_dir / "model.gprun").write_bytes(b"x")
    gone = s.discard_temp()
    assert len(gone) == 2 and s.temp_files() == [data]
    assert not s.project_dir.exists() or not any(s.project_dir.rglob("*"))
    s.cleanup_temp()


def test_off_uses_project_folder(tmp_path):
    s = AppState(project_dir=tmp_path / "proj")
    assert s.out_dir == s.project_dir and s.temp_dir is None
