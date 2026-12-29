"""Live training files: compact rows, read back, and leftover folders cleaned up."""
import os
import time

import numpy as np

from gpplus_gui import livetrace


def test_rows_are_short_and_read_back(tmp_path):
    w = livetrace.LiveWriter(tmp_path, 0, {"labels": ["a", "b"], "theta_init": [0.0, 1.0], "num_inits": 1})
    for i in range(1, 6):
        w.add(i, 1.0 / 3 + i, [np.float64(1 / 7) * i, -123456.789012 * i])
    w.add(6, float("nan"), [0.0, float("inf")])
    w.close(loss=0.5)
    text = (tmp_path / "r000.jsonl").read_text()
    assert "[1,1.33333,[0.142857,-123457]]" in text
    run = livetrace.LiveRun(tmp_path)
    assert run.poll()
    it, loss, theta = run.trace(0)
    assert it.tolist() == [1, 2, 3, 4, 5, 6] and theta.shape == (6, 2)
    assert np.isnan(loss[-1]) and np.isnan(theta[-1, 1])
    assert run.restarts[0]["done"] and run.restarts[0]["loss"] == 0.5


def test_remove_stale_only_takes_old_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(livetrace.tempfile, "gettempdir", lambda: str(tmp_path))
    old, new = tmp_path / "gpplus_live_old", tmp_path / "gpplus_live_new"
    other = tmp_path / "something_else"
    for d in (old, new, other):
        d.mkdir()
        (d / "r000.jsonl").write_text("x" * 100)
    past = time.time() - 2 * livetrace.STALE_S
    for p in (old / "r000.jsonl", old, other / "r000.jsonl", other):
        os.utime(p, (past, past))
    assert livetrace.remove_stale() == 100
    assert not old.exists() and new.exists() and other.exists()
