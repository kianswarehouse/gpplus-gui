"""Live test scores: the s<run_index>.jsonl files the script writes beside each restart's live file."""
import json

from gpplus_gui import trainlayout, trainviz
from gpplus_gui.livetrace import LiveRun


def _write(path, *objs):
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(o) + "\n" for o in objs))


def test_live_run_reads_test_scores(tmp_path):
    for r, loss in ((0, 1.0), (1, 2.0)):
        _write(tmp_path / f"r00{r}.jsonl", {"run_index": r, "labels": ["a"], "theta_init": [0.0], "fold": 1},
               [1, loss, [0.1]], [2, loss - 0.5, [0.2]])
    lr = LiveRun(tmp_path)
    assert lr.poll()
    assert "test_curve_offsets" not in lr and trainlayout.chart(lr, "rrmse_vs_iter") is None
    _write(tmp_path / "s000.jsonl", {"run_index": 0, "fold": 1}, [0, 0.9, 5.0], [2, 0.3, 2.0])
    _write(tmp_path / "s001.jsonl", {"run_index": 1, "fold": 1}, [0, 0.8, None])
    assert lr.poll() and "test_curve_offsets" in lr
    it, rr = lr.test_curve(0, "rrmse")
    assert it.tolist() == [0, 2] and rr.tolist() == [0.9, 0.3]
    opt = trainlayout.chart(lr, "nis_vs_iter")
    assert [s["name"] for s in opt["series"]] == ["restart 0"]  # restart 1 has no finite NIS yet
    assert "scored live" in opt["title"]["subtext"] or "scored live" in json.dumps(opt)
    assert len(trainviz.test_curve_chart(lr, "rrmse")["series"]) == 2
    # the next fold: old scores no longer shown until that fold's scores arrive
    _write(tmp_path / "r000.jsonl", {"run_index": 0, "labels": ["a"], "theta_init": [0.0], "fold": 2}, [1, 3.0, [0.1]])
    lr.poll()
    assert lr.fold == 2 and "test_curve_offsets" not in lr
    _write(tmp_path / "s000.jsonl", {"run_index": 0, "fold": 2}, [1, 0.5, 1.0])
    lr.poll()
    assert lr.test_curve(0)[0].tolist() == [1]
