"""Headless studies: scripts that keep the training history, imported results, collected tables, file folds."""

import csv
import json

from gpplus_gui import headless as H
from gpplus_gui import study as S
from gpplus_gui import synthetic


def _study(tmp_path, folds=False):
    df = synthetic.generate(synthetic.GenSpec(problem="sine_1d", n_train=12, n_test=20,
                                              n_folds=3 if folds else 1))
    if not folds:
        df = df.drop(columns=["split"])
    df.to_csv(tmp_path / "d.csv", index=False)
    st = {"name": "t", "output_dir": "out", "repeats": 2, "datasets": [{"name": "d", "path": "d.csv", "output": "y"}],
          "models": [{"name": "gp", "kind": "gpplus", "spec": {"train": {"num_inits": 2}}},
                     {"name": "abl", "kind": "external", "model": "imported:none"}]}
    p = tmp_path / "t.study.json"
    p.write_text(json.dumps(st), encoding="utf-8")
    return p


def test_job_script_records_and_saves(tmp_path):
    p = _study(tmp_path)
    st = S.Study.load(p)
    jobs = st.jobs(tmp_path)
    assert [j.key for j in jobs] == ["d/gp/rep0", "d/abl/rep0", "d/gp/rep1", "d/abl/rep1"]
    text = H.job_script(jobs[0], tmp_path)
    assert "save_training_run(" in text and "RUN_FILE = 'd_gp.gprun'" in text and "_model.pth" in text
    assert "GPPLUS_STUDY_RESULT" in text
    assert "save_training_run(" not in H.job_script(jobs[0], tmp_path, record=False)
    assert "save_training_run(" not in jobs[0].script(tmp_path)  # the Studies page keeps scores only


def test_import_and_collect(tmp_path):
    p = _study(tmp_path)
    st = S.Study.load(p)
    out = H.study_folder(st, tmp_path)
    for rep, rr in ((0, 0.4), (1, 0.6)):
        H.import_rows(out, "d", "abl", rep, [{"RRMSE": rr, "NIS": 2.0, "coverage": 0.9}])
    jobs, res, summ = H.collect(st, tmp_path)
    assert [j.status for j in jobs if j.model.name == "abl"] == ["ok", "ok"]
    rows = list(csv.DictReader(open(summ, encoding="utf-8")))
    abl = [r for r in rows if r["model"] == "abl"][0]
    assert abl["fits"] == "2" and abs(float(abl["RRMSE_median"]) - 0.5) < 1e-9
    runner_jobs = S.StudyRunner().start(st, base=tmp_path, wait=True, python="nonexistent-python")
    assert [j.status for j in runner_jobs if j.model.name == "abl"] == ["skipped", "skipped"]  # GUI sees them


def test_file_dataset_folds(tmp_path):
    spec = S.StudyDataset("d", path=str(tmp_path / "d.csv"), output="y")
    _study(tmp_path, folds=True)
    s = spec.spec()
    assert s.split_column == "split" and s.preprocess.n_folds == 3 and s.preprocess.train_fold == 1
    st = S.Study.load(tmp_path / "t.study.json")
    jobs = st.jobs(tmp_path)
    assert len(jobs) == 2 and jobs[0].folds  # a label column: its folds, no repeats
    assert "_fold{fold}.gprun" in H.job_script(jobs[0], tmp_path)
