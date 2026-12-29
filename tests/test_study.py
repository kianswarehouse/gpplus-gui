import json

import numpy as np
import pandas as pd
import pytest

from gpplus_gui import study as S
from gpplus_gui.external_models import EXTERNAL_MODELS, is_installed

pytest.importorskip("gpplus")


@pytest.fixture
def study(mixed_spec, tmp_path):
    mixed_spec.train.warmup = False
    project = mixed_spec.save(tmp_path / "mixed.gpplus.json")
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(30, 2))
    pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": np.sin(4 * x[:, 0]) + x[:, 1]}).to_csv(tmp_path / "s.csv", index=False)
    return S.Study(
        name="demo",
        datasets=[S.StudyDataset("smooth", path="s.csv", output="y"), S.StudyDataset("mixed", project=project.name)],
        models=[S.StudyModel("gp_matern", spec={"kernel": {"kind": "matern", "nu": 2.5},
                                                "train": {"num_inits": 2, "warmup": False}}),
                S.StudyModel("baseline", kind="external", model="mean")],
        repeats=2, output_dir=str(tmp_path / "out"))


def test_study_round_trips_as_json(study, tmp_path):
    again = S.Study.load(study.save(tmp_path / "x.study.json"))
    assert again == study
    assert isinstance(again.models[1], S.StudyModel) and again.models[1].import_path == EXTERNAL_MODELS["mean"][0]


def test_jobs_cover_every_combination(study, tmp_path):
    jobs = study.jobs(tmp_path)
    assert len(jobs) == 2 * 2 * 2  # datasets x models x repeats
    assert {j.seed for j in jobs} == {42, 43}
    spec = jobs[0].build_spec(tmp_path)
    assert spec.output == "y" and spec.continuous == ["x1", "x2"] and spec.kernel.kind == "matern"
    assert "EXTERNAL_MODEL = 'gpplus_gui.external_models:mean_baseline'" in jobs[1].script(tmp_path)


def test_run_scores_and_skips(study, tmp_path):
    runner = S.StudyRunner()
    jobs = runner.start(study, base=tmp_path, wait=True)
    bad = [(j.label, j.status, j.error) for j in jobs if j.status != "ok"]
    assert not bad, bad
    rows = S.flat_rows(jobs)
    assert len(rows) == 8 and all(np.isfinite(r["RRMSE"]) for r in rows)
    summ = {(r["dataset"], r["model"]): r for r in S.summary(jobs)}
    assert summ[("smooth", "gp_matern")]["RRMSE_median"] < summ[("smooth", "baseline")]["RRMSE_median"]
    assert summ[("smooth", "gp_matern")]["best_RRMSE"]
    out = tmp_path / "out" / "demo"
    assert (out / "summary.csv").exists() and (out / "results.csv").exists()
    assert json.loads((out / "study.json").read_text())["name"] == "demo"
    again = S.StudyRunner().start(study, base=tmp_path, wait=True)
    assert {j.status for j in again} == {"skipped"} and len(S.flat_rows(again)) == 8


def test_bad_combination_is_reported_not_fatal(study, tmp_path):
    study.models.append(S.StudyModel("broken", kind="external", model="no_such_module:make"))
    study.repeats = 1
    study.datasets = study.datasets[:1]
    jobs = S.StudyRunner().start(study, base=tmp_path, wait=True)
    status = {j.model.name: j for j in jobs}
    assert status["broken"].status == "error" and "no_such_module" in status["broken"].error
    assert status["baseline"].status == "ok"


@pytest.mark.skipif(not is_installed("scikit-learn"), reason="needs scikit-learn")
def test_sklearn_models_give_uncertainty(study, tmp_path):
    study.datasets, study.repeats = study.datasets[:1], 1
    study.models = [S.StudyModel("skgp", kind="external", model="sklearn_gp", kwargs={"n_restarts_optimizer": 0}),
                    S.StudyModel("rf", kind="external", model="random_forest", kwargs={"n_estimators": 20})]
    jobs = S.StudyRunner().start(study, base=tmp_path, wait=True)
    assert all(j.status == "ok" for j in jobs), [(j.label, j.error) for j in jobs]
    assert all(np.isfinite(r["NIS"]) for r in S.flat_rows(jobs))


FAKE_RUN_ALL = r'''
import json, sys, pathlib
here = pathlib.Path(__file__).parent
results = here / "results_new_results"
if "--list-jobs" in sys.argv:
    jobs = []
    for problem in ("wing", "borehole"):
        for model, kind in (("gpplus", "gp"), ("pfn25", "pfn")):
            jobs.append({"label": f"{problem} {model}", "problem": problem, "model": model, "kind": kind,
                         "train_size": 10, "noise": 0, "num_runs": 2,
                         "save_path": str(results / problem / model)})
    print("JOBS_JSON " + json.dumps({"results": str(results), "jobs": jobs}))
    sys.exit(0)
job = json.loads(pathlib.Path(sys.argv[sys.argv.index("--job-file") + 1]).read_text())
out = pathlib.Path(job["save_path"]); out.mkdir(parents=True, exist_ok=True)
block = "gp_data" if job["kind"] == "gp" else "tabpfn_data"
base = 0.1 if job["model"] == "gpplus" else 0.2
metrics = [{"RRMSE": base + 0.01 * i, "NIS": 1.0 + i, "Full_Train_Time": 2.0} for i in range(job["num_runs"])]
(out / "res_10d_noisetest0_.json").write_text(json.dumps({block: {"metrics": metrics}}))
print("done", job["label"])
'''


def test_paper_jobs_join_the_table(study, tmp_path, monkeypatch):
    from gpplus_gui.settings import SETTINGS

    repo = tmp_path / "repo"
    (repo / "experiments_regression").mkdir(parents=True)
    (repo / "experiments_regression" / "run_all.py").write_text(FAKE_RUN_ALL)
    monkeypatch.setattr(SETTINGS, "bench_repo", str(repo))
    monkeypatch.setattr(SETTINGS, "bench_python", "")
    study.datasets, study.repeats = study.datasets[:1], 1
    study.models = study.models[1:]  # the mean baseline only
    study.paper = [S.StudyPaperSet("wing", filters={"problem": ["wing"]})]
    again = S.Study.load(study.save(tmp_path / "p.study.json"))
    assert again.paper == study.paper
    jobs = S.StudyRunner().start(study, base=tmp_path, wait=True)
    bad = [(j.label, j.status, j.error) for j in jobs if j.status != "ok"]
    assert not bad, bad
    summ = {(r["dataset"], r["model"]): r for r in S.summary(jobs)}
    assert summ[("wing N=10Dx", "paper GP+")]["RRMSE_median"] == pytest.approx(0.105)
    assert summ[("wing N=10Dx", "paper TabPFN v2.5")]["fits"] == 2
    assert not any(k[0].startswith("borehole") for k in summ)
    saved = list((tmp_path / "out" / "demo" / "paper" / "wing").rglob("*.json"))
    assert saved and not (repo / "experiments_regression" / "results_new_results").exists()


def test_paper_without_repo_is_an_error_row(study, tmp_path, monkeypatch):
    from gpplus_gui.settings import SETTINGS

    monkeypatch.setattr(SETTINGS, "bench_repo", "")
    study.datasets, study.models = [], []
    study.paper = [S.StudyPaperSet("x")]
    jobs = S.StudyRunner().start(study, base=tmp_path, wait=True)
    assert len(jobs) == 1 and jobs[0].status == "error" and "Settings" in jobs[0].error
