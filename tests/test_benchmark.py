"""Benchmark runner and live-event reader, with a stand-in experiments repository (no GPplus needed)."""

import json
import sys
import textwrap
import time
from pathlib import Path

from gpplus_gui import benchmark as bm
from gpplus_gui import benchmonitor as mon
from gpplus_gui.settings import Settings, is_bench_repo

FAKE_RUN_ALL = textwrap.dedent('''
    import json, os, sys, time
    from pathlib import Path
    HERE = Path(__file__).resolve().parent
    RESULTS = HERE.parent / "results" / "regression_results" / "regression_new_results"

    def emit(rows):
        d = os.environ.get("GPPLUS_MONITOR_DIR")
        if d:
            with open(Path(d) / f"{os.getpid()}.jsonl", "a") as f:
                f.write("\\n".join(json.dumps(r) for r in rows) + "\\n")

    if "--list-jobs" in sys.argv:
        jobs = []
        for size in (5, 20):
            for noise in (0.002, 0.08):
                jobs.append({"kind": "gp", "label": f"GP gpplus wing Dx=10 N={size}Dx noise={noise} log=False",
                             "model": "gpplus", "problem": "wing", "dims": 10, "train_size": size, "noise": noise,
                             "save_path": str(RESULTS / "benchmarks" / "gp" / "wing"), "loss_type": "nll",
                             "logscale": False, "num_runs": 10, "done": False})
        print("noise before the payload")
        print("JOBS_JSON " + json.dumps({"suite": "regression", "results": str(RESULTS), "jobs": jobs}))
        sys.exit(0)

    job = json.loads(Path(sys.argv[sys.argv.index("--job-file") + 1]).read_text())
    if job["noise"] == 0.08 and job["train_size"] == 20:
        Path(job["trace_path"]).write_text("Traceback\\nValueError: boom")
        sys.exit(1)
    print("verbosity", os.environ.get("GPPLUS_VERBOSITY"))
    metrics = []
    for run in range(job["num_runs"]):
        fid = f"1-{run + 1}"
        t = time.time()
        rows = [{"t": t, "kind": "fit_start", "fit": fid, "num_inits": 2}]
        for r in (1, 2):
            rows += [{"t": t, "kind": "iter", "fit": fid, "restart": r, "it": i, "loss": 3.0 - i * r * 0.1}
                     for i in range(1, 6)]
            rows.append({"t": t, "kind": "restart_end", "fit": fid, "restart": r, "loss": 3.0 - 5 * r * 0.1})
        rows.append({"t": t, "kind": "fit_end", "fit": fid, "best_restart": 2, "n_near_best": 1, "n_ok": 2})
        rrmse = 0.01 * (run + 1)
        rows.append({"t": t, "kind": "eval", "model": "gp", "fit": fid, "metrics": {"RRMSE": rrmse, "NIS": 0.1}})
        rows.append({"t": t, "kind": "log", "level": "warning", "message": "Only 1 of 2 restarts reached the best loss"})
        emit(rows)
        metrics.append({"RRMSE": rrmse, "NIS": 0.1, "Total_Time": 1.0})
    out = Path(job["save_path"])
    out.mkdir(parents=True, exist_ok=True)
    name = f"gp_wing_SF_{job['train_size']}Dn_16inits_noiseTest{job['noise']}_noiseTrain{job['noise']}_x{job['num_runs']}.json"
    (out / name).write_text(json.dumps({"gp_data": {"metrics": metrics}}))
''')


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "GP-vs-TabPFN-vs-GPyTorch"
    (repo / "experiments_regression").mkdir(parents=True)
    (repo / "experiments_regression" / "run_all.py").write_text(FAKE_RUN_ALL)
    # the real failure recorder, simplified
    (repo / "experiment_guard.py").write_text(textwrap.dedent('''
        import json
        from pathlib import Path
        def _record(failures_path, job, status, message):
            failures_path.parent.mkdir(parents=True, exist_ok=True)
            with failures_path.open("a") as f:
                f.write(json.dumps({"label": job.get("label"), "status": status, "message": message}) + "\\n")
        def write_failure_report(failures_path):
            if failures_path.exists():
                failures_path.with_suffix(".md").write_text("failures")
    '''))
    # a paper archive for one job
    arch = repo / "results" / "regression_results" / "regression_original_results" / "benchmarks" / "gp" / "wing"
    arch.mkdir(parents=True)
    (arch / "gp_wing_SF_5Dn_16inits_noiseTest0.002_noiseTrain0.002_x10.json").write_text(
        json.dumps({"gp_data": {"metrics": [{"RRMSE": 0.01 * (i + 1), "NIS": 0.1} for i in range(10)]}}))
    return repo


def wait(runner, seconds=60):
    t = time.time()
    while runner.running and time.time() - t < seconds:
        time.sleep(0.1)
    assert not runner.running


def test_list_run_skip_fail_and_compare(tmp_path):
    repo = make_repo(tmp_path)
    assert is_bench_repo(repo)
    suite = bm.RegressionSuite(repo, sys.executable)
    jobs = suite.list_jobs()
    assert len(jobs) == 4 and suite.results_dir.name == "regression_new_results"
    assert {j.section for j in jobs} == {"benchmarks"}
    assert suite.archive_dir(jobs[0]).parts[-4:] == ("regression_original_results", "benchmarks", "gp", "wing")

    runner = bm.BenchmarkRunner()
    runner.start(suite, jobs, env={"GPPLUS_VERBOSITY": "progress"}, timeout_s=60, skip_finished=True, num_runs=3)
    wait(runner)
    status = {(j.spec["train_size"], j.spec["noise"]): j.status for j in jobs}
    assert status[(20, 0.08)] == "error" and "boom" in jobs[3].message
    assert all(s == "ok" for k, s in status.items() if k != (20, 0.08))
    failures = suite.results_dir / "failures.jsonl"
    assert failures.exists() and failures.with_suffix(".md").exists()
    log = jobs[0].log_path.read_text()
    assert "verbosity progress" in log

    # live events of the first job
    m = mon.JobMonitor(jobs[0].monitor_dir)
    assert m.poll()
    assert len(m.fits) == 3 and m.current.n_done == 2 and m.current.best() == 2
    assert m.metric_series("gp", "RRMSE") == [0.01, 0.02, 0.03]
    assert len(m.warnings()) == 3
    assert mon.fit_loss_chart(m.current)["series"]
    assert mon.final_loss_chart(m.current)["series"][0]["data"]

    # results and the paper's archive line up run by run
    new = bm.job_metrics(Path(jobs[0].spec["save_path"]), jobs[0])["gp_data"]
    old = bm.job_metrics(suite.archive_dir(jobs[0]), jobs[0])["gp_data"]
    assert [x["RRMSE"] for x in new] == [x["RRMSE"] for x in old[:3]]

    # second time: finished jobs are skipped, the failed one runs again
    runner.start(suite, jobs, env={}, timeout_s=60, skip_finished=True, num_runs=3)
    wait(runner)
    assert [j.status for j in jobs].count("skipped") == 3
    # asking for more runs than saved: not finished any more
    assert not runner.is_finished(bm.Job({**jobs[0].spec, "num_runs": 10}))


def test_output_folder_redirect(tmp_path):
    repo = make_repo(tmp_path)
    suite = bm.RegressionSuite(repo, sys.executable)
    jobs = suite.list_jobs()[:1]
    out = tmp_path / "scratch"
    runner = bm.BenchmarkRunner()
    runner.start(suite, jobs, env={}, timeout_s=60, skip_finished=False, num_runs=2, output_root=out)
    wait(runner)
    assert jobs[0].status == "ok"
    assert Path(jobs[0].spec["save_path"]) == out / "benchmarks" / "gp" / "wing"
    assert list((out / "benchmarks" / "gp" / "wing").glob("*.json"))
    assert (out / "_jobs").is_dir()
    # the archive is still found from the original location
    assert suite.archive_dir(jobs[0]).is_dir()


def test_monitor_reads_partial_lines_and_out_of_order(tmp_path):
    d = tmp_path / "mon"
    d.mkdir()
    worker = d / "200.jsonl"
    main = d / "100.jsonl"
    worker.write_text(json.dumps({"t": 2, "kind": "iter", "fit": "100-1", "restart": 1, "it": 1, "loss": 1.0}) + "\n"
                      + '{"t": 3, "kind": "iter", "fit": "100-1", "re')  # still being written
    m = mon.JobMonitor(d)
    m.poll()
    assert not m.fits  # restart events wait for their fit_start
    main.write_text(json.dumps({"t": 1, "kind": "fit_start", "fit": "100-1", "num_inits": 4}) + "\n")
    with open(worker, "a") as f:
        f.write('start": 1, "it": 2, "loss": 0.5}\n')
    m.poll()
    fit = m.current
    assert fit.num_inits == 4 and fit.restarts[1].iters == [1, 2] and fit.restarts[1].losses == [1.0, 0.5]
    assert "0 of 4 restarts done" in m.status()


def test_settings_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    s = Settings(verbosity="progress", bench_repo="/x", refresh_s=2.0)
    s.save(p)
    t = Settings.load(p)
    assert (t.verbosity, t.bench_repo, t.refresh_s) == ("progress", "/x", 2.0)
    assert t.script_env() == {"GPPLUS_VERBOSITY": "progress", "GPPLUS_RUNINFO_HOSTNAME": "1"}  # + run record
    p.write_text(json.dumps({"verbosity": "loud"}))
    assert Settings.load(p).verbosity == "warnings"
