"""The run environment record: fields, saving with each run, and old run files without it."""

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gpplus_gui import runenv
from gpplus_gui.codegen import generate_script
from gpplus_gui.runfile import GPRun, save_run


def test_record_has_the_fields():
    rec = runenv.finish(runenv.start(device="cpu", dtype="float64", n_jobs=3, backend="loky"))
    for key in ("python", "torch", "gpytorch", "numpy", "scipy", "gpplus", "gpplus_gui"):
        assert key in rec["software"]
    assert rec["software"]["python"] and rec["software"]["torch"] and rec["software"]["gpytorch"]
    c = rec["computer"]
    assert c["os"] and c["cpu_logical_cores"] == os.cpu_count() and c["ram_total_gb"] > 0
    assert c["cpu"] and (c["cpu_physical_cores"] is None or 1 <= c["cpu_physical_cores"] <= c["cpu_logical_cores"])
    assert rec["gpu"]["used"] is False  # asked for the CPU
    assert rec["threads"]["parallel_workers"] == 3 and rec["threads"]["torch_threads"] >= 1
    assert rec["run"] == {**rec["run"], "device": "cpu", "dtype": "float64"}
    start, end = dt.datetime.fromisoformat(rec["started"]), dt.datetime.fromisoformat(rec["ended"])
    assert start.tzinfo is not None and end >= start and rec["duration_s"] >= 0 and "_t0" not in rec
    assert len(runenv.header(rec)) == 4 and "gpytorch" in runenv.header(rec)[1]
    assert "Computer | cpu:" in runenv.text(rec)


def test_hostname_can_be_left_out(monkeypatch):
    monkeypatch.setenv(runenv.HOSTNAME_ENV, "0")
    assert "left out" in runenv.computer()["hostname"]
    monkeypatch.setenv(runenv.HOSTNAME_ENV, "1")
    assert "left out" not in runenv.computer()["hostname"]


def test_data_fingerprint(tmp_path):
    p = tmp_path / "d.csv"
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
    df.to_csv(p, index=False)
    fp = runenv.data_fingerprint(p, df)
    assert fp["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert (fp["rows"], fp["columns"], fp["bytes"]) == (3, 2, p.stat().st_size)
    assert "sha256" not in runenv.data_fingerprint(tmp_path / "missing.csv")


def test_runs_on_its_own_for_other_pythons():
    """Benchmark jobs run with another Python: runenv.py works as a plain script (python -I runenv.py)."""
    out = subprocess.run([sys.executable, "-I", runenv.__file__], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rec = json.loads(out.stdout.strip().splitlines()[-1])
    assert rec["software"]["python"] and rec["computer"]["cpu_logical_cores"]


def test_saved_with_the_run_and_old_files_still_open(tmp_path):
    env = runenv.finish(runenv.start())
    new = save_run(tmp_path / "new.gprun", {"restarts": [], "environment": env}, {"a": np.zeros(2)},
                   texts={"script.py": "print('hi')\n"})
    run = GPRun(new)
    assert run.environment["computer"]["cpu"] == env["computer"]["cpu"]
    assert run.script_text() == "print('hi')\n"
    old = save_run(tmp_path / "old.gprun", {"restarts": [], "created": "2026-01-01T10:00:00",
                                             "gpplus_version": "0.1", "torch_version": "2.5"}, {"a": np.zeros(2)})
    o = GPRun(old)
    assert o.environment["partial"] and o.environment["software"]["gpplus"] == "0.1"
    assert o.script_text() is None
    bare = save_run(tmp_path / "bare.gprun", {"restarts": []}, {"a": np.zeros(2)})
    assert GPRun(bare).environment is None and runenv.rows(None) == []


def test_generated_script_saves_the_record(mixed_spec, tmp_path):
    mixed_spec.train.num_inits, mixed_spec.train.lbfgs_max_iter = 1, 100
    text = generate_script(mixed_spec)
    assert "MODEL = {" in text and "'kernel':" in text and "runenv.start(" in text
    script = tmp_path / "model.py"
    script.write_text(text, encoding="utf-8")
    result = tmp_path / "scores.jsonl"
    env = dict(os.environ, GPPLUS_STUDY_RESULT=str(result), GPPLUS_RUNINFO_HOSTNAME="0")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                         env=env)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "# Run started" in out.stdout and "# CPU " in out.stdout  # the header at the start of the output
    run = GPRun(tmp_path / f"{mixed_spec.name}.gprun")
    e = run.environment
    assert not e.get("partial") and e["ended"] >= e["started"] and e["duration_s"] > 0
    assert e["data"]["sha256"] == hashlib.sha256(Path(mixed_spec.data.path).read_bytes()).hexdigest()
    assert e["data"]["rows"] == 40 and "left out" in e["computer"]["hostname"]
    assert e["threads"]["parallel_workers"] >= 1 and e["run"]["dtype"] == "float64"
    assert run.manifest["settings"]["MODEL"]["kernel"] and run.manifest["settings"]["MODEL"]["mvmf_z_dim"] == 2
    assert "def main" in run.script_text()
    study_env = [json.loads(l) for l in (tmp_path / "run_env.jsonl").read_text().splitlines()]
    assert len(study_env) == 1 and study_env[0]["software"]["gpytorch"]
