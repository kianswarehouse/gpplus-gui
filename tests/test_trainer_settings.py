import inspect
import os
import subprocess
import sys

import pytest

from gpplus_gui.codegen import generate_script
from gpplus_gui.spec import ModelSpec, TrainSpec, default_workers

gpplus = pytest.importorskip("gpplus")


def _has_backend() -> bool:
    return "backend" in inspect.signature(gpplus.training.GPTrainer.__init__).parameters


def test_defaults_are_filled_in():
    t = TrainSpec()
    assert (t.device, t.dtype, t.parallel, t.backend) == ("cpu", "float64", True, "loky")
    assert t.n_workers == 0  # auto
    cores = os.cpu_count() or 1
    assert t.workers() == max(1, min(16, t.num_inits, cores - 2))


def test_old_project_files_get_the_defaults():
    spec = ModelSpec.from_dict({"train": {"optimizer": "adam", "device": "cpu"}})
    assert spec.train.dtype == "float64" and spec.train.parallel and spec.train.n_workers == 0
    again = ModelSpec.from_json(spec.to_json())
    assert again.train == spec.train


def test_script_uses_the_settings(mixed_spec):
    t = mixed_spec.train
    t.dtype, t.n_workers, t.backend = "float32", 3, "threading"
    text = generate_script(mixed_spec)
    assert "DTYPE = torch.float32" in text and "N_JOBS = 3" in text and "BACKEND = 'threading'" in text
    assert text.count("n_jobs=N_JOBS,") >= 1 and "**BACKEND_KW," in text and "dtype=DTYPE," in text
    t.parallel = False
    assert "N_JOBS = 1" in generate_script(mixed_spec)
    t.device = "cuda"
    assert "model = model.cpu()" in generate_script(mixed_spec)


def test_serial_float32_threading_script_runs(mixed_spec, tmp_path):
    if not _has_backend():
        pytest.skip("needs GP+ with GPTrainer(backend=...)")
    spec = mixed_spec
    t = spec.train
    t.num_inits, t.dtype, t.backend, t.n_workers, t.warmup = 2, "float32", "threading", 2, False
    script = tmp_path / "model.py"
    script.write_text(generate_script(spec), encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test RRMSE" in out.stdout



def test_workers_follow_restarts_and_cores(mixed_spec):
    from gpplus_gui.codegen import generate_script
    from gpplus_gui.spec import auto_workers, workers_formula

    assert auto_workers(8, cores=16) == 8 and auto_workers(32, cores=16) == 14 and auto_workers(64, cores=40) == 16
    assert auto_workers(4, cores=2) == 1 and auto_workers(1, cores=64) == 1
    assert workers_formula(8, cores=16) == "min(16, 8 restarts, 16 - 2 cores) = 8"
    t = TrainSpec(num_inits=3)
    assert t.workers() == auto_workers(3)  # follows the restarts while on auto
    t.num_inits = 2
    assert t.workers() == auto_workers(2)
    t.n_workers = 5  # typed by the user: kept as is
    assert t.workers() == 5
    t.parallel = False
    assert t.workers() == 1
    mixed_spec.train = TrainSpec(num_inits=2)
    assert f"N_JOBS = {auto_workers(2)}  # restarts at once (min(16, 2 restarts" in generate_script(mixed_spec)
    old = ModelSpec().to_dict()
    old["train"]["n_workers"] = default_workers()  # an old project with the old default: back to auto
    assert ModelSpec.from_dict(old).train.n_workers == 0
    old["train"]["n_workers"] = 3
    assert ModelSpec.from_dict(old).train.n_workers == 3
