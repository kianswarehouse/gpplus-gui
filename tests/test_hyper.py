"""Initializations, priors and trainer settings (GP setup / Trainer setup)."""

import inspect
import subprocess
import sys

import pytest

from gpplus_gui import hyper as H
from gpplus_gui.codegen import generate_script
from gpplus_gui.spec import HyperSpec, ModelSpec, TrainSpec


def test_defaults_come_from_gpplus():
    d = H.gpplus_defaults()
    assert set(H.KINDS) <= set(d)
    assert d["raw_lengthscale"]["method"] in H.INIT_METHODS
    assert d["raw_noise"]["method"] == "uniform"


def test_only_changes_are_stored():
    hy = HyperSpec()
    H.set_init(hy, "raw_noise", H.gpplus_defaults()["raw_noise"])
    assert hy.init == {}
    H.set_init(hy, "raw_noise", {"method": "uniform", "lower": -6, "upper": -2})
    assert hy.init["raw_noise"]["lower"] == -6.0
    H.set_prior(hy, "raw_noise", {"kind": "none"})
    assert hy.priors == {}
    H.set_prior(hy, "raw_lengthscale", H.prior_with_kind("raw_lengthscale", "normal"))
    assert hy.priors["raw_lengthscale"]["kind"] == "normal"


def test_problems():
    hy = HyperSpec(init={"raw_noise": {"method": "uniform", "lower": 1.0, "upper": 0.0}},
                   priors={"raw_lengthscale": {"kind": "horseshoe", "scale": 0.1, "lb": 1e-6}})
    msgs = H.problems(hy)
    assert len(msgs) == 2
    spec = ModelSpec(hyper=hy)
    assert ModelSpec.from_dict(spec.to_dict()).hyper == hy


def test_trainer_defaults_match_gpplus():
    from gpplus.training.optimizers import LBFGSScipy
    from gpplus.training.trainer import GPTrainer

    lb = inspect.signature(LBFGSScipy.__init__).parameters
    t = TrainSpec()
    assert t.lbfgs_max_iter == lb["max_iter"].default
    assert t.lbfgs_max_eval == lb["max_eval"].default
    assert t.lbfgs_tolerance_grad == lb["tolerance_grad"].default
    assert t.lbfgs_tolerance_change == lb["tolerance_change"].default
    assert t.lbfgs_history_size == lb["history_size"].default
    tr = inspect.signature(GPTrainer.__init__).parameters
    assert t.cholesky_jitter == tr["cholesky_jitter"].default
    assert t.min_epochs == tr["min_epochs"].default


def test_starting_values_follow_the_initializer(mixed_df, mixed_spec):
    from gpplus_gui import adapter
    from gpplus_gui.data import build_design
    from gpplus_gui.preprocess import prepare

    mixed_spec.set_role("mat", "ignore")
    mixed_spec.set_role("src", "ignore")
    design = build_design(mixed_df, mixed_spec)
    prep = prepare(design, mixed_spec.preprocess, mixed_spec.continuous, mixed_spec.output)
    model = adapter.build_model(mixed_spec, design, prep.X_train, prep.y_train)
    H.set_init(mixed_spec.hyper, "raw_noise", {"method": "uniform", "lower": -4.0, "upper": -3.0})
    vals = H.starting_values(model, mixed_spec.hyper, 8, 0)
    assert len(vals["raw_noise"]) == 8
    assert all(-4.0 <= v[0] <= -3.0 for v in vals["raw_noise"])
    assert len(vals["raw_lengthscale"][0]) == 2  # ARD over a and b


@pytest.mark.parametrize("optimizer", ["lbfgs", "adam"])
def test_script_with_trainer_settings_and_priors(mixed_spec, tmp_path, optimizer):
    t = mixed_spec.train
    t.optimizer, t.num_inits = optimizer, 2
    t.objective = "map"  # priors enter the loss only under MAP (Trainer setup > Loss)
    t.num_epochs, t.patience, t.min_epochs = 60, 5, 10
    t.lbfgs_max_iter, t.lbfgs_tolerance_grad = 300, 1e-6
    H.set_init(mixed_spec.hyper, "raw_lengthscale", {"method": "normal", "mean": -1.0, "std": 1.0})
    H.set_prior(mixed_spec.hyper, "raw_lengthscale", {"kind": "normal", "loc": -1.0, "scale": 1.5})
    H.set_prior(mixed_spec.hyper, "raw_noise", {"kind": "horseshoe", "scale": 0.1, "lb": 1e-6})
    H.set_prior(mixed_spec.hyper, "raw_outputscale", {"kind": "normal", "loc": 0.0, "scale": 1.0})
    text = generate_script(mixed_spec)
    assert "OPTIMIZER_KWARGS" in text and "INIT_CONFIGS" in text and "add_priors(model, PRIORS)" in text
    assert ("PATIENCE = 5" in text) == (optimizer == "adam")
    assert ('"max_iter": 300' in text) == (optimizer == "lbfgs")
    text = text.replace("    print(model)\n", "    print(model)\n    print('PRIORS:', sorted(n for n, *_ in model.named_priors()))\n")
    # the restarts must start where INIT_CONFIGS says: check the trainer's own initializer
    text = text.replace("    start = time.time()\n", "    print('INIT:', trainer.initializer.parameter_configs)\n    start = time.time()\n", 1)
    script = tmp_path / "model.py"
    script.write_text(text, encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test RRMSE" in out.stdout
    init = next(l for l in out.stdout.splitlines() if l.startswith("INIT:"))
    assert "raw_lengthscale" in init and "-1.0" in init
    line = next(l for l in out.stdout.splitlines() if l.startswith("PRIORS:"))
    assert "lengthscale_prior_gui" in line and "noise_prior_gui" in line and "outputscale_prior_gui" in line


def test_presets_round_trip(tmp_path):
    path = tmp_path / "p.json"
    hy = HyperSpec(init={"raw_noise": {"method": "uniform", "lower": -5.0, "upper": -2.0}},
                   priors={"constant": {"kind": "normal", "loc": 0.0, "scale": 2.0}})
    H.save_preset("mine", hy, path)
    got = H.load_presets(path)["mine"]
    other = HyperSpec()
    H.apply_preset(other, got)
    assert other == hy
    H.apply_preset(other, None)
    assert other == HyperSpec()
    H.delete_preset("mine", path)
    assert H.load_presets(path) == {}
