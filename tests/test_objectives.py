"""Trainer setup > Loss: MLE, MAP (with every prior kind) and LOO cross-entropy, in the script and the spec."""

import math
import subprocess
import sys

import pytest

from gpplus_gui.capabilities import KERNEL_FLOWS as _KF
from gpplus_gui import hyper as H
from gpplus_gui.codegen import generate_script
from gpplus_gui.spec import OBJECTIVES, ModelSpec


def _run(spec, tmp_path, probe: bool = False) -> str:
    spec.train.num_inits, spec.train.lbfgs_max_iter = 2, 200
    text = generate_script(spec)
    if probe:
        text = text.replace("    print(model)\n", "    print(model)\n    print('PRIORS:', sorted(n for n, *_ in "
                                                   "model.named_priors()))\n    print('MLL:', MLL_CLASS.__name__)\n")
    script = tmp_path / "model.py"
    script.write_text(text, encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test RRMSE" in out.stdout
    return out.stdout


def _priors(spec):
    H.set_prior(spec.hyper, "raw_lengthscale", {"kind": "lognormal", "loc": -1.0, "scale": 1.0})
    H.set_prior(spec.hyper, "raw_outputscale", {"kind": "gamma", "concentration": 2.0, "rate": 2.0})
    H.set_prior(spec.hyper, "raw_noise", {"kind": "halfcauchy", "scale": 0.1})
    H.set_prior(spec.hyper, "constant", {"kind": "normal", "loc": 0.0, "scale": 2.0})


def test_mle_is_the_default_and_leaves_priors_out(mixed_spec, tmp_path):
    assert mixed_spec.train.objective == "mle" and set(OBJECTIVES) == {"mle", "map", "loo"} | ({"kflow", "kflow_mle"} if _KF else set())
    _priors(mixed_spec)
    text = generate_script(mixed_spec)
    assert "OBJECTIVE = 'mle'" in text and "mll_class=MLL_CLASS" in text and "add_priors" not in text
    assert "MAP in Trainer setup > Loss" in text  # says the priors set in the GUI are not used
    out = _run(mixed_spec, tmp_path, probe=True)
    assert "PRIORS: []" in out and "MLL: ExactMarginalLogLikelihood" in out


def test_map_trains_with_every_prior_kind(mixed_spec, tmp_path):
    _priors(mixed_spec)
    mixed_spec.train.objective = "map"
    text = generate_script(mixed_spec)
    assert "add_priors(model, PRIORS)" in text and "'kind': 'gamma'" in text
    out = _run(mixed_spec, tmp_path, probe=True)
    line = next(l for l in out.splitlines() if l.startswith("PRIORS:"))
    for name in ("lengthscale_prior_gui", "outputscale_prior_gui", "noise_prior_gui", "constant_prior_gui"):
        assert name in line


@pytest.mark.parametrize("with_priors", [False, True])
def test_loo_cross_entropy_trains(mixed_spec, tmp_path, with_priors):
    if with_priors:
        _priors(mixed_spec)
    mixed_spec.train.objective = "loo"
    text = generate_script(mixed_spec)
    assert "MLL_CLASS = gpytorch.mlls.LeaveOneOutPseudoLikelihood" in text
    assert ("add_priors(model, PRIORS)" in text) == with_priors
    out = _run(mixed_spec, tmp_path, probe=True)
    assert "MLL: LeaveOneOutPseudoLikelihood" in out


def test_spec_round_trip_and_old_projects():
    spec = ModelSpec()
    spec.train.objective = "loo"
    assert ModelSpec.from_dict(spec.to_dict()).train.objective == "loo"
    old = ModelSpec().to_dict()
    old["train"].pop("objective")
    assert ModelSpec.from_dict(old).train.objective == "mle"
    old["hyper"]["priors"] = {"raw_noise": {"kind": "normal", "loc": -4.0, "scale": 1.0}}
    assert ModelSpec.from_dict(old).train.objective == "map"  # their priors were always in the loss


def test_session_keeps_the_objective(tmp_path):
    import numpy as np
    import pandas as pd

    from gpplus_gui.session import Session
    from gpplus_gui.state import AppState

    s = AppState(project_dir=tmp_path / "p")
    data = tmp_path / "d.csv"
    pd.DataFrame({"x": np.linspace(0, 1, 8), "y": np.arange(8.0)}).to_csv(data, index=False)
    s.load_file(str(data))
    s.spec.train.objective = "map"
    H.set_prior(s.spec.hyper, "raw_noise", {"kind": "gamma", "concentration": 1.5, "rate": 3.0})
    Session(tmp_path / "sess").save(s)
    r = AppState(project_dir=tmp_path / "q")
    Session(tmp_path / "sess").restore(r)
    assert r.spec.train.objective == "map" and r.spec.hyper.priors["raw_noise"]["kind"] == "gamma"


@pytest.mark.parametrize("prior", [
    {"kind": "lognormal", "loc": -2.0, "scale": 0.7},
    {"kind": "gamma", "concentration": 2.0, "rate": 5.0},
    {"kind": "halfcauchy", "scale": 0.3},
    {"kind": "normal", "loc": 0.5, "scale": 0.4},
])
def test_prior_preview_is_a_density_on_the_log10_axis(prior):
    lo, hi = H.prior_span(prior)
    lo, hi = lo - 6, hi + 6
    xs = [lo + (hi - lo) * i / 6000 for i in range(6001)]
    ys = H.prior_density(prior, xs)
    area = sum(ys) * (xs[1] - xs[0])
    assert math.isclose(area, 1.0, rel_tol=0.02), area


def test_prior_kinds_and_problems():
    assert "horseshoe" in H.prior_kinds_for("raw_noise") and "horseshoe" not in H.prior_kinds_for("raw_lengthscale")
    assert "gamma" not in H.prior_kinds_for("constant") and "gamma" in H.prior_kinds_for("raw_outputscale")
    assert "uniform" not in H.PRIORS  # a constraint does that job (see VALUE_PRIORS)
    hy = ModelSpec().hyper
    hy.priors = {"raw_noise": {"kind": "gamma", "concentration": 0.0, "rate": 1.0},
                 "constant": {"kind": "halfcauchy", "scale": 1.0}}
    msgs = H.problems(hy)
    assert any("shape > 0" in m for m in msgs) and any("positive value" in m for m in msgs)


def test_loocv_is_the_brute_force_leave_one_out_log_density():
    """The LOOCV loss (gpytorch LeaveOneOutPseudoLikelihood, also the paper's GP+ (LOO)) equals leaving each
    point out in turn and scoring it under the Gaussian predictive of the rest, hyperparameters held fixed."""
    import gpytorch
    import torch
    from gpplus.models import GPR

    torch.manual_seed(0)
    x = torch.rand(12, 2, dtype=torch.float64)
    y = torch.sin(4 * x[:, 0]) + x[:, 1] ** 2 + 0.05 * torch.randn(12, dtype=torch.float64)
    model = GPR(x, y)
    model.train()
    out = model(x)
    loo = gpytorch.mlls.LeaveOneOutPseudoLikelihood(model.likelihood, model)(out, y).item()
    with torch.no_grad():
        marg = model.likelihood(out)
        K, m = marg.covariance_matrix, marg.mean
        logs = []
        for i in range(len(y)):
            rest = [j for j in range(len(y)) if j != i]
            Kr = K[rest][:, rest]
            k = K[i, rest]
            mu = m[i] + k @ torch.linalg.solve(Kr, y[rest] - m[rest])
            var = K[i, i] - k @ torch.linalg.solve(Kr, k)
            logs.append(-0.5 * torch.log(2 * math.pi * var) - 0.5 * (y[i] - mu) ** 2 / var)
    assert math.isclose(loo, torch.stack(logs).mean().item(), rel_tol=1e-6, abs_tol=1e-8)
    assert OBJECTIVES["loo"] == "LOO-CV (log pseudo-likelihood)"  # key "loo" unchanged: old projects load
