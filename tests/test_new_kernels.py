"""Matern / cosine / additive Gaussian kernels and log10 vs linear hyperparameter spaces in the GUI."""

import subprocess
import sys

import numpy as np
import pytest

from gpplus_gui import hyper
from gpplus_gui import kernel_expr as E
from gpplus_gui.codegen import generate_script

gpplus = pytest.importorskip("gpplus")
pytestmark = pytest.mark.skipif(not hasattr(gpplus.kernels, "MaternKernel"),
                                reason="needs GP+ with PeriodicKernel / MaternKernel (kian/periodic-kernels)")


def _continuous_only(spec):
    spec.set_role("mat", "ignore")
    spec.set_role("src", "ignore")
    return spec


@pytest.mark.parametrize("kind", ["matern", "cosine", "additive_gaussian", "periodic"])
@pytest.mark.parametrize("space", ["log10", "linear"])
def test_each_kernel_builds_and_has_valid_covariance(mixed_spec, kind, space):
    from gpplus_gui import adapter

    spec = _continuous_only(mixed_spec)
    spec.kernel.custom = True
    spec.kernel.expr = [{"t": "s"}, {"t": "op", "v": "*"}, E.leaf(kind, nu=1.5, space=space)]
    assert spec.problems() == []
    k = adapter.build_cont_kernel(spec)
    X = np.random.default_rng(0).uniform(size=(15, len(spec.continuous)))
    K = adapter.covariance(k, X)
    assert np.linalg.eigvalsh(K).min() > -1e-8
    if space == "linear":
        assert k.base_kernel.param_space("period" if kind == "cosine" else "lengthscale") == "linear"
    assert adapter.missing_defaults(spec) == []


def test_period_is_a_hyperparameter_kind(mixed_spec):
    spec = _continuous_only(mixed_spec)
    spec.kernel.kind = "periodic"
    assert "raw_period" in hyper.relevant_kinds(spec)
    assert hyper.gpplus_defaults()["raw_period"]["method"] == "uniform"
    spec.kernel.kind = "cosine"
    kinds = hyper.relevant_kinds(spec)
    assert "raw_period" in kinds and "raw_lengthscale" not in kinds


def test_linear_space_starts_are_shown_as_log10(mixed_spec):
    from gpplus_gui import adapter

    spec = _continuous_only(mixed_spec)
    spec.kernel.space = "linear"
    hyper.set_init(spec.hyper, "raw_lengthscale", {"method": "uniform", "lower": -1.0, "upper": 0.0})
    X = np.random.default_rng(0).uniform(size=(12, len(spec.continuous)))
    import gpytorch
    import torch

    from gpplus.models import GPR

    model = GPR(torch.as_tensor(X), torch.as_tensor(np.sin(X.sum(1))),
                kernel_module=adapter.build_cont_kernel(spec), likelihood=gpytorch.likelihoods.GaussianLikelihood())
    starts = hyper.starting_values(model, spec.hyper, num_inits=8, seed=0)
    vals = np.array(starts["raw_lengthscale"]).ravel()
    assert vals.min() >= -1.0 - 1e-9 and vals.max() <= 0.0 + 1e-9  # log10 units even though stored linear


def test_equation_shows_the_space():
    eq_log = E.equation([E.leaf("matern", ["a"], nu=0.5)], ["a"])
    eq_lin = E.equation([E.leaf("matern", ["a"], nu=0.5, space="linear")], ["a"])
    assert "10^{" in eq_log.definitions[0] and "\\theta" in eq_lin.definitions[0]
    assert any("linear space" in n for n in eq_lin.notes)
    cos = E.equation([E.leaf("cosine", ["a", "b"])], ["a", "b"]).definitions[0]
    assert "\\prod" in cos and "2\\pi" in cos


def test_old_tokens_load_with_defaults():
    t = E.clean([{"t": "k", "kind": "gaussian", "inputs": [], "ard": True, "power": 1.5}])[0]
    assert t["space"] == "log10" and t["nu"] == 2.5


def test_generated_script_with_matern_linear_runs(mixed_spec, tmp_path):
    spec = _continuous_only(mixed_spec)
    spec.kernel.kind = "matern"
    spec.kernel.nu = 1.5
    spec.kernel.space = "linear"
    hyper.set_init(spec.hyper, "raw_lengthscale", {"method": "normal", "mean": -1.0, "std": 1.0})
    text = generate_script(spec)
    assert 'MaternKernel(nu=1.5' in text and 'space="linear"' in text and "'units': 'log10'" in text
    script = tmp_path / "model.py"
    script.write_text(text, encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test RRMSE" in out.stdout
    assert (tmp_path / "test_model_model.json").exists()


@pytest.mark.parametrize("kind", ["rational_quadratic", "linear", "polynomial", "constant"])
def test_basic_kernels_build(mixed_spec, kind):
    if not hasattr(gpplus.kernels, "LinearKernel"):
        pytest.skip("needs GP+ with LinearKernel")
    from gpplus_gui import adapter

    spec = _continuous_only(mixed_spec)
    spec.kernel.custom = True
    spec.kernel.expr = [{"t": "s"}, {"t": "op", "v": "*"}, E.leaf("gaussian"), {"t": "op", "v": "+"},
                        E.leaf(kind, degree=3)]
    assert spec.problems() == []
    k = adapter.build_cont_kernel(spec)
    X = np.random.default_rng(0).uniform(size=(15, len(spec.continuous)))
    assert np.linalg.eigvalsh(adapter.covariance(k, X)).min() > -1e-6
    assert adapter.missing_defaults(spec) == []
    roles = set(E.KIND_ROLES[kind]) - {"lengthscale"}
    assert {f"raw_{r}" for r in roles} <= set(hyper.relevant_kinds(spec))
    assert E.equation(spec.kernel.tokens(), spec.continuous).definitions


def test_generated_script_with_polynomial_and_prior_runs(mixed_spec, tmp_path):
    if not hasattr(gpplus.kernels, "LinearKernel"):
        pytest.skip("needs GP+ with LinearKernel")
    spec = _continuous_only(mixed_spec)
    spec.kernel.custom = True
    spec.kernel.expr = [{"t": "s"}, {"t": "op", "v": "*"}, E.leaf("rational_quadratic"), {"t": "op", "v": "+"},
                        E.leaf("polynomial", degree=2, space="linear")]
    hyper.set_prior(spec.hyper, "raw_alpha", {"kind": "normal", "loc": 0.0, "scale": 1.0})
    hyper.set_prior(spec.hyper, "raw_variance", {"kind": "normal", "loc": -1.0, "scale": 1.0})
    script = tmp_path / "model.py"
    script.write_text(generate_script(spec), encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test RRMSE" in out.stdout
