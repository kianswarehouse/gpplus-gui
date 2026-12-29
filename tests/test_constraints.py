"""Constraints of the hyperparameters (GP setup, "Inits, priors & constraints")."""

import json
import math
import subprocess
import sys

import pytest
import torch

from gpplus_gui import adapter
from gpplus_gui import hyper as H
from gpplus_gui.codegen import generate_script
from gpplus_gui.data import build_design
from gpplus_gui.preprocess import prepare
from gpplus_gui.spec import HyperSpec, ModelSpec


def _model(df, spec):
    design = build_design(df, spec)
    prep = prepare(design, spec.preprocess, spec.continuous, spec.output)
    return adapter.build_model(spec, design, prep.X_train, prep.y_train)


def _constraints_of(model, pname):
    return [getattr(m, f"{pname}_constraint") for _, m in model.named_modules()
            if pname in dict(m.named_parameters(recurse=False))]


def test_defaults_are_read_from_gpplus():
    d = H.gpplus_constraint_defaults()
    assert set(H.CONSTRAINED_KINDS) <= set(d)
    assert d["raw_lengthscale"]["type"] == "interval" and d["raw_lengthscale"]["lower"] < d["raw_lengthscale"]["upper"]
    assert d["raw_outputscale"]["type"] == "interval"
    assert d["raw_noise"]["type"] == "interval"
    assert d["raw_noise@gaussian"] == {"type": "greater_than", "lower": -4.0}  # GPyTorch: noise > 1e-4
    assert d["constant"] == {"type": "none"}
    # the defaults are what a freshly built model really has
    import gpplus.kernels

    c = gpplus.kernels.GaussianKernel().raw_lengthscale_constraint
    assert H.describe_constraint(c) == d["raw_lengthscale"]


def test_only_changes_are_stored_and_reset():
    hy = HyperSpec()
    H.set_constraint(hy, "raw_lengthscale", H.default_constraint("raw_lengthscale"))
    assert hy.constraints == {}
    H.set_constraint(hy, "raw_lengthscale", {"type": "interval", "lower": -3, "upper": 2})
    assert hy.constraints["raw_lengthscale"] == {"type": "interval", "lower": -3.0, "upper": 2.0, "margin": 0.01}
    H.set_constraint(hy, "raw_lengthscale", H.default_constraint("raw_lengthscale"))
    assert hy.constraints == {}
    # the noise default depends on the likelihood
    H.set_constraint(hy, "raw_noise", {"type": "greater_than", "lower": -4.0}, likelihood="gaussian")
    assert hy.constraints == {}
    H.set_constraint(hy, "raw_noise", {"type": "greater_than", "lower": -4.0}, likelihood="log")
    assert hy.constraints["raw_noise"]["type"] == "greater_than"


def test_changing_type_keeps_bounds():
    old = {"type": "interval", "lower": -3.0, "upper": 2.0, "margin": 0.05}
    gt = H.constraint_with_type("raw_lengthscale", "greater_than", old)
    assert gt == {"type": "greater_than", "lower": -3.0, "margin": 0.05}
    lt = H.constraint_with_type("raw_lengthscale", "less_than", gt)
    assert lt["type"] == "less_than" and "upper" in lt and "lower" not in lt
    assert H.constraint_with_type("raw_noise", "none", old, "gaussian") == {"type": "none"}


def test_problems_and_warnings():
    hy = HyperSpec(constraints={"raw_lengthscale": {"type": "interval", "lower": 2.0, "upper": 1.0, "margin": 0.01},
                                "raw_outputscale": {"type": "interval", "lower": 0.0, "upper": 1.0, "margin": 0.6}})
    msgs = H.problems(hy)
    assert len(msgs) == 2 and "lower < upper" in msgs[0] and "margin" in msgs[1]
    assert ModelSpec(hyper=hy).problems(preview=True)  # they reach the spec's problems (block training)
    ok = HyperSpec(constraints={"raw_noise": {"type": "interval", "lower": -3.0, "upper": 0.0, "margin": 0.01}})
    assert H.problems(ok) == []
    # GP+'s noise initializer is Uniform(-7, -1): partly outside [-3, 0]
    assert any("outside the constraint" in w for w in H.constraint_warnings(ok, "raw_noise"))
    H.set_prior(ok, "raw_noise", {"kind": "normal", "loc": -5.0, "scale": 0.5})
    assert any("prior's mean" in w for w in H.constraint_warnings(ok, "raw_noise"))
    assert H.constraint_warnings(HyperSpec(), "raw_lengthscale") == []


def test_spec_round_trip_and_old_files(tmp_path):
    hy = HyperSpec(constraints={"raw_lengthscale": {"type": "less_than", "upper": 1.0, "margin": 0.01}})
    spec = ModelSpec(hyper=hy)
    path = spec.save(tmp_path / "p.json")
    assert ModelSpec.load(path).hyper == hy
    # a project file from before constraints existed: no "constraints" key -> the defaults
    d = json.loads(path.read_text())
    del d["hyper"]["constraints"]
    old = ModelSpec.from_dict(d)
    assert old.hyper.constraints == {}
    assert H.constraint_for(old.hyper, "raw_lengthscale") == H.default_constraint("raw_lengthscale")


def test_presets_keep_constraints(tmp_path):
    path = tmp_path / "p.json"
    hy = HyperSpec(constraints={"constant": {"type": "interval", "lower": -1.0, "upper": 1.0, "margin": 0.01}})
    H.save_preset("c", hy, path)
    other = HyperSpec()
    H.apply_preset(other, H.load_presets(path)["c"])
    assert other == hy
    # presets saved before constraints existed
    path.write_text(json.dumps({"old": {"init": {}, "priors": {}}}))
    H.apply_preset(other, H.load_presets(path)["old"])
    assert other == HyperSpec()


def test_adapter_applies_constraints(mixed_df, mixed_spec):
    mixed_spec.set_role("mat", "ignore")
    mixed_spec.set_role("src", "ignore")
    default = _model(mixed_df, mixed_spec)
    lo0 = float(_constraints_of(default, "raw_lengthscale")[0].lower_bound)
    H.set_constraint(mixed_spec.hyper, "raw_lengthscale", {"type": "interval", "lower": -2.0, "upper": 1.0})
    H.set_constraint(mixed_spec.hyper, "raw_noise", {"type": "greater_than", "lower": -5.0})
    H.set_constraint(mixed_spec.hyper, "constant", {"type": "interval", "lower": -0.5, "upper": 0.5})
    model = _model(mixed_df, mixed_spec)
    (ls,) = _constraints_of(model, "raw_lengthscale")
    assert (float(ls.lower_bound), float(ls.upper_bound)) == (-2.0, 1.0) != (lo0, 1.0)
    (noise,) = _constraints_of(model, "raw_noise")
    assert float(noise.lower_bound) == -5.0 and math.isinf(float(noise.upper_bound))
    (const,) = _constraints_of(model, "raw_constant")
    assert float(const.upper_bound) == 0.5
    assert ls.lower_bound.dtype == torch.float64
    # a value far outside is held inside the bounds, and the restarts' start values respect them
    owner = next(m for _, m in model.named_modules() if getattr(m, "raw_lengthscale_constraint", None) is ls)
    with torch.no_grad():
        owner.raw_lengthscale.fill_(10.0)
    assert float(ls.transform(owner.raw_lengthscale).max()) <= 1.0
    starts = H.starting_values(model, mixed_spec.hyper, 4, 0)
    assert all(-2.0 <= v <= 1.0 for run in starts["raw_lengthscale"] for v in run)
    # the kernel sliders get finite ends even for an open bound
    H.set_constraint(mixed_spec.hyper, "raw_lengthscale", {"type": "greater_than", "lower": -2.0})
    hp = adapter.hyperparameters(adapter.build_cont_kernel(mixed_spec), mixed_spec)
    assert all(math.isfinite(h.hi) for h in hp)


def test_gaussian_likelihood_noise_on_variance(mixed_df, mixed_spec):
    mixed_spec.set_role("mat", "ignore")
    mixed_spec.set_role("src", "ignore")
    mixed_spec.kernel.likelihood = "gaussian"
    H.set_constraint(mixed_spec.hyper, "raw_noise", {"type": "interval", "lower": -6.0, "upper": -1.0}, "gaussian")
    assert "margin" not in mixed_spec.hyper.constraints["raw_noise"]
    model = _model(mixed_df, mixed_spec)
    (c,) = _constraints_of(model, "raw_noise")
    assert type(c).__name__ == "Interval"
    assert math.isclose(float(c.lower_bound), 1e-6, rel_tol=1e-6) and math.isclose(float(c.upper_bound), 0.1, rel_tol=1e-6)
    assert H.describe_constraint(c, variance_scale=True) == {"type": "interval", "lower": -6.0, "upper": -1.0}


def test_codegen_only_when_changed(mixed_spec):
    text = generate_script(mixed_spec)
    assert "CONSTRAINTS" not in text and "add_constraints" not in text
    H.set_constraint(mixed_spec.hyper, "raw_lengthscale", {"type": "interval", "lower": -3.0, "upper": 2.0})
    text = generate_script(mixed_spec)
    assert "CONSTRAINTS = {'raw_lengthscale': {'type': 'interval', 'lower': -3.0, 'upper': 2.0, 'margin': 0.01}}" in text
    assert "def add_constraints(model, constraints):" in text
    assert text.index("add_constraints(model, CONSTRAINTS)") < text.index("trainer = ")
    compile(text, "model.py", "exec")


@pytest.mark.parametrize("likelihood", ["log", "gaussian"])
def test_script_with_constraints_runs(mixed_spec, tmp_path, likelihood):
    mixed_spec.kernel.likelihood = likelihood
    mixed_spec.train.num_inits = 2
    H.set_constraint(mixed_spec.hyper, "raw_lengthscale", {"type": "interval", "lower": -3.0, "upper": 1.5}, likelihood)
    H.set_constraint(mixed_spec.hyper, "raw_noise", {"type": "greater_than", "lower": -5.0}, likelihood)
    H.set_constraint(mixed_spec.hyper, "constant", {"type": "interval", "lower": -2.0, "upper": 2.0}, likelihood)
    H.set_prior(mixed_spec.hyper, "raw_lengthscale", {"kind": "normal", "loc": -1.0, "scale": 1.0})
    text = generate_script(mixed_spec)
    text = text.replace("    print(model)\n", "    print(model)\n    print('CONS:', {n: repr(c) for n, c in "
                        "model.named_constraints() if 'raw_lengthscale' in n or 'raw_noise' in n or 'raw_constant' in n})\n")
    script = tmp_path / "model.py"
    script.write_text(text, encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test RRMSE" in out.stdout
    line = next(l for l in out.stdout.splitlines() if l.startswith("CONS:"))
    assert "SoftClamp(-3, 1.5" in line and "raw_constant_constraint" in line
    assert ("GreaterThan" in line) == (likelihood == "gaussian")
