"""The kernel composer: parsing, equation, building with GPplus and the exported script."""
import subprocess
import sys

import numpy as np
import pytest

from gpplus_gui import adapter
from gpplus_gui import kernel_expr as E
from gpplus_gui.codegen import generate_script
from gpplus_gui.data import build_design
from gpplus_gui.preprocess import prepare

COMPOSED = [E.LP, E.SCALE, E.op("*"), E.leaf("gaussian", ["a"]), E.op("+"), E.SCALE, E.op("*"),
            E.leaf("periodic", ["a"]), E.RP, E.op("*"), E.leaf("power_exponential", ["b"], power=1.3)]


@pytest.mark.parametrize("tokens, msg", [
    ([], "empty"),
    ([E.op("+"), E.leaf()], "starts with"),
    ([E.leaf(), E.leaf()], "next to each other"),
    ([E.LP, E.leaf()], "never closed"),
    ([E.leaf(), E.RP], "no matching"),
    ([E.leaf(), E.op("*")], "ends with"),
])
def test_parse_errors(tokens, msg):
    with pytest.raises(E.ExprError, match=msg):
        E.parse(tokens)


def test_precedence_and_scales():
    tree = E.parse([E.leaf(), E.op("+"), E.leaf(), E.op("*"), E.leaf()])
    assert isinstance(tree, E.BinOp) and tree.op == "+" and tree.right.op == "*"
    tree = E.parse([E.leaf(), E.op("*"), E.SCALE, E.op("*"), E.leaf()])  # σ² anywhere in a product scales it
    assert isinstance(tree, E.Scale) and tree.child.op == "*"
    tree = E.parse(COMPOSED)  # (σ1 k1 + σ2 k2) k3
    assert tree.op == "*" and isinstance(tree.left.left, E.Scale) and tree.left.right.number == 2


@pytest.mark.parametrize("tokens, msg", [
    ([E.SCALE], "on its own"),
    ([E.SCALE, E.op("*"), E.SCALE, E.op("*"), E.leaf()], "Two σ²"),
    ([E.SCALE, E.op("/"), E.leaf()], "only multiply"),
])
def test_scale_errors(tokens, msg):
    with pytest.raises(E.ExprError, match=msg):
        E.parse(tokens)


def test_default_kernel_is_scaled_rbf(mixed_spec):
    assert E.plain(mixed_spec.kernel.tokens()) == "σ² × k1"
    mixed_spec.kernel.output_scale = False
    assert E.plain(mixed_spec.kernel.tokens()) == "k1"
    assert "gp-tex" in E.tex_to_html("k")


def test_equation_mentions_every_kernel():
    eq = E.equation(COMPOSED, ["a", "b"])
    assert r"\sigma_{1}^2" in eq.main and "k_{3}" in eq.main
    assert len([d for d in eq.definitions if d.startswith("k_{")]) == 3
    assert r"\text{b}" in eq.definitions[2] and "1.3" in eq.definitions[2]


def test_unsafe_ops_preview_only(mixed_spec):
    mixed_spec.kernel.custom = True
    mixed_spec.kernel.expr = E.PRESETS["σ² × RBF − σ² × RBF (invalid)"]
    assert any("cannot train" in p for p in mixed_spec.problems())
    assert mixed_spec.problems(preview=True) == []
    with pytest.raises(ValueError):
        generate_script(mixed_spec)


@pytest.mark.parametrize("mixed", [True, False])
def test_composed_kernel_builds_and_script_runs(mixed_df, mixed_spec, tmp_path, mixed):
    if not mixed:
        mixed_spec.set_role("mat", "ignore")
        mixed_spec.set_role("src", "ignore")
    mixed_spec.kernel.custom = True
    mixed_spec.kernel.expr = COMPOSED
    assert mixed_spec.problems() == []
    d = build_design(mixed_df, mixed_spec)
    p = prepare(d, mixed_spec.preprocess, mixed_spec.continuous, mixed_spec.output)
    k = adapter.build_kernel(mixed_spec, d)
    labels = [h.label for h in adapter.hyperparameters(k, mixed_spec)]
    assert "[k3] Lengthscale ω (log10), b" in labels and any(lb.startswith("[σ2") for lb in labels)
    K = adapter.covariance(k, p.X_train[:15])
    assert np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() > -1e-8

    text = generate_script(mixed_spec)
    assert "active_dims=[1]" in text and "PowerExponentialKernelFixed(power=1.3" in text
    (tmp_path / "model.py").write_text(text, encoding="utf-8")
    out = subprocess.run([sys.executable, "model.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "Test RRMSE" in out.stdout
