"""Kernel flow ρ (paper Eq. 5): the metric, its saved and live traces, and the two kernel flow losses."""

import json
import math
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
import torch

from gpplus_gui import kflow
from gpplus_gui.codegen import generate_script
from gpplus_gui.runfile import GPRun


def _model(n=14, seed=0):
    from gpplus.models import GPR

    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 2, dtype=torch.float64, generator=g)
    y = torch.sin(4 * x[:, 0]) + x[:, 1] ** 2
    return GPR(x, y), x, y


def test_rho_matches_numpy():
    model, x, y = _model()
    subs = kflow.subsets(len(y), k=3, fraction=0.5, seed=7)
    assert len(subs) == 3 and all(len(s) == 7 for s in subs)
    assert all(np.array_equal(a, b) for a, b in zip(subs, kflow.subsets(len(y), k=3, fraction=0.5, seed=7)))
    got = kflow.rho(model, subs=subs, jitter=1e-6)
    model.train()
    with torch.no_grad():
        prior = model(x)
        K = prior.covariance_matrix.numpy() + 1e-6 * np.eye(len(y))
        r = (y - prior.mean).numpy()
    u = r @ np.linalg.solve(K, r)
    want = np.mean([1 - r[s] @ np.linalg.solve(K[np.ix_(s, s)], r[s]) / u for s in subs])
    assert math.isclose(got, want, rel_tol=1e-8) and 0.0 <= got <= 1.0


def test_losses_are_picklable_and_differentiable():
    model, x, y = _model()
    for obj in ("kflow", "kflow_mle"):
        cls = kflow.mll_class(obj, lam=0.5, k=2, seed=1)
        cls = pickle.loads(pickle.dumps(cls))  # parallel restarts send it to worker processes
        mll = cls(model.likelihood, model)
        model.train()
        loss = -mll(model(x), y)
        loss.backward()
        assert torch.isfinite(loss)
        assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())
        model.zero_grad()
    mle = kflow.mll_class("kflow_mle", lam=0.0)(model.likelihood, model)
    import gpytorch

    exact = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
    assert math.isclose(float(mle(model(x), y)), float(exact(model(x), y)), rel_tol=1e-9)  # λ = 0 is MLE


def _run(spec, tmp_path, extra_env=None):
    spec.train.num_inits, spec.train.lbfgs_max_iter = 2, 150
    script = tmp_path / "model.py"
    script.write_text(generate_script(spec), encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                         env=dict(os.environ, **(extra_env or {})))
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    return GPRun(tmp_path / f"{spec.name}.gprun")


from gpplus_gui import capabilities as _caps

needs_kf = pytest.mark.skipif(not _caps.KERNEL_FLOWS, reason="Kernel Flows are hidden in this build (main)")


@needs_kf
@pytest.mark.parametrize("objective", ["kflow", "kflow_mle"])
def test_kernel_flow_losses_train(mixed_spec, tmp_path, objective):
    mixed_spec.train.objective, mixed_spec.train.kflow_lambda = objective, 2.0
    text = generate_script(mixed_spec)
    assert "kernel_flow_loss(" in text and ("lam=2.0" in text) == (objective == "kflow_mle")
    run = _run(mixed_spec, tmp_path)
    assert run.manifest["settings"]["OBJECTIVE"] == objective


@needs_kf
def test_trace_is_saved_in_deployment_mode_and_reopens(mixed_spec, tmp_path):
    mixed_spec.train.deployment_mode = True  # no test data during training: rho still traced
    mixed_spec.train.kflow_k = 3
    run = _run(mixed_spec, tmp_path)
    assert "kflow_curve_offsets" in run and run.manifest["kernel_flow"]["k"] == 3
    it, rho = run.kflow_curve(run.selected)
    assert len(it) >= 2 and it[0] == 0 and np.all((rho >= -1e-6) & (rho <= 1 + 1e-6))
    assert run.restarts[run.selected]["kflow_rho"] is not None
    from gpplus_gui import trainlayout, trainviz

    assert "kflow" in trainlayout.all_charts(run, deployment=True)  # not a test-data plot
    assert any(lbl.startswith("Kernel flow") for lbl, _ in trainviz.summary_rows(run))


def test_trace_off(mixed_spec, tmp_path):
    mixed_spec.train.kflow_metric = False
    assert "KERNEL_FLOW = None" in generate_script(mixed_spec)
    run = _run(mixed_spec, tmp_path)
    assert "kflow_curve_offsets" not in run and len(run.kflow_curve(0)[0]) == 0


def test_live_rows_carry_rho(tmp_path):
    from gpplus_gui.livetrace import LiveRun

    (tmp_path / "r0.jsonl").write_text(json.dumps({"run_index": 0, "labels": ["a"], "theta_init": [0.0]}) + "\n"
                                       + json.dumps([1, 0.5, [0.1]]) + "\n")
    (tmp_path / "s0.jsonl").write_text(json.dumps({"run_index": 0, "fold": None}) + "\n"
                                       + json.dumps([0, None, None, 0.4]) + "\n" + json.dumps([1, None, None, 0.2])
                                       + "\n")
    live = LiveRun(tmp_path)
    live.poll()
    assert "kflow_curve_offsets" in live and "test_curve_offsets" not in live  # deployment: rho only
    it, rho = live.kflow_curve(0)
    assert list(it) == [0, 1] and list(rho) == [0.4, 0.2]
