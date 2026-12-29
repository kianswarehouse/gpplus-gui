"""Checks that the GUI still works with the installed GPplus. Run these after updating GPplus."""
import numpy as np
import pytest

from gpplus_gui import adapter
from gpplus_gui.data import build_design
from gpplus_gui.preprocess import prepare


@pytest.mark.parametrize("kind", ["gaussian", "power_exponential", "periodic"])
@pytest.mark.parametrize("mixed", [True, False])
def test_kernel_hypers_and_covariance(mixed_df, mixed_spec, kind, mixed):
    if not mixed:
        mixed_spec.set_role("mat", "ignore")
        mixed_spec.set_role("src", "ignore")
    mixed_spec.kernel.kind = kind
    d = build_design(mixed_df, mixed_spec)
    p = prepare(d, mixed_spec.preprocess, mixed_spec.continuous, mixed_spec.output)
    k = adapter.build_kernel(mixed_spec, d)
    hypers = adapter.hyperparameters(k, mixed_spec)
    assert any("Lengthscale" in h.label and h.label.endswith(", a") for h in hypers)
    K0 = adapter.covariance(k, p.X_train[:20])
    assert K0.shape == (20, 20) and np.allclose(K0, K0.T)
    h = next(h for h in hypers if h.label.endswith(", a"))
    adapter.set_hyperparameter(k, h.param, h.index, 1.5)
    assert next(x for x in adapter.hyperparameters(k, mixed_spec) if x.key == h.key).value == pytest.approx(1.5)
    assert not np.allclose(adapter.covariance(k, p.X_train[:20]), K0)


def test_build_train_predict(mixed_df, mixed_spec):
    d = build_design(mixed_df, mixed_spec)
    p = prepare(d, mixed_spec.preprocess, mixed_spec.continuous, mixed_spec.output)
    model = adapter.build_model(mixed_spec, d, p.X_train, p.y_train)
    adapter.build_trainer(mixed_spec, model, n_jobs=1).train()
    mean, std = adapter.predict(model, p.X_test)
    assert mean.shape == (len(p.test_idx),) and np.all(std > 0)
