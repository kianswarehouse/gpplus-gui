from gpplus_gui import comparison as C
from gpplus_gui.spec import ModelSpec


def test_grid_and_baselines():
    s = ModelSpec()
    models = C.grid(s.kernel, s.hyper, s.train, kernels=["RBF", "Matern 5/2"], restarts=[4, 16], losses=["MLE"])
    assert len(models) == 4
    names = [m.name for m in models]
    assert names == ["RBF · 4 restarts", "RBF · 16 restarts", "Matern 5/2 · 4 restarts", "Matern 5/2 · 16 restarts"]
    m = models[2]
    assert m.spec["kernel"]["kind"] == "matern" and m.spec["kernel"]["nu"] == 2.5
    assert m.spec["train"]["num_inits"] == 4 and m.spec["train"]["objective"] == "mle"
    assert [b.model for b in C.baselines(["mean", "nope"])] == ["mean"]
    assert [m.name for m in C.grid(s.kernel, s.hyper, s.train)] == ["base"]


def test_mlp_baseline_fits_and_gives_std():
    import numpy as np

    from gpplus_gui.external_models import mlp_ensemble

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (60, 2))
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2
    m = mlp_ensemble(members=3, epochs=300).fit(X, y)
    mean, std = m.predict(X)
    assert mean.shape == (60,) and (std > 0).all()
    assert np.sqrt(np.mean((mean - y) ** 2)) < 0.5 * np.std(y)
