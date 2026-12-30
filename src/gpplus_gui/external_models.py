"""Comparison models for studies: anything with ``fit(X, y)`` and ``predict(X)``.

A study runs these next to GP+ models on the same data, split, transforms and scores
(see ``codegen.generate_external_script``). ``predict`` returns the mean, or
``(mean, std)`` when the model has an uncertainty; without one, NIS and coverage are blank.

Add your own by import path, ``"my_package.my_module:make_model"``, where ``make_model(**kwargs)``
returns such an object. The ones below are listed in the GUI by name (``EXTERNAL_MODELS``).
"""

from __future__ import annotations

import numpy as np

# name -> (import path, label, pip package that must be installed)
EXTERNAL_MODELS = {
    "tabpfn": ("gpplus_gui.external_models:tabpfn", "TabPFN regressor", "tabpfn"),
    "sklearn_gp": ("gpplus_gui.external_models:sklearn_gp", "scikit-learn GP (Matern 2.5 + noise)", "scikit-learn"),
    "random_forest": ("gpplus_gui.external_models:random_forest", "Random forest (std over trees)", "scikit-learn"),
    "mean": ("gpplus_gui.external_models:mean_baseline", "Mean of the training y (baseline)", None),
    "mlp": ("gpplus_gui.external_models:mlp_ensemble", "Neural network (5 small MLPs, std over them)", "torch"),
}


def is_installed(package) -> bool:
    if package is None:
        return True
    from importlib.util import find_spec

    return find_spec({"scikit-learn": "sklearn"}.get(package, package)) is not None


class MeanBaseline:
    """Predicts the training mean with the training std: RRMSE near 1 by construction."""

    def fit(self, X, y):
        self.mean_, self.std_ = float(np.mean(y)), float(np.std(y))
        return self

    def predict(self, X):
        n = len(X)
        return np.full(n, self.mean_), np.full(n, self.std_)


def mean_baseline() -> MeanBaseline:
    return MeanBaseline()


class _TabPFN:
    """TabPFN's regressor with a std from its predictive quantiles (16th to 84th percentile)."""

    def __init__(self, **kwargs):
        from tabpfn import TabPFNRegressor

        self.model = TabPFNRegressor(**kwargs)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        mean = np.asarray(self.model.predict(X), dtype=float)
        try:
            lo, hi = self.model.predict(X, output_type="quantiles", quantiles=[0.158655, 0.841345])
            std = (np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)) / 2
        except TypeError:  # an old TabPFN without quantile output
            std = np.full(len(mean), np.nan)
        return mean, std


def tabpfn(**kwargs) -> _TabPFN:
    return _TabPFN(**kwargs)


class _SklearnGP:
    def __init__(self, **kwargs):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        kwargs.setdefault("n_restarts_optimizer", 5)
        kwargs.setdefault("normalize_y", True)
        self.kwargs = kwargs
        self.make = lambda d: GaussianProcessRegressor(
            kernel=ConstantKernel() * Matern(length_scale=np.ones(d), nu=2.5) + WhiteKernel(1e-3), **self.kwargs)

    def fit(self, X, y):
        self.model = self.make(X.shape[1]).fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X, return_std=True)


def sklearn_gp(**kwargs) -> _SklearnGP:
    return _SklearnGP(**kwargs)


class _Forest:
    def __init__(self, **kwargs):
        from sklearn.ensemble import RandomForestRegressor

        kwargs.setdefault("n_estimators", 300)
        kwargs.setdefault("random_state", 0)
        self.model = RandomForestRegressor(**kwargs)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        per_tree = np.stack([t.predict(X) for t in self.model.estimators_])
        return per_tree.mean(axis=0), per_tree.std(axis=0)


def random_forest(**kwargs) -> _Forest:
    return _Forest(**kwargs)


class _MLPEnsemble:
    """A small neural-network baseline: ``members`` MLPs (2 hidden layers, tanh) trained with Adam on the scaled
    data, each from its own seed. Mean = the members' average; std = sqrt(their variance + the training
    residual variance), so it is not over-confident far from the data. Uses torch (already needed by GP+)."""

    def __init__(self, members: int = 5, hidden: int = 64, epochs: int = 800, lr: float = 0.01,
                 weight_decay: float = 1e-4, seed: int = 0):
        self.members, self.hidden, self.epochs, self.lr, self.wd, self.seed = members, hidden, epochs, lr, \
            weight_decay, seed

    def fit(self, X, y):
        import torch

        X = torch.as_tensor(np.asarray(X, dtype=float), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(y, dtype=float).reshape(-1, 1), dtype=torch.float32)
        self.nets = []
        for k in range(self.members):
            torch.manual_seed(self.seed + k)
            net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.hidden), torch.nn.Tanh(),
                                      torch.nn.Linear(self.hidden, self.hidden), torch.nn.Tanh(),
                                      torch.nn.Linear(self.hidden, 1))
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.wd)
            for _ in range(self.epochs):
                opt.zero_grad()
                loss = torch.mean((net(X) - y) ** 2)
                loss.backward()
                opt.step()
            self.nets.append(net.eval())
        with torch.no_grad():
            pred = torch.stack([n(X) for n in self.nets]).mean(0)
        self.res_var_ = float(torch.mean((pred - y) ** 2))
        return self

    def predict(self, X):
        import torch

        X = torch.as_tensor(np.asarray(X, dtype=float), dtype=torch.float32)
        with torch.no_grad():
            P = torch.stack([n(X) for n in self.nets]).squeeze(-1).numpy().astype(float)
        mean = P.mean(0)
        return mean, np.sqrt(P.var(0) + self.res_var_)


def mlp_ensemble(**kwargs) -> _MLPEnsemble:
    return _MLPEnsemble(**kwargs)
