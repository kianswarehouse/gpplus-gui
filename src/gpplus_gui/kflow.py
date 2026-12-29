"""Kernel flows: the ρ of Owhadi & Yoo, as a training-data metric and as a loss.

For a subset s of the training points (Owhadi & Yoo, "Kernel Flows: from learning kernels from data into the
abyss", 2019)::

    ρ = 1 − [(y_s − m_s)ᵀ K_s⁻¹ (y_s − m_s)] / [(y − m)ᵀ K⁻¹ (y − m)]

with K the PRIOR kernel matrix (no noise term; a small jitter keeps the Cholesky stable) and m the
prior mean, as in the paper's GP+ (``training_metrics.compute_kf_metric_tensor``). ρ is in [0, 1]: small
when half the points already explain the data as well as all of them, i.e. the kernel generalizes.

Random subsets on every step would make the objective noisy (and break L-BFGS's line search), so the GUI
draws K subsets once per run from a seed and averages ρ over them: the same subsets for every restart
and every iteration, which makes ρ a deterministic function of the hyperparameters.

ρ does not change when K is scaled, so it cannot set the output scale on its own, and it ignores the noise;
"Kernel flow + MLE" (MLE + λ ρ) keeps the likelihood for those, as the paper suggests.
Nothing here touches test data, so the metric is shown in the deployment view too.
"""

from __future__ import annotations

from functools import partial
from typing import Optional, Sequence

import gpytorch
import numpy as np

DEFAULTS = {"k": 5, "fraction": 0.5, "seed": 0}

# Shown with the kernel flow parts of the GUI. The ρ formula matches Owhadi & Yoo (2019) (checked against
# ||u - v||²/||u||² from the two interpolants); how it is used differs, and the losses are not yet checked.
VARIANT_NOTE = ("Kernel Flows variant: ρ on fixed random halves of the training data, prior kernel without noise "
                "(Owhadi & Yoo, 2019, draw new random batches at every step).")
EXPERIMENTAL_NOTE = "* Experimental: this may not be working correctly in the current build."


def subsets(n: int, k: int = 5, fraction: float = 0.5, seed: int = 0) -> list[np.ndarray]:
    """``k`` sorted random subsets of ``range(n)``, each of round(fraction * n) points (1 to n - 1)."""
    if n < 2:
        return []
    size = int(min(max(round(float(fraction) * n), 1), n - 1))
    rng = np.random.default_rng(int(seed))
    return [np.sort(rng.choice(n, size=size, replace=False)) for _ in range(max(int(k), 1))]


def rho_from_matrix(K, r, subs: Sequence[np.ndarray], jitter: float = 1e-6):
    """Mean ρ over the subsets, from the prior kernel matrix ``K`` (n x n tensor) and residuals ``r = y − m``.

    Differentiable (torch). Retries with more jitter if a Cholesky factorization fails."""
    import torch

    n = K.shape[-1]
    eye = torch.eye(n, dtype=K.dtype, device=K.device)
    last = None
    for extra in (1.0, 10.0, 100.0, 1000.0):
        try:
            Kj = K + (jitter * extra) * eye
            L = torch.linalg.cholesky(Kj)
            u = (r * torch.cholesky_solve(r.unsqueeze(-1), L).squeeze(-1)).sum().clamp(min=1e-300)
            rhos = []
            for s in subs:
                idx = torch.as_tensor(s, dtype=torch.long, device=K.device)
                Ls = torch.linalg.cholesky(Kj[idx][:, idx])
                rs = r[idx]
                v = (rs * torch.cholesky_solve(rs.unsqueeze(-1), Ls).squeeze(-1)).sum()
                rhos.append(1.0 - v / u)
            return torch.stack(rhos).mean()
        except RuntimeError as exc:  # not positive definite: more jitter
            last = exc
    raise last


def rho_of_dist(function_dist, target, subs, jitter: float = 1e-6):
    """ρ from the prior distribution an ExactGP returns in train mode for its training inputs."""
    K = function_dist.lazy_covariance_matrix.to_dense()
    r = (target - function_dist.mean).reshape(-1)
    return rho_from_matrix(K, r, subs, jitter)


def rho(model, x=None, y=None, subs=None, jitter: float = 1e-6, **subset_kwargs) -> float:
    """ρ of a model at its current hyperparameters, on its training data (no gradients)."""
    import gpytorch
    import torch

    x = model.train_inputs[0] if x is None else x
    y = model.train_targets if y is None else y
    subs = subsets(x.shape[0], **{**DEFAULTS, **subset_kwargs}) if subs is None else subs
    model.train()
    with torch.no_grad(), gpytorch.settings.cholesky_jitter(jitter):
        return float(rho_of_dist(model(x), y, subs, jitter))


class KernelFlowLoss(gpytorch.mlls.MarginalLogLikelihood):
    """Kernel flow ρ as the objective: the trainer maximizes −ρ (minimizes ρ). Registered priors are added."""

    def __init__(self, likelihood, model, k=5, fraction=0.5, seed=0, jitter=1e-6):
        super().__init__(likelihood, model)
        self.k, self.fraction, self.seed, self.jitter = k, fraction, seed, jitter
        self._subs: dict = {}

    def _subsets(self, n):
        if n not in self._subs:
            self._subs[n] = subsets(n, self.k, self.fraction, self.seed)
        return self._subs[n]

    def forward(self, function_dist, target, *params, **kwargs):
        n = target.shape[-1]
        res = -rho_of_dist(function_dist, target, self._subsets(n), self.jitter) * n
        for _, module, prior, closure, _ in self.model.named_priors():
            res = res + prior.log_prob(closure(module)).sum()
        return res / n


class KernelFlowMLE(gpytorch.mlls.ExactMarginalLogLikelihood):
    """MLE + λ ρ: the exact marginal log likelihood (per point, priors included) minus λ times ρ."""

    def __init__(self, likelihood, model, lam=1.0, k=5, fraction=0.5, seed=0, jitter=1e-6):
        super().__init__(likelihood, model)
        self.lam, self.k, self.fraction, self.seed, self.jitter = lam, k, fraction, seed, jitter
        self._subs: dict = {}

    def forward(self, function_dist, target, *params, **kwargs):
        n = target.shape[-1]
        if n not in self._subs:
            self._subs[n] = subsets(n, self.k, self.fraction, self.seed)
        mll = super().forward(function_dist, target, *params, **kwargs)
        return mll - self.lam * rho_of_dist(function_dist, target, self._subs[n], self.jitter)


def mll_class(objective: str, lam: float = 1.0, k: int = 5, fraction: float = 0.5, seed: int = 0,
              jitter: float = 1e-6):
    """The trainer's ``mll_class`` for "kflow" or "kflow_mle" (a picklable partial, for parallel restarts)."""
    if objective == "kflow":
        return partial(KernelFlowLoss, k=k, fraction=fraction, seed=seed, jitter=jitter)
    if objective == "kflow_mle":
        return partial(KernelFlowMLE, lam=lam, k=k, fraction=fraction, seed=seed, jitter=jitter)
    raise ValueError(objective)


def curve(model, thetas: Sequence, set_theta, subs, jitter: float = 1e-6) -> list[Optional[float]]:
    """ρ at each hyperparameter vector (``set_theta(model, theta)`` writes one in); None where it fails."""
    out = []
    for th in thetas:
        try:
            set_theta(model, th)
            out.append(rho(model, subs=subs, jitter=jitter))
        except Exception:  # noqa: BLE001  (an unstable iterate: leave a gap)
            out.append(None)
    return out
