"""The one place that talks to GPplus (and torch / gpytorch).

Keep every GPplus call in this file. When the GPplus API changes, this is the file to
update, and ``tests/test_adapter.py`` tells you whether the GUI still works with it.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .data import Design
from . import hyper as H
from . import kernel_expr as E
from .spec import ModelSpec

DTYPE = torch.float64


def _gp():
    """Import GPplus lazily so the GUI can open (and show an error) even if it is missing."""
    import gpplus  # noqa: F401
    import gpplus.kernels
    import gpplus.likelihoods
    import gpplus.models
    import gpplus.training

    return gpplus


def gpplus_version() -> str:
    try:
        from importlib.metadata import version

        return version("gpplus")
    except Exception:  # noqa: BLE001
        return "unknown"


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------
def _op_kernel_class(op: str):
    import gpytorch
    from linear_operator import to_dense

    class OpKernel(gpytorch.kernels.Kernel):
        is_stationary = False

        def __init__(self, a, b):
            super().__init__()
            self.a, self.b = a, b

        def forward(self, x1, x2, diag=False, **params):
            ka = to_dense(self.a(x1, x2, diag=diag, **params))
            kb = to_dense(self.b(x1, x2, diag=diag, **params))
            return ka - kb if op == "-" else ka / kb

    OpKernel.__name__ = "DifferenceKernel" if op == "-" else "QuotientKernel"
    return OpKernel


def _leaf_kernel(lf: E.Leaf, continuous: list[str], number_leaves: bool):
    gp = _gp()
    t = lf.token
    names = E.resolve_inputs(t, continuous)
    ard = len(names) if (t.get("ard", True) and len(names) > 1) else None
    kw = {"ard_num_dims": ard}
    if t.get("inputs"):
        kw["active_dims"] = [continuous.index(n) for n in names]
    if t.get("space", "log10") == "linear":
        kw["space"] = "linear"  # GP+ with hyperparameter spaces (kian/periodic-kernels and later)
    kind = t["kind"]
    from . import capabilities as caps

    if kind in E.LEAF_KINDS and not caps.kernel_available(kind):
        raise RuntimeError(f"{E.LEAF_KINDS[kind]['label']} kernel: {caps.NEWER_GP}.")
    if kind == "gaussian":
        k = gp.kernels.GaussianKernel(**kw)
    elif kind == "power_exponential":
        k = gp.kernels.PowerExponentialKernelFixed(power=float(t.get("power", 1.5)), **kw)
    elif kind == "periodic":
        k = gp.kernels.PeriodicKernel(**kw)
    elif kind == "cosine":
        k = gp.kernels.CosineKernel(**kw)
    elif kind == "matern":
        k = gp.kernels.MaternKernel(nu=float(t.get("nu", 2.5)), **kw)
    elif kind == "additive_gaussian":
        k = gp.kernels.AdditiveGaussianKernel(**kw)
    elif kind == "rational_quadratic":
        k = gp.kernels.RationalQuadraticKernel(**kw)
    elif kind == "linear":
        k = gp.kernels.LinearKernel(**kw)
    elif kind == "polynomial":
        k = gp.kernels.PolynomialKernel(power=int(t.get("degree", 2)), **kw)
    elif kind == "constant":
        kw.pop("ard_num_dims", None)
        k = gp.kernels.ConstantKernel(**kw)
    else:
        raise ValueError(f"Unknown kernel {kind!r}")
    k._gui_tag = f"k{lf.number}" if number_leaves else ""  # labels for the hyperparameter sliders
    k._gui_inputs = names
    return k


def _build_tree(node, continuous: list[str], number_leaves: bool):
    gp = _gp()
    if isinstance(node, E.Leaf):
        return _leaf_kernel(node, continuous, number_leaves)
    if isinstance(node, E.Scale):
        k = gp.kernels.LogScaleKernel(_build_tree(node.child, continuous, number_leaves))
        inner = [f"k{lf.number}" for lf in E.leaves(node.child)]
        k._gui_tag = f"σ{node.number} on {'·'.join(inner)}" if number_leaves else ""
        return k
    a = _build_tree(node.left, continuous, number_leaves)
    b = _build_tree(node.right, continuous, number_leaves)
    if node.op == "+":
        return a + b
    if node.op == "*":
        return a * b
    return _op_kernel_class(node.op)(a, b)


def _scaled_tree(spec: ModelSpec):
    """The parsed expression with its output scales, and whether one scale should wrap everything instead."""
    tree = E.parse(spec.kernel.tokens())  # output scales are σ² tokens in the expression
    if spec.uses_mvmf and isinstance(tree, E.Scale):  # σ² × (whole kernel): put it around the MVMF kernel, as before
        return tree.child, True
    return tree, False


def build_cont_kernel(spec: ModelSpec):
    """The kernel on the continuous inputs, from the spec's kernel expression (see kernel_expr.py)."""
    tree, _ = _scaled_tree(spec)
    return _build_tree(tree, spec.continuous, number_leaves=len(E.leaves(tree)) > 1)


def missing_defaults(spec: ModelSpec, parameter_configs: Optional[dict] = None) -> list[dict]:
    """Hyperparameters of the kernel that GP+ has no start values for (empty with an older GP+)."""
    try:
        from gpplus.training import find_missing_defaults
    except ImportError:
        return []
    if not spec.continuous:
        return []
    return find_missing_defaults(build_cont_kernel(spec), parameter_configs)


def build_kernel(spec: ModelSpec, design: Design):
    gp = _gp()
    n_cont = len(design.cont_cols)
    if spec.uses_mvmf:
        outer_scale = _scaled_tree(spec)[1] if n_cont else spec.kernel.output_scale
        kernel = gp.kernels.MVMFKernel(
            cont_cols=list(design.cont_cols) or None,
            cat_cols=[list(g) for g in design.cat_cols] or None,
            source_cols=list(design.source_cols) or None,
            cont_kernel=build_cont_kernel(spec) if n_cont else None,
            z_dim=int(spec.kernel.z_dim),
        )
        if outer_scale:
            kernel = gp.kernels.LogScaleKernel(kernel)
    else:
        kernel = build_cont_kernel(spec)
    kernel = kernel.to(DTYPE)
    apply_constraints(spec, kernel)
    return kernel


def apply_constraints(spec: ModelSpec, module):
    """Replace GP+'s default constraints by the ones changed in "Inits, priors & constraints"."""
    if spec.hyper.constraints:
        H.add_constraints(module, spec.hyper.constraints)
    return module


def build_mean(spec: ModelSpec):
    import gpytorch

    return gpytorch.means.ZeroMean() if spec.kernel.mean == "zero" else gpytorch.means.ConstantMean()


def build_likelihood(spec: ModelSpec):
    gp = _gp()
    import gpytorch

    if spec.kernel.likelihood == "gaussian":
        return gpytorch.likelihoods.GaussianLikelihood()
    return gp.likelihoods.LogGaussianLikelihood()


def build_model(spec: ModelSpec, design: Design, X_train: np.ndarray, y_train: np.ndarray):
    gp = _gp()
    model = gp.models.GPR(
        torch.as_tensor(X_train, dtype=DTYPE),
        torch.as_tensor(y_train, dtype=DTYPE),
        likelihood=build_likelihood(spec),
        mean_module=build_mean(spec),
        kernel_module=build_kernel(spec, design),
    )
    apply_constraints(spec, model.likelihood)
    apply_constraints(spec, model.mean_module)
    return model


def build_multitask_model(spec: ModelSpec, design: Design, X_train: np.ndarray, Y_train: np.ndarray):
    """GP+'s MTGPR exactly as the multi-output script builds it (codegen_mo): the kernel on the inputs is shared,
    B = W Wᵀ + diag(v) between the outputs."""
    import gpytorch

    gp = _gp()
    T, rank = Y_train.shape[1], int(spec.kernel.task_rank)
    return gp.models.MTGPR(
        torch.as_tensor(X_train, dtype=DTYPE), torch.as_tensor(Y_train, dtype=DTYPE), num_tasks=T, rank_kernel=rank,
        kernel_module=gpytorch.kernels.MultitaskKernel(build_kernel(spec, design), num_tasks=T, rank=rank),
        mean_module=gpytorch.means.MultitaskMean(gpytorch.means.ConstantMean(), num_tasks=T),
        likelihood=gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=T)).to(DTYPE)


def build_trainer(spec: ModelSpec, model, callbacks: Optional[list] = None, n_jobs: Optional[int] = None):
    gp = _gp()
    t = spec.train
    if n_jobs is None:
        n_jobs = t.workers()
    kwargs = dict(model=model, num_inits=int(t.num_inits), seed=int(t.seed), device=t.device,
                  callbacks=callbacks, n_jobs=n_jobs, dtype=getattr(torch, t.dtype, torch.float64))
    if "backend" in inspect.signature(gp.training.GPTrainer.__init__).parameters:
        kwargs["backend"] = t.backend  # GP+ before the backend option always uses loky on the CPU
    if t.optimizer == "adam":
        kwargs.update(optimizer_class=torch.optim.Adam, optimizer_kwargs={"lr": float(t.learning_rate)},
                      num_epochs=int(t.num_epochs))
    kwargs["mll_class"] = mll_class(spec)
    return gp.training.GPTrainer(**kwargs)


def mll_class(spec: ModelSpec):
    """The gpytorch objective of Trainer setup > Loss (MLE and MAP differ only in the priors registered)."""
    import gpytorch

    t = spec.train
    if t.objective == "loo":
        return gpytorch.mlls.LeaveOneOutPseudoLikelihood
    if t.objective in ("kflow", "kflow_mle"):
        from .kflow import mll_class as kernel_flow_loss

        return kernel_flow_loss(t.objective, lam=float(t.kflow_lambda), k=int(t.kflow_k),
                                fraction=float(t.kflow_fraction), seed=int(t.kflow_seed),
                                jitter=float(t.cholesky_jitter))
    return gpytorch.mlls.ExactMarginalLogLikelihood


def predict(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gp = _gp()
    mean, _lo, _hi, std = gp.training.evaluate_gp_model(model, torch.as_tensor(X, dtype=DTYPE))
    return mean.detach().cpu().numpy(), std.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Hyperparameters for the kernel sliders
# ---------------------------------------------------------------------------
@dataclass
class Hyper:
    key: str  # unique id, e.g. "base_kernel.raw_lengthscale[0]"
    param: str  # parameter name in the module
    index: int  # flat index inside that parameter
    label: str  # what the GUI shows
    help: str
    value: float  # value after the constraint transform (the number GPplus reports)
    lo: float
    hi: float


_HELP = {
    "raw_lengthscale": "log10 of ω (inverse squared lengthscale). Higher = the function changes faster along this input.",
    "raw_outputscale": "log10 of the output scale (signal variance). Higher = larger swings away from the mean.",
    "raw_period": "log10 of the period. The pattern repeats every 10^value units of the (scaled) input.",
}


def hyperparameters(kernel, spec: ModelSpec) -> list[Hyper]:
    """Every bounded kernel hyperparameter, one entry per scalar, with readable labels."""
    out: list[Hyper] = []
    cont_names = spec.continuous
    for name, param, constraint in kernel.named_parameters_and_constraints():
        leaf = name.split(".")[-1]
        if constraint is None or leaf not in _HELP:
            continue
        lo = float(constraint.lower_bound)
        hi = float(constraint.upper_bound)
        bounds = H.KINDS.get(leaf, {}).get("bounds") or (-3.0, 3.0)
        lo = lo if np.isfinite(lo) else min(bounds[0], hi - 1.0)  # an open side: the slider still needs an end
        hi = hi if np.isfinite(hi) else max(bounds[1], lo + 1.0)
        values = constraint.transform(param.detach()).reshape(-1)
        owner = kernel.get_submodule(name.rsplit(".", 1)[0]) if "." in name else kernel
        tag = getattr(owner, "_gui_tag", "")
        names = getattr(owner, "_gui_inputs", cont_names)
        for i, v in enumerate(values.tolist()):
            if leaf == "raw_outputscale":
                label = "Output scale (log10)"
            else:
                what = "Lengthscale ω" if leaf == "raw_lengthscale" else "Period"
                where = ""
                if "cat_kernel" in name:
                    where = f"categorical latent {i}"
                elif "source_kernel" in name:
                    where = f"source latent {i}"
                elif len(values) == 1:
                    where = names[0] if len(names) == 1 else "all inputs"
                elif i < len(names):
                    where = names[i]
                label = f"{what} (log10), {where}" if where else f"{what} (log10)"
            if tag:
                label = f"[{tag}] {label}"
            out.append(Hyper(key=f"{name}[{i}]", param=name, index=i, label=label, help=_HELP[leaf],
                             value=float(v), lo=lo, hi=hi))
    return out


def set_hyperparameter(kernel, param_name: str, index: int, value: float) -> None:
    for name, param, constraint in kernel.named_parameters_and_constraints():
        if name == param_name:
            with torch.no_grad():
                current = constraint.transform(param.detach()).reshape(-1).clone()
                current[index] = float(value)
                param.copy_(constraint.inverse_transform(current).reshape(param.shape))
            return
    raise KeyError(param_name)


def covariance(kernel, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        K = kernel(torch.as_tensor(X, dtype=DTYPE)).to_dense()
    return K.cpu().numpy()


def prior_samples(kernel, X: np.ndarray, z: np.ndarray, jitter: float = 1e-6) -> np.ndarray:
    """Draw prior function samples L @ z, using fixed normal draws ``z`` (n x s).

    Reusing the same ``z`` while a slider moves makes the curves morph smoothly
    instead of jumping, like the Distill article.
    """
    K = covariance(kernel, X)
    K = 0.5 * (K + K.T) + jitter * max(1.0, float(np.mean(np.diag(K)))) * np.eye(len(K))
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(K)
        L = V * np.sqrt(np.clip(w, 0, None))
    return L @ z
