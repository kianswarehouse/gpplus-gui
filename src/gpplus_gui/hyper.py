"""Initializations, priors and constraints of the GP hyperparameters (GP setup, "Inits, priors & constraints").

GP+ starts every restart from ``DefaultParameterInitializer``: each hyperparameter kind
(lengthscales, output scale, noise, mean constant, MVMF latent maps) has a distribution,
and the restarts are spread over it with one scrambled Sobol sequence. This module

* reads those defaults from the installed GP+ (with a copy as fallback),
* keeps the user's changes as ``HyperSpec.init`` (the ``parameter_configs`` GP+ accepts),
* describes optional priors (``HyperSpec.priors``), registered on the model in the
  exported script so that the marginal likelihood adds their log density to the loss,
* keeps the user's constraints (``HyperSpec.constraints``): the bounds each hyperparameter is
  kept in while training, read from GP+'s own defaults and replaced on the model by
  ``add_constraints`` (which the exported script carries as well),
* computes the actual starting values of every restart, for the plots,
* saves named presets in ``~/.gpplus_gui/hyper_presets.json``.

Values are on GP+'s scale: lengthscale, output scale and noise are log10 numbers (what GP+
prints and what the Training tab plots); the mean constant is in scaled-y units.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .paths import CONFIG_DIR
from typing import Optional

PRESETS_PATH = CONFIG_DIR / "hyper_presets.json"

# kind (GP+'s parameter type) -> how the GUI shows it
KINDS: dict[str, dict] = {
    "raw_lengthscale": {"label": "Lengthscales ω (log10)", "short": "lengthscale",
                        "help": "GP+ multiplies each input by 10^(ω/2), so larger ω means a wigglier function "
                                "along that input. One per input with ARD.",
                        "bounds": (-5.0, 3.0), "prior": True},
    "raw_period": {"label": "Periods ρ (log10)", "short": "period",
                   "help": "The pattern of a periodic or cosine kernel repeats every 10^ρ units of the scaled input.",
                   "bounds": (-3.0, 2.0), "prior": True},
    "raw_alpha": {"label": "Rational quadratic shape α (log10)", "short": "alpha",
                  "help": "Mixture shape of the rational quadratic kernel; large α behaves like the Gaussian kernel.",
                  "bounds": (-2.0, 3.0), "prior": True},
    "raw_variance": {"label": "Slope variances v (log10)", "short": "variance",
                     "help": "How steep a linear or polynomial kernel lets the function be along each input.",
                     "bounds": (-5.0, 3.0), "prior": True},
    "raw_offset": {"label": "Offset c (log10)", "short": "offset",
                   "help": "Constant added inside a linear or polynomial kernel (variance of the intercept).",
                   "bounds": (-6.0, 2.0), "prior": True},
    "raw_level": {"label": "Constant kernel value (log10)", "short": "level",
                  "help": "Covariance of a random constant shift of the whole function.",
                  "bounds": (-6.0, 3.0), "prior": True},
    "raw_outputscale": {"label": "Output scale σ² (log10)", "short": "outputscale",
                        "help": "Vertical size of the function: k is multiplied by 10^σ².",
                        "bounds": (-5.0, 4.0), "prior": True},
    "raw_noise": {"label": "Noise variance (log10)", "short": "noise",
                  "help": "Variance of the Gaussian noise on y (scaled units), as log10.",
                  "bounds": (-7.0, 3.0), "prior": True},
    "constant": {"label": "Mean constant", "short": "constant",
                 "help": "The constant mean function's value, in scaled-y units.",
                 "bounds": None, "prior": True},
    "projection_matrix": {"label": "Latent maps (MVMF encoders)", "short": "latent map",
                          "help": "Matrices that place each category / source level in the latent space.",
                          "bounds": None, "prior": False},
}

# What GP+ 0.1 uses (gpplus.training.parameter_init_utils.get_initialization_config).
FALLBACK_DEFAULTS: dict[str, dict] = {
    "raw_lengthscale": {"method": "normal", "mean": -2.0, "std": 2.0},
    "raw_period": {"method": "uniform", "lower": -1.5, "upper": 0.5},
    "raw_alpha": {"method": "uniform", "lower": -1.0, "upper": 1.0},
    "raw_variance": {"method": "normal", "mean": -1.0, "std": 1.0},
    "raw_offset": {"method": "normal", "mean": -2.0, "std": 1.0},
    "raw_level": {"method": "normal", "mean": -2.0, "std": 1.0},
    "raw_outputscale": {"method": "normal", "mean": -2.0, "std": 0.5},
    "raw_noise": {"method": "uniform", "lower": -7.0, "upper": -1.0},
    "constant": {"method": "normal", "mean": 0.0, "std": 1.0},
    "projection_matrix": {"method": "orthogonal_matrix", "gain": 0.1},
}

# method -> (label, [(parameter, label, default)])
INIT_METHODS: dict[str, tuple[str, list[tuple[str, str, float]]]] = {
    "normal": ("Normal", [("mean", "Mean", 0.0), ("std", "Std", 1.0)]),
    "uniform": ("Uniform", [("lower", "Lower", -1.0), ("upper", "Upper", 1.0)]),
    "constant": ("Fixed value", [("value", "Value", 0.0)]),
    "orthogonal_matrix": ("Orthogonal", [("gain", "Gain", 0.1)]),
    "normal_matrix": ("Normal (matrix)", [("mean", "Mean", 0.0), ("std", "Std", 0.1)]),
    "uniform_matrix": ("Uniform (matrix)", [("lower", "Lower", -0.1), ("upper", "Upper", 0.1)]),
}
SCALAR_METHODS = ("normal", "uniform", "constant")
MATRIX_METHODS = ("orthogonal_matrix", "normal_matrix", "uniform_matrix")

# prior kind -> (label, [(parameter, label, default)])
PRIORS: dict[str, tuple[str, list[tuple[str, str, float]]]] = {
    "none": ("None", []),
    "normal": ("Normal", [("loc", "Mean", 0.0), ("scale", "Std", 1.0)]),
    "horseshoe": ("Half-horseshoe", [("scale", "Scale", 0.01), ("lb", "Lower bound", 1e-6)]),
    # on the value itself (10 ** GP+'s log10 number), so only for the log10-stored kinds
    "lognormal": ("LogNormal (on the value)", [("loc", "μ of ln", 0.0), ("scale", "σ of ln", 1.0)]),
    "gamma": ("Gamma (on the value)", [("concentration", "Shape", 2.0), ("rate", "Rate", 1.0)]),
    "halfcauchy": ("HalfCauchy (on the value)", [("scale", "Scale", 1.0)]),
}
# Priors on the hyperparameter's value rather than on its log10. Positive values only, so not for the
# mean constant. A uniform prior is left out on purpose: it is a constraint (Interval bounds) plus a constant,
# and its log density is -inf outside, which stops L-BFGS; use the constraint instead.
VALUE_PRIORS = ("lognormal", "gamma", "halfcauchy")
PRIOR_HELP = {
    "none": "No prior: the hyperparameter is fit by the likelihood alone.",
    "normal": "Normal on GP+'s log10 number (the mean constant: on its value).",
    "horseshoe": "GP+'s half-horseshoe on ln(noise): pushes the noise towards zero. Noise only.",
    "lognormal": "LogNormal on the value: ln(value) ~ Normal(μ, σ). Same family as a Normal on log10, with "
                 "μ = ln(10) × mean of log10.",
    "gamma": "Gamma(shape, rate) on the value: mean shape/rate. Shape > 1 keeps the value away from 0.",
    "halfcauchy": "HalfCauchy(scale) on the value: heavy tail, most mass below the scale. A weakly informative "
                  "choice for scales and noise.",
}


def prior_kinds_for(kind: str) -> list[str]:
    """Prior kinds the editor offers for one hyperparameter kind."""
    out = [k for k in PRIORS if k != "horseshoe" or kind == "raw_noise"]
    return [k for k in out if k not in VALUE_PRIORS or kind != "constant"]


# ---------------------------------------------------------------------------- defaults
_DEFAULTS: Optional[dict[str, dict]] = None


def gpplus_defaults() -> dict[str, dict]:
    """GP+'s own initializer settings per kind, read from the installed GP+ when possible."""
    global _DEFAULTS
    if _DEFAULTS is not None:
        return copy.deepcopy(_DEFAULTS)
    out = copy.deepcopy(FALLBACK_DEFAULTS)
    try:
        import torch
        from gpplus.training.parameter_init_utils import get_initialization_config

        probes = {"raw_lengthscale": ("k.raw_lengthscale", torch.zeros(1, 2)),
                  "raw_period": ("k.raw_period", torch.zeros(1, 2)),
                  "raw_alpha": ("k.raw_alpha", torch.zeros(1, 1)),
                  "raw_variance": ("k.raw_variance", torch.zeros(1, 2)),
                  "raw_offset": ("k.raw_offset", torch.zeros(1, 1)),
                  "raw_level": ("k.raw_level", torch.zeros(1, 1)),
                  "raw_outputscale": ("k.raw_outputscale", torch.zeros(())),
                  "raw_noise": ("likelihood.noise_covar.raw_noise", torch.zeros(1)),
                  "constant": ("mean_module.raw_constant", torch.zeros(())),
                  "projection_matrix": ("enc.projection_matrix", torch.zeros(2, 3))}
        for kind, (name, t) in probes.items():
            cfg = dict(get_initialization_config(name, t))
            cfg.pop("description", None)
            cfg.pop("space", None)
            if cfg.pop("missing_default", False):
                continue  # older GP+ without this kind: keep the copy above
            if cfg.get("method"):
                out[kind] = cfg
    except Exception:  # noqa: BLE001  (no torch / older GP+: keep the copy above)
        pass
    _DEFAULTS = out
    return copy.deepcopy(out)


LOG10_KINDS = ("raw_lengthscale", "raw_period", "raw_alpha", "raw_variance", "raw_offset", "raw_level",
               "raw_outputscale", "raw_noise")


def gpplus_configs(hyper) -> dict:
    """``hyper.init`` as GP+'s ``parameter_configs``. The GUI's numbers are log10 values, so the
    hyperparameter entries say ``"units": "log10"``: GP+ then draws them in log10 units and maps them
    with 10**v for a kernel stored in linear space (older GP+ ignores the key)."""
    out = copy.deepcopy(hyper.init)
    for kind, cfg in out.items():
        if kind in LOG10_KINDS:
            cfg["units"] = "log10"
    return out


def init_for(hyper, kind: str) -> dict:
    """The initializer setting used for one kind: the user's, else GP+'s."""
    if kind in hyper.init:
        return dict(hyper.init[kind])
    return gpplus_defaults()[kind]


def prior_for(hyper, kind: str) -> dict:
    return dict(hyper.priors.get(kind) or {"kind": "none"})


def set_init(hyper, kind: str, cfg: dict) -> None:
    """Store a setting; one equal to GP+'s default is dropped, so ``hyper.init`` only holds changes."""
    cfg = {k: (float(v) if k != "method" else v) for k, v in cfg.items()}
    if _same(cfg, gpplus_defaults()[kind]):
        hyper.init.pop(kind, None)
    else:
        hyper.init[kind] = cfg


def set_prior(hyper, kind: str, prior: dict) -> None:
    if prior.get("kind", "none") == "none":
        hyper.priors.pop(kind, None)
    else:
        hyper.priors[kind] = {k: (float(v) if k != "kind" else v) for k, v in prior.items()}


def init_with_method(kind: str, method: str, old: Optional[dict] = None) -> dict:
    """A setting for ``method``, keeping the parameters ``old`` already had where the names match."""
    old = old or {}
    default = gpplus_defaults()[kind]
    cfg = {"method": method}
    for p, _, d in INIT_METHODS[method][1]:
        cfg[p] = old.get(p, default.get(p, d) if default.get("method") == method else d)
    return cfg


def prior_with_kind(kind: str, prior_kind: str, old: Optional[dict] = None) -> dict:
    old = old or {}
    cfg = {"kind": prior_kind}
    for p, _, d in PRIORS[prior_kind][1]:
        cfg[p] = old.get(p, d)
    if prior_kind == "normal" and "loc" not in old:  # centre a new prior on the initializer's middle
        mid, spread = init_centre(gpplus_defaults()[kind])
        cfg["loc"], cfg["scale"] = round(mid, 3), round(max(spread, 0.1), 3)
    return cfg


def _same(a: dict, b: dict) -> bool:
    if a.get("method") != b.get("method"):
        return False
    keys = {k for k in set(a) | set(b) if k not in ("method", "description")}
    return all(math.isclose(float(a.get(k, math.nan)), float(b.get(k, math.nan)), rel_tol=1e-9, abs_tol=1e-12)
               for k in keys)


def init_centre(cfg: dict) -> tuple[float, float]:
    """Middle and spread of a scalar initializer (for centring plots and new priors)."""
    m = cfg.get("method")
    if m == "normal":
        return float(cfg["mean"]), float(cfg["std"])
    if m == "uniform":
        lo, hi = float(cfg["lower"]), float(cfg["upper"])
        return (lo + hi) / 2, (hi - lo) / math.sqrt(12)
    if m == "constant":
        return float(cfg["value"]), 0.0
    return 0.0, 1.0


def relevant_kinds(spec) -> list[str]:
    """The hyperparameter kinds the current model has."""
    from .kernel_expr import leaves, parse, Scale

    out = []
    k = spec.kernel
    kinds = set()
    if spec.continuous:
        try:
            kinds = {lf.kind for lf in leaves(parse(k.tokens()))}
        except Exception:  # noqa: BLE001
            kinds = {k.kind}
    from .kernel_expr import KIND_ROLES

    roles = {r for kd in kinds for r in KIND_ROLES.get(kd, ())}
    if spec.continuous and ("lengthscale" in roles or not kinds):
        out.append("raw_lengthscale")
    for role in ("period", "alpha", "variance", "offset", "level"):
        if role in roles:
            out.append(f"raw_{role}")
    scaled = bool(k.output_scale)
    if spec.continuous and k.custom:
        try:
            tree = parse(k.tokens())
            scaled = _has_scale(tree, Scale)
        except Exception:  # noqa: BLE001
            pass
    if scaled:
        out.append("raw_outputscale")
    out.append("raw_noise")
    if k.mean == "constant":
        out.append("constant")
    if spec.uses_mvmf:
        out.append("projection_matrix")
    return out


def _has_scale(node, scale_cls) -> bool:
    if isinstance(node, scale_cls):
        return True
    return any(_has_scale(c, scale_cls) for c in getattr(node, "children", ()) or
               ([node.child] if hasattr(node, "child") else []))


def problems(hyper, likelihood: str = "log") -> list[str]:
    out = []
    for kind, cfg in hyper.constraints.items():
        if kind in CONSTRAINED_KINDS:
            out += constraint_problems(kind, cfg, likelihood)
    for kind, cfg in hyper.init.items():
        name = KINDS.get(kind, {}).get("label", kind)
        if cfg.get("method") in ("uniform", "uniform_matrix") and not cfg["lower"] < cfg["upper"]:
            out.append(f"{name}: the uniform initializer needs lower < upper.")
        if cfg.get("method") in ("normal", "normal_matrix") and not cfg["std"] > 0:
            out.append(f"{name}: the initializer's std must be above 0.")
    for kind, p in hyper.priors.items():
        name = KINDS.get(kind, {}).get("label", kind)
        if p.get("kind") in ("normal", "horseshoe", "lognormal", "halfcauchy") and not p.get("scale", 0) > 0:
            out.append(f"{name}: the prior's scale must be above 0.")
        if p.get("kind") == "gamma" and not (p.get("concentration", 0) > 0 and p.get("rate", 0) > 0):
            out.append(f"{name}: the Gamma prior needs shape > 0 and rate > 0.")
        if p.get("kind") == "horseshoe" and kind != "raw_noise":
            out.append(f"{name}: the half-horseshoe prior is for the noise only.")
        if p.get("kind") in VALUE_PRIORS and kind == "constant":
            out.append(f"{name}: {PRIORS[p['kind']][0]} needs a positive value; use a Normal prior on the mean.")
    return out


# ---------------------------------------------------------------------------- constraints
# Bounds are on the GUI's scale (log10 for lengthscale / output scale / noise; the mean constant
# as is). On GP+'s own parameters they become ``gpplus.constraints.SoftClamp``: the identity
# inside the bounds with exponential tails of width ``margin`` at them, so GP+'s initializer,
# which writes the start value straight into the raw parameter, keeps meaning the same number.
# GPyTorch's own GaussianLikelihood keeps the noise variance (not its log10) behind a softplus
# constraint; there the log10 bounds become GPyTorch Positive / GreaterThan / Interval on the variance.
CONSTRAINT_TYPES: dict[str, tuple[str, tuple[str, ...]]] = {
    "none": ("None", ()),
    "greater_than": ("Greater than", ("lower",)),
    "less_than": ("Less than", ("upper",)),
    "interval": ("Interval", ("lower", "upper")),
}
CONSTRAINT_FIELDS = {"lower": "Lower", "upper": "Upper", "margin": "Soft margin"}
CONSTRAINED_KINDS = ("raw_lengthscale", "raw_outputscale", "raw_noise", "constant")
SOFT_MARGIN = 0.01  # SoftClamp's default margin in GP+

# What GP+ (GP_Public, Dec 2026) and GPyTorch 1.14 use, if they cannot be read. Other GP+ copies
# differ (gp-private: lengthscale [-6, 3], LogGaussianLikelihood noise [-7, -1]), hence the probes.
FALLBACK_CONSTRAINTS: dict[str, dict] = {
    "raw_lengthscale": {"type": "interval", "lower": -5.0, "upper": 3.0, "margin": 0.01},
    "raw_outputscale": {"type": "interval", "lower": -5.0, "upper": 4.0, "margin": 0.01},
    "raw_noise": {"type": "interval", "lower": -7.0, "upper": 3.0, "margin": 0.01},  # LogGaussianLikelihood
    "raw_noise@gaussian": {"type": "greater_than", "lower": -4.0},  # GPyTorch GaussianLikelihood: noise > 1e-4
    "constant": {"type": "none"},  # ConstantMean has no constraint
}
_CDEFAULTS: Optional[dict[str, dict]] = None


def describe_constraint(c, variance_scale: bool = False) -> dict:
    """A constraint object as the GUI's settings dict (bounds on the GUI's scale)."""
    if c is None:
        return {"type": "none"}
    lo = float(getattr(c, "lower_bound", -math.inf))
    hi = float(getattr(c, "upper_bound", math.inf))
    if variance_scale:  # bounds on the variance -> on its log10
        lo = math.log10(lo) if lo > 0 else -math.inf
        hi = math.log10(hi) if math.isfinite(hi) and hi > 0 else math.inf
    out: dict = {"type": _type_of(lo, hi)}
    if math.isfinite(lo):
        out["lower"] = float(f"{lo:.6g}")
    if math.isfinite(hi):
        out["upper"] = float(f"{hi:.6g}")
    if not variance_scale and hasattr(c, "margin"):
        out["margin"] = float(f"{float(c.margin):.6g}")
    return out


def _type_of(lo: float, hi: float) -> str:
    if math.isfinite(lo) and math.isfinite(hi):
        return "interval"
    if math.isfinite(lo):
        return "greater_than"
    if math.isfinite(hi):
        return "less_than"
    return "none"


def gpplus_constraint_defaults() -> dict[str, dict]:
    """GP+'s (and GPyTorch's) default constraint per kind, read from the installed packages.

    ``raw_noise`` is GP+'s LogGaussianLikelihood; ``raw_noise@gaussian`` is GPyTorch's GaussianLikelihood.
    """
    global _CDEFAULTS
    if _CDEFAULTS is not None:
        return copy.deepcopy(_CDEFAULTS)
    out = copy.deepcopy(FALLBACK_CONSTRAINTS)
    probes = {
        "raw_lengthscale": lambda gp, gt: (gp.kernels.GaussianKernel(ard_num_dims=2).raw_lengthscale_constraint, False),
        "raw_outputscale": lambda gp, gt: (gp.kernels.LogScaleKernel(gp.kernels.GaussianKernel())
                                           .raw_outputscale_constraint, False),
        "raw_noise": lambda gp, gt: (gp.likelihoods.LogGaussianLikelihood().noise_covar.raw_noise_constraint, False),
        "raw_noise@gaussian": lambda gp, gt: (gt.likelihoods.GaussianLikelihood().noise_covar.raw_noise_constraint,
                                              True),
        "constant": lambda gp, gt: (getattr(gt.means.ConstantMean(), "raw_constant_constraint", None), False),
    }
    try:
        import gpytorch
        import gpplus.kernels
        import gpplus.likelihoods

        for kind, probe in probes.items():
            try:
                c, var = probe(gpplus, gpytorch)
                out[kind] = describe_constraint(c, variance_scale=var)
            except Exception:  # noqa: BLE001  (one class missing: keep its copy)
                pass
    except Exception:  # noqa: BLE001  (no GP+ / torch: keep the copies above)
        pass
    _CDEFAULTS = out
    return copy.deepcopy(out)


def variance_scale(kind: str, likelihood: str = "log") -> bool:
    """Whether the kind's constraint acts on a variance (GPyTorch's noise) rather than on a log10 value."""
    return kind == "raw_noise" and likelihood == "gaussian"


def default_constraint(kind: str, likelihood: str = "log") -> dict:
    d = gpplus_constraint_defaults()
    return dict(d["raw_noise@gaussian"] if variance_scale(kind, likelihood) else d.get(kind, {"type": "none"}))


def constraint_for(hyper, kind: str, likelihood: str = "log") -> dict:
    """The constraint used for one kind: the user's, else the default."""
    if kind in hyper.constraints:
        return dict(hyper.constraints[kind])
    return default_constraint(kind, likelihood)


def clean_constraint(cfg: dict, likelihood: str = "log", kind: str = "") -> dict:
    """Keep only the fields the type uses (a margin on GP+'s log10 scale only)."""
    t = cfg.get("type", "none")
    out: dict = {"type": t}
    for f in CONSTRAINT_TYPES[t][1]:
        if cfg.get(f) is not None:
            out[f] = float(cfg[f])
    if t != "none" and not variance_scale(kind, likelihood):
        out["margin"] = float(cfg.get("margin", SOFT_MARGIN) if cfg.get("margin") is not None else SOFT_MARGIN)
    return out


def set_constraint(hyper, kind: str, cfg: dict, likelihood: str = "log") -> None:
    """Store a constraint; one equal to the default is dropped, so ``hyper.constraints`` only holds changes."""
    cfg = clean_constraint(cfg, likelihood, kind)
    if same_constraint(cfg, default_constraint(kind, likelihood)):
        hyper.constraints.pop(kind, None)
    else:
        hyper.constraints[kind] = cfg


def constraint_with_type(kind: str, ctype: str, old: Optional[dict] = None, likelihood: str = "log") -> dict:
    """A constraint of type ``ctype``, keeping the bounds ``old`` (else the default) already had."""
    old = old or {}
    default = default_constraint(kind, likelihood)
    fallback = {"lower": -3.0, "upper": 3.0}
    if KINDS[kind]["bounds"]:
        fallback = {"lower": KINDS[kind]["bounds"][0], "upper": KINDS[kind]["bounds"][1]}
    cfg = {"type": ctype, "margin": old.get("margin", default.get("margin", SOFT_MARGIN))}
    for f in CONSTRAINT_TYPES[ctype][1]:
        cfg[f] = old.get(f, default.get(f, fallback[f]))
    return clean_constraint(cfg, likelihood, kind)


def same_constraint(a: dict, b: dict) -> bool:
    if a.get("type", "none") != b.get("type", "none"):
        return False
    keys = set(CONSTRAINT_TYPES[a.get("type", "none")][1])
    if a.get("type", "none") != "none" and ("margin" in a or "margin" in b):
        keys.add("margin")
    return all(math.isclose(float(a.get(k, SOFT_MARGIN if k == "margin" else math.nan)),
                            float(b.get(k, SOFT_MARGIN if k == "margin" else math.nan)), rel_tol=1e-9, abs_tol=1e-12)
               for k in keys)


def constraint_bounds(cfg: dict) -> tuple[float, float]:
    """(lower, upper) on the GUI's scale, with -inf / inf where the type has no bound."""
    t = cfg.get("type", "none")
    lo = float(cfg["lower"]) if t in ("greater_than", "interval") and cfg.get("lower") is not None else -math.inf
    hi = float(cfg["upper"]) if t in ("less_than", "interval") and cfg.get("upper") is not None else math.inf
    return lo, hi


def constraint_text(cfg: dict) -> str:
    lo, hi = constraint_bounds(cfg)
    if not math.isfinite(lo) and not math.isfinite(hi):
        return "none"
    return f"[{lo:g}, {hi:g}]".replace("inf", "∞")


def constraint_problems(kind: str, cfg: dict, likelihood: str = "log") -> list[str]:
    """What would make building the constraint fail (these block training)."""
    name = KINDS.get(kind, {}).get("label", kind)
    t = cfg.get("type", "none")
    if t not in CONSTRAINT_TYPES:
        return [f"{name}: unknown constraint type {t!r}."]
    vals = [cfg.get(f) for f in CONSTRAINT_TYPES[t][1]]
    if any(v is None or not math.isfinite(float(v)) for v in vals):
        return [f"{name}: the constraint's bounds must be numbers."]
    lo, hi = constraint_bounds(cfg)
    if t == "interval" and not lo < hi:
        return [f"{name}: the constraint needs lower < upper."]
    if t != "none" and not variance_scale(kind, likelihood):
        m = float(cfg.get("margin", SOFT_MARGIN))
        if not m > 0:
            return [f"{name}: the constraint's soft margin must be above 0."]
        if t == "interval" and not m < (hi - lo) / 2:
            return [f"{name}: the soft margin must be less than half of upper - lower ({(hi - lo) / 2:g})."]
    if variance_scale(kind, likelihood) and max(v for v in (lo, hi, -math.inf) if math.isfinite(v)) > 300:
        return [f"{name}: log10 bounds above 300 overflow the variance."]
    return []


def constraint_warnings(hyper, kind: str, likelihood: str = "log") -> list[str]:
    """Things that still train but are probably not meant (shown next to the setting)."""
    cfg = constraint_for(hyper, kind, likelihood)
    if constraint_problems(kind, cfg, likelihood):
        return []
    lo, hi = constraint_bounds(cfg)
    out = []
    init = init_for(hyper, kind) if kind in KINDS and kind != "projection_matrix" else {}
    if init and not variance_scale(kind, likelihood):  # GPyTorch's noise: GP+ writes the raw value (not log10)
        m = init.get("method")
        if m == "uniform":
            a, b = float(init["lower"]), float(init["upper"])
            if b < lo or a > hi:
                out.append("The initializer starts every restart outside the constraint: the starts are "
                           "squeezed onto the bound.")
            elif a < lo or b > hi:
                out.append("Part of the initializer's range lies outside the constraint: those starts are "
                           "squeezed onto the bound.")
        elif m in ("normal", "constant"):
            c = float(init["mean"] if m == "normal" else init["value"])
            if c < lo or c > hi:
                out.append("The initializer's centre lies outside the constraint: most starts are squeezed "
                           "onto the bound." if m == "normal" else
                           "The fixed start lies outside the constraint: it is squeezed onto the bound.")
    prior = prior_for(hyper, kind)
    if prior.get("kind") == "normal":
        mu, sd = float(prior["loc"]), float(prior["scale"])
        if mu < lo or mu > hi:
            out.append("The prior's mean lies outside the constraint, so the prior pushes the value onto the bound.")
        elif mu - 3 * sd > hi or mu + 3 * sd < lo:
            out.append("The prior puts almost no mass inside the constraint.")
    if prior.get("kind") == "horseshoe" and math.isfinite(lo) and lo > math.log10(max(float(prior["scale"]), 1e-300)):
        out.append("The half-horseshoe prior favours noise below the constraint's lower bound.")
    return out


def add_constraints(model, constraints):
    """Put the constraints chosen in GP+ GUI on every matching hyperparameter of the model.

    ``constraints``: kind -> {"type": "none" | "greater_than" | "less_than" | "interval",
    "lower", "upper", "margin"}. Bounds are on GP+'s log10 values (lengthscale, output scale,
    noise) and on the mean constant itself. On GP+'s parameters they become a SoftClamp
    (identity inside the bounds, so GP+'s initializer keeps its meaning); on GPyTorch's own
    noise variance they become Positive / GreaterThan / Interval on 10 ** bound.
    """
    import math

    import gpytorch
    import torch
    from gpplus.constraints import SoftClamp

    def bounds(c):
        lo = c["lower"] if c["type"] in ("greater_than", "interval") else -math.inf
        hi = c["upper"] if c["type"] in ("less_than", "interval") else math.inf
        return float(lo), float(hi)

    def on_log10(c):
        lo, hi = bounds(c)
        return SoftClamp(lo, hi, margin=float(c.get("margin", 0.01)))

    def on_variance(c):
        lo, hi = bounds(c)
        if math.isinf(hi):
            return gpytorch.constraints.Positive() if math.isinf(lo) else gpytorch.constraints.GreaterThan(10 ** lo)
        return gpytorch.constraints.Interval(0.0 if math.isinf(lo) else 10 ** lo, 10 ** hi)

    for _, m in list(model.named_modules()):
        own = dict(m.named_parameters(recurse=False))
        for kind, c in constraints.items():
            pname = "raw_constant" if kind == "constant" else kind
            if pname not in own:
                continue
            p = own[pname]
            on_var = ((kind == "raw_noise" and type(m).__name__ != "LogScaleHomoskedasticNoise")
                      or (kind == "raw_outputscale" and type(m).__name__ != "LogScaleKernel"))
            new = (on_variance(c) if on_var else on_log10(c)).to(dtype=p.dtype, device=p.device)
            old = getattr(m, f"{pname}_constraint", None)
            with torch.no_grad():  # keep the current value, moved inside the new bounds if needed
                value = old.transform(p) if old is not None else p.clone()
                lb, ub = new.lower_bound.to(value), new.upper_bound.to(value)
                pad = torch.where(torch.isfinite(ub - lb), (ub - lb) * 1e-3, torch.ones_like(lb) * 1e-3)
                value = torch.minimum(torch.maximum(value, lb + pad), ub - pad)
                m.register_constraint(pname, new)
                p.copy_(new.inverse_transform(value))
    return model


# ---------------------------------------------------------------------------- densities
def init_density(cfg: dict, xs: list[float]) -> Optional[list[float]]:
    m = cfg.get("method")
    if m == "normal":
        mu, sd = float(cfg["mean"]), float(cfg["std"])
        return [math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)) for x in xs]
    if m == "uniform":
        lo, hi = float(cfg["lower"]), float(cfg["upper"])
        return [1.0 / (hi - lo) if lo <= x <= hi else 0.0 for x in xs]
    return None


def prior_density(prior: dict, xs: list[float]) -> Optional[list[float]]:
    """Prior density over GP+'s log10 value (horseshoe: changed from ln to log10)."""
    k = prior.get("kind", "none")
    if k == "normal":
        mu, sd = float(prior["loc"]), float(prior["scale"])
        return [math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)) for x in xs]
    if k == "horseshoe":
        s, lb = float(prior["scale"]), float(prior["lb"])
        ln10 = math.log(10.0)
        ys = []
        for x in xs:
            z = x * ln10  # ln(noise)
            ys.append(math.log(1 + 3 * (s / (lb + math.exp(z))) ** 2) * math.exp(z) * ln10)  # unnormalized
        area = sum(ys) * ((xs[-1] - xs[0]) / max(len(xs) - 1, 1))
        return [y / area for y in ys] if area > 0 else ys
    if k in VALUE_PRIORS:  # density of the value, moved to the log10 axis: p(10^x) * 10^x * ln 10
        ln10, out = math.log(10.0), []
        for x in xs:
            v = 10.0 ** x
            if k == "lognormal":
                mu, sd = float(prior["loc"]), float(prior["scale"])
                out.append(math.exp(-0.5 * ((x * ln10 - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)) * ln10)
            elif k == "gamma":
                a, b = float(prior["concentration"]), float(prior["rate"])
                logp = a * math.log(b) + (a - 1) * math.log(v) - b * v - math.lgamma(a)
                out.append(math.exp(logp + math.log(v)) * ln10 if logp > -700 else 0.0)
            else:  # halfcauchy
                sc = float(prior["scale"])
                out.append(2.0 / (math.pi * sc * (1 + (v / sc) ** 2)) * v * ln10)
        return out
    return None


def prior_span(prior: dict) -> Optional[tuple[float, float]]:
    """Where most of a prior's mass is, on the log10 axis (for the plots' x range)."""
    k = prior.get("kind")
    ln10 = math.log(10.0)
    if k == "normal":
        return prior["loc"] - 3.5 * prior["scale"], prior["loc"] + 3.5 * prior["scale"]
    if k == "horseshoe":
        return math.log10(max(prior["lb"], 1e-12)), math.log10(max(prior["scale"], 1e-12)) + 2
    if k == "lognormal":
        return (prior["loc"] - 3.5 * prior["scale"]) / ln10, (prior["loc"] + 3.5 * prior["scale"]) / ln10
    if k == "gamma" and prior.get("rate", 0) > 0 and prior.get("concentration", 0) > 0:
        m = math.log10(prior["concentration"] / prior["rate"])
        return m - 2.0, m + 1.0
    if k == "halfcauchy" and prior.get("scale", 0) > 0:
        m = math.log10(prior["scale"])
        return m - 3.0, m + 2.0
    return None


def plot_range(kind: str, cfg: dict, prior: dict) -> tuple[float, float]:
    lo, hi = math.inf, -math.inf
    mid, sd = init_centre(cfg)
    if cfg.get("method") == "uniform":
        lo, hi = float(cfg["lower"]), float(cfg["upper"])
    else:
        lo, hi = mid - 3.5 * max(sd, 0.2), mid + 3.5 * max(sd, 0.2)
    span = prior_span(prior)
    if span is not None:
        lo, hi = min(lo, span[0]), max(hi, span[1])
    bounds = KINDS[kind]["bounds"]
    if bounds:
        lo, hi = max(lo, bounds[0] - 0.5), min(hi, bounds[1] + 0.5)
    pad = 0.05 * (hi - lo or 1.0)
    return lo - pad, hi + pad


# ---------------------------------------------------------------------------- starting values
def starting_values(model, hyper, num_inits: int, seed: Optional[int]) -> dict[str, list[list[float]]]:
    """Every restart's starting value per kind, as GP+'s initializer sets them.

    Returns kind -> one list per restart (all values of that kind, e.g. one per ARD input),
    on GP+'s scale (log10 for lengthscale / output scale / noise).
    """
    import torch
    from gpplus.training.parameter_init_utils import get_parameter_type
    from gpplus.training.parameter_initializer import DefaultParameterInitializer

    model = copy.deepcopy(model)
    init = DefaultParameterInitializer(num_inits=int(num_inits), seed=seed, parameter_configs=gpplus_configs(hyper))
    init.setup(model)
    out: dict[str, list[list[float]]] = {}
    for run in range(int(num_inits)):
        init.initialize(model, run)
        per: dict[str, list[float]] = {}
        with torch.no_grad():
            for name, mod in model.named_modules():
                for pname, p in mod.named_parameters(recurse=False):
                    kind = get_parameter_type(f"{name}.{pname}", p)
                    if kind not in KINDS or kind == "projection_matrix":
                        continue
                    per.setdefault(kind, []).extend(_shown_value(mod, pname, kind, p))
        for kind, vals in per.items():
            out.setdefault(kind, []).append(vals)
    return out


def _shown_value(mod, pname: str, kind: str, p) -> list[float]:
    """The value on GP+'s scale: through the constraint, and as log10 for GPyTorch's own noise / scale."""
    import torch

    c = getattr(mod, f"{pname}_constraint", None)
    v = c.transform(p) if c is not None else p
    space = getattr(mod, "param_space", None)
    if callable(space) and kind in LOG10_KINDS and space(kind[4:]) == "linear":
        return [float(x) for x in torch.log10(v.clamp_min(1e-300)).detach().reshape(-1)]
    if kind == "raw_noise" and type(mod).__name__ != "LogScaleHomoskedasticNoise":
        v = torch.log10(v)
    if kind == "raw_outputscale" and type(mod).__name__ != "LogScaleKernel":
        v = torch.log10(v)
    return [float(x) for x in v.detach().reshape(-1)]


# ---------------------------------------------------------------------------- presets
def load_presets(path: Path = PRESETS_PATH) -> dict[str, dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return {str(k): {"init": dict(v.get("init", {})), "priors": dict(v.get("priors", {})),
                         "constraints": dict(v.get("constraints", {}))}
                for k, v in data.items() if isinstance(v, dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def save_preset(name: str, hyper, path: Path = PRESETS_PATH) -> None:
    presets = load_presets(path)
    presets[name] = {"init": copy.deepcopy(hyper.init), "priors": copy.deepcopy(hyper.priors),
                     "constraints": copy.deepcopy(hyper.constraints)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(presets, indent=2), encoding="utf-8")


def delete_preset(name: str, path: Path = PRESETS_PATH) -> None:
    presets = load_presets(path)
    if presets.pop(name, None) is not None:
        path.write_text(json.dumps(presets, indent=2), encoding="utf-8")


def apply_preset(hyper, preset: Optional[dict]) -> None:
    """Load a preset into ``hyper`` (None: GP+'s defaults, no priors, default constraints)."""
    hyper.init = copy.deepcopy((preset or {}).get("init", {}))
    hyper.priors = copy.deepcopy((preset or {}).get("priors", {}))
    hyper.constraints = copy.deepcopy((preset or {}).get("constraints", {}))


# ---------------------------------------------------------------------------- code
PRIOR_HELPER = '''
def add_priors(model, priors):
    """Register the priors chosen in GP+ GUI on every matching hyperparameter.

    The priors are on GP+'s log10 values (noise: log10 of the noise variance) and on the mean
    constant itself. ExactMarginalLogLikelihood adds their log density to the training loss.
    """
    from gpytorch.priors import GammaPrior, HalfCauchyPrior, LogNormalPrior, NormalPrior

    def make(p):
        if p["kind"] == "horseshoe":
            from gpplus.priors.horseshoe import LogHalfHorseshoePrior

            return LogHalfHorseshoePrior(p["scale"], p["lb"])
        if p["kind"] == "lognormal":
            return LogNormalPrior(p["loc"], p["scale"])
        if p["kind"] == "gamma":
            return GammaPrior(p["concentration"], p["rate"])
        if p["kind"] == "halfcauchy":
            return HalfCauchyPrior(p["scale"])
        return NormalPrior(p["loc"], p["scale"])

    def register(m, name, p, get, put):
        """get / put work on GP+'s log10 number; LogNormal, Gamma and HalfCauchy are on the value 10 ** it."""
        if p["kind"] in ("lognormal", "gamma", "halfcauchy"):
            m.register_prior(name, make(p), lambda m, g=get: 10 ** g(m), lambda m, v, s=put: s(m, torch.log10(v)))
        else:
            m.register_prior(name, make(p), get, put)

    def log10_of(v, gpplus_log10):
        return v if gpplus_log10 else torch.log10(v)

    def is_log10(m, role):  # GP+ kernels can store a hyperparameter in log10 (default) or linear space
        space = getattr(m, "param_space", None)
        return not callable(space) or space(role) == "log10"

    for _, m in list(model.named_modules()):
        own = dict(m.named_parameters(recurse=False))
        if "raw_lengthscale" in own and "raw_lengthscale" in priors:
            lg = is_log10(m, "lengthscale")
            register(m, "lengthscale_prior_gui", priors["raw_lengthscale"],
                             lambda m, lg=lg: log10_of(m.lengthscale, lg),
                             lambda m, v, lg=lg: m._set_lengthscale(v if lg else 10 ** v))
        if "raw_period" in own and "raw_period" in priors:
            lg = is_log10(m, "period")
            register(m, "period_prior_gui", priors["raw_period"],
                             lambda m, lg=lg: log10_of(m.period, lg),
                             lambda m, v, lg=lg: setattr(m, "period", v if lg else 10 ** v))
        for role in ("alpha", "variance", "offset", "level"):  # GP+ kernels with these hyperparameters
            if f"raw_{role}" in own and f"raw_{role}" in priors:
                lg = is_log10(m, role)
                register(m, f"{role}_prior_gui", priors[f"raw_{role}"],
                                 lambda m, r=role, lg=lg: log10_of(m.hyperparameter(r), lg),
                                 lambda m, v, r=role, lg=lg: m.initialize(**{f"raw_{r}": getattr(
                                     m, f"raw_{r}_constraint").inverse_transform(torch.as_tensor(v if lg else 10 ** v))}))
        if "raw_outputscale" in own and "raw_outputscale" in priors:
            is_log = isinstance(m, gpplus.kernels.LogScaleKernel) and is_log10(m, "outputscale")
            register(m, "outputscale_prior_gui", priors["raw_outputscale"],
                             lambda m, is_log=is_log: log10_of(m.outputscale, is_log),
                             lambda m, v, is_log=is_log: m._set_outputscale(v if is_log else 10 ** v))
        if "raw_noise" in own and "raw_noise" in priors:
            p = priors["raw_noise"]
            if p["kind"] == "horseshoe":  # GP+'s horseshoe works on ln(noise)
                get = lambda m: torch.log(m.noise)  # noqa: E731
                put = lambda m, v: m._set_noise(torch.exp(v))  # noqa: E731
            else:
                get = lambda m: torch.log10(m.noise)  # noqa: E731
                put = lambda m, v: m._set_noise(10 ** v)  # noqa: E731
            if p["kind"] == "horseshoe":
                m.register_prior("noise_prior_gui", make(p), get, put)
            else:
                register(m, "noise_prior_gui", p, get, put)
        if "raw_constant" in own and "constant" in priors:
            register(m, "constant_prior_gui", priors["constant"],
                             lambda m: m.constant, lambda m, v: setattr(m, "constant", v))
    return model
'''


def literal(d: dict) -> str:
    """A short Python literal for a settings dict (floats without noise)."""
    def fmt(v):
        if isinstance(v, float):
            return repr(float(f"{v:.6g}"))
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k!r}: {fmt(x)}" for k, x in v.items()) + "}"
        return repr(v)

    return fmt(d)
