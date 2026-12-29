"""Per-variable transforms, written as small numpy functions.

Each ``t_<kind>(train, test, **params)`` fits on the training values only and returns
``(train_transformed, test_transformed, state)``. Output transforms also have an
``inv_<kind>(z, state)`` that maps predictions back to the original units.

The code exporter copies the source of the functions a model uses into the generated
script (``inspect.getsource``), so the script runs exactly this code. Keep every
function self-contained: only ``np`` and ``betainc`` from the module level.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc

# kind -> (label, parameters with (default, min, max, step), allowed for outputs)
TRANSFORMS: dict[str, dict] = {
    "none": {"label": "None", "params": {}, "output": True},
    "minmax": {"label": "Min-max to [-1, 1]", "params": {}, "output": True},
    "unit": {"label": "Min-max to [0, 1]", "params": {}, "output": True},
    "standardize": {"label": "Standardize (mean 0, std 1)", "params": {}, "output": True},
    "log": {"label": "Log, then standardize (for log-normal data)",
            "params": {"shift": (0.0, 0.0, 1.0, 0.01)}, "output": True},
    "yeo_johnson": {"label": "Power (Yeo-Johnson), then standardize",
                    "params": {"lam": (1.0, -2.0, 4.0, 0.05)}, "output": True},
    "beta": {"label": "Beta CDF warping to [-1, 1]",
             "params": {"a": (1.0, 0.1, 5.0, 0.05), "b": (1.0, 0.1, 5.0, 0.05)}, "output": False},
}

PARAM_HELP = {
    "shift": "log(x + shift). Needed when x has zeros or negatives; 0 is plain log.",
    "lam": "Power λ. 1 = no change, 0 = log-like, below 1 pulls in a long right tail, above 1 a long left tail.",
    "a": "Beta shape a. Below 1 stretches the low end of the range, above 1 compresses it.",
    "b": "Beta shape b. Below 1 stretches the high end of the range, above 1 compresses it.",
}


def t_none(train, test):
    return train.copy(), test.copy(), {}


def t_standardize(train, test):
    mean = train.mean()
    std = train.std()
    std = std if std > 0 else 1.0
    return (train - mean) / std, (test - mean) / std, {"mean": mean, "std": std}


def t_minmax(train, test):
    mid = (train.max() + train.min()) / 2
    half = (train.max() - train.min()) / 2
    half = half if half > 0 else 1.0
    return (train - mid) / half, (test - mid) / half, {"mid": mid, "half": half}


def t_unit(train, test):
    lo = train.min()
    width = train.max() - lo
    width = width if width > 0 else 1.0
    return (train - lo) / width, (test - lo) / width, {"lo": lo, "width": width}


def t_log(train, test, shift=0.0):
    if np.any(train + shift <= 0):
        raise ValueError("log needs x + shift > 0 for every training value; increase the shift.")
    log_train, log_test = np.log(train + shift), np.log(test + shift)
    mean, std = log_train.mean(), log_train.std()
    std = std if std > 0 else 1.0
    return (log_train - mean) / std, (log_test - mean) / std, {"shift": shift, "mean": mean, "std": std}


def t_yeo_johnson(train, test, lam=1.0):
    def yj(x):
        out = np.empty_like(x, dtype=float)
        pos = x >= 0
        out[pos] = np.log1p(x[pos]) if abs(lam) < 1e-8 else ((x[pos] + 1) ** lam - 1) / lam
        out[~pos] = -np.log1p(-x[~pos]) if abs(lam - 2) < 1e-8 else -((1 - x[~pos]) ** (2 - lam) - 1) / (2 - lam)
        return out

    m0, s0 = train.mean(), train.std()  # standardize first so λ acts on a common scale
    s0 = s0 if s0 > 0 else 1.0
    p_train, p_test = yj((train - m0) / s0), yj((test - m0) / s0)
    m1, s1 = p_train.mean(), p_train.std()
    s1 = s1 if s1 > 0 else 1.0
    return (p_train - m1) / s1, (p_test - m1) / s1, {"lam": lam, "m0": m0, "s0": s0, "m1": m1, "s1": s1}


def t_beta(train, test, a=1.0, b=1.0):
    lo, width = train.min(), train.max() - train.min()
    width = width if width > 0 else 1.0
    margin = 0.01  # keeps the edges of the training range away from 0 and 1

    def warp(x):
        u = np.clip((x - lo) / width * (1 - 2 * margin) + margin, 1e-9, 1 - 1e-9)
        return 2 * betainc(a, b, u) - 1

    return warp(train), warp(test), {"a": a, "b": b, "lo": lo, "width": width}


def inv_none(z, state):
    return z


def inv_standardize(z, state):
    return z * state["std"] + state["mean"]


def inv_minmax(z, state):
    return z * state["half"] + state["mid"]


def inv_unit(z, state):
    return z * state["width"] + state["lo"]


def inv_log(z, state):
    return np.exp(z * state["std"] + state["mean"]) - state["shift"]


def inv_yeo_johnson(z, state):
    lam = state["lam"]
    p = np.asarray(z * state["s1"] + state["m1"], dtype=float)
    x = np.empty_like(p)
    pos = p >= 0
    x[pos] = np.expm1(p[pos]) if abs(lam) < 1e-8 else (p[pos] * lam + 1) ** (1 / lam) - 1
    x[~pos] = -np.expm1(-p[~pos]) if abs(lam - 2) < 1e-8 else 1 - (1 - (2 - lam) * p[~pos]) ** (1 / (2 - lam))
    return x * state["s0"] + state["m0"]


FORWARD = {k: globals()[f"t_{k}"] for k in TRANSFORMS}
INVERSE = {k: globals()[f"inv_{k}"] for k in TRANSFORMS if TRANSFORMS[k]["output"]}


def default_params(kind: str, train=None) -> dict:
    params = {name: spec[0] for name, spec in TRANSFORMS[kind]["params"].items()}
    if kind == "log" and train is not None and len(train):
        lo = float(np.nanmin(train))
        if lo <= 0:  # pick a shift that makes every value positive
            span = float(np.nanmax(train)) - lo
            params["shift"] = round(-lo + 0.01 * (span or 1.0), 6)
    return params


def param_range(kind: str, name: str, train=None) -> tuple[float, float, float]:
    _default, lo, hi, step = TRANSFORMS[kind]["params"][name]
    if kind == "log" and name == "shift" and train is not None and len(train):
        data_lo, data_hi = float(np.nanmin(train)), float(np.nanmax(train))
        span = (data_hi - data_lo) or 1.0
        lo = max(0.0, -data_lo + 1e-6 * span)
        hi = lo + 2 * span
        step = span / 200
    return lo, hi, step
