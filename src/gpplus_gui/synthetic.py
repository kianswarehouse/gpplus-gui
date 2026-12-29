"""Synthetic test problems: generate train / test data the way the GP-vs-TabPFN benchmarks do.

Inputs are drawn in the unit cube with Sobol (scrambled, default), Latin hypercube or
plain random sampling, scaled to the problem's bounds, and passed through the test
function. Noise is added as a fraction of the standard deviation of the clean test
outputs (``noise = 0.05`` means std 5% of std(y_test)), separately for train and test,
as in ``experiments_regression/load_experimental_data.py``.

The result is one table with a ``split`` column (``test``, and ``train`` or ``train_1`` ...
``train_K`` for several folds); the builder uses it as the split instead of a random one.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

SPLIT_COLUMN = "split"


# ---------------------------------------------------------------------------
# Test functions (numpy versions of the benchmark's torch functions)
# ---------------------------------------------------------------------------
def ackley(X):
    d = X.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, 1) / d)) - np.exp(np.sum(np.cos(2 * np.pi * X), 1) / d)
            + 20 + math.e)


def rosenbrock(X):
    return np.sum(100 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2, 1)


def zakharov(X):
    w = np.sum(X * 0.5 * np.arange(1, X.shape[1] + 1), 1)
    return np.sum(X ** 2, 1) + w ** 2 + w ** 4


def griewank(X):
    i = np.arange(1, X.shape[1] + 1)
    return np.sum(X ** 2, 1) / 4000 - np.prod(np.cos(X / np.sqrt(i)), 1) + 1


def dixon_price(X):
    out = (X[:, 0] - 1) ** 2
    for i in range(2, X.shape[1] + 1):
        out = out + i * (2 * X[:, i - 1] ** 2 - X[:, i - 2]) ** 2
    return out


def wing(X):
    Sw, Wfw, A, gamma, q, lam, tc, Nz, Wdg, Wp = X.T
    c = np.cos(gamma * np.pi / 180)
    return (0.036 * Sw ** 0.758 * Wfw ** 0.0035 * (A / c ** 2) ** 0.6 * q ** 0.006 * lam ** 0.04
            * (100 * tc / c) ** (-0.3) * (Nz * Wdg) ** 0.49 + Sw * Wp)


def borehole(X):
    rw, r, Tu, Hu, Tl, Hl, L, Kw = X.T
    lr = np.log(r / rw)
    return 2 * np.pi * Tu * (Hu - Hl) / (lr * (1 + 2 * L * Tu / (lr * rw ** 2 * Kw) + Tu / Tl))


def chirp(X):
    x = X[:, 0]
    return np.sin(2 * np.pi * (2 + 14 * (x + 0.5)) * x)


def discontinuity(X):
    x = X[:, 0]
    return 0.6 * np.sin(2 * np.pi * x) + (x >= 0)


def localized_bump(X):
    return np.exp(-((X[:, 0] / 0.04) ** 2))


def triangle_wave(X):
    frac = (X[:, 0] / 0.4) % 1.0
    return 2 * np.abs(2 * frac - 1) - 1


def damped_sine(X):
    x = X[:, 0]
    return np.exp(-6 * np.abs(x)) * np.sin(10 * np.pi * x)


def sine_1d(X):
    x = X[:, 0]
    return np.sin(2 * np.pi * x) + 0.3 * x


@dataclass(frozen=True)
class Problem:
    label: str
    fn: Callable
    bounds: tuple  # ((lo, hi), ...) for fixed-size problems, or one (lo, hi) for any dimension
    dims: Optional[int] = None  # fixed number of inputs; None = choose
    names: Optional[tuple] = None
    note: str = ""


PROBLEMS: dict[str, Problem] = {
    "sine_1d": Problem("Sine + trend (1D, smooth)", sine_1d, ((-1.0, 1.0),), 1, ("x",),
                       "sin(2πx) + 0.3x: an easy first problem"),
    "damped_sine": Problem("Damped sine (1D)", damped_sine, ((-0.5, 0.5),), 1, ("x",),
                           "exp(-6|x|) sin(10πx): amplitude changes along x"),
    "chirp": Problem("Chirp (1D, non-stationary)", chirp, ((-0.5, 0.5),), 1, ("x",),
                     "frequency grows left to right: one lengthscale cannot fit everywhere"),
    "discontinuity": Problem("Discontinuity (1D)", discontinuity, ((-0.5, 0.5),), 1, ("x",),
                             "smooth trend plus a jump at x = 0"),
    "localized_bump": Problem("Localized bump (1D)", localized_bump, ((-0.5, 0.5),), 1, ("x",),
                              "flat with one narrow spike"),
    "triangle_wave": Problem("Triangle wave (1D)", triangle_wave, ((-0.5, 0.5),), 1, ("x",),
                             "periodic kinks: non-smooth everywhere"),
    "ackley": Problem("Ackley (any D)", ackley, (-5.0, 10.0), None, None, "many local bumps on a bowl"),
    "rosenbrock": Problem("Rosenbrock (D ≥ 2)", rosenbrock, (-5.0, 10.0), None, None, "curved valley, huge range"),
    "zakharov": Problem("Zakharov (any D)", zakharov, (-5.0, 10.0), None, None, "smooth but grows very fast"),
    "griewank": Problem("Griewank (any D)", griewank, (-600.0, 600.0), None, None, "bowl with fine ripples"),
    "dixon_price": Problem("Dixon-Price (any D)", dixon_price, (-10.0, 10.0), None, None, "smooth valley"),
    "wing": Problem("Wing weight (10D, engineering)", wing,
                    ((150, 200), (220, 300), (6, 10), (-10, 10), (16, 45), (0.5, 1), (0.08, 0.18), (2.5, 6),
                     (1700, 2500), (0.025, 0.08)), 10,
                    ("Sw", "Wfw", "A", "Gamma", "q", "lambda", "tc", "Nz", "Wdg", "Wp"), "aircraft wing weight"),
    "borehole": Problem("Borehole (8D, engineering)", borehole,
                        ((0.05, 0.15), (100, 50000), (63070, 115600), (990, 1110), (63.1, 116), (700, 820),
                         (1120, 1680), (9855, 12045)), 8,
                        ("rw", "r", "Tu", "Hu", "Tl", "Hl", "L", "Kw"), "water flow through a borehole"),
}

SAMPLINGS = {"sobol": "Sobol (scrambled)", "lhs": "Latin hypercube", "random": "Uniform random"}
NOISE_TYPES = {"gaussian": "Gaussian", "uniform": "Uniform"}


@dataclass
class GenSpec:
    problem: str = "sine_1d"
    dims: int = 2  # only for problems that take any dimension
    n_train: int = 20  # training points per fold
    n_test: int = 200
    n_folds: int = 1  # independent training sets ("seeds"); all share the one test set
    train_noise: float = 0.0  # std as a fraction of std(clean y_test)
    test_noise: float = 0.0
    same_noise: bool = True  # test noise = train noise
    noise_type: str = "gaussian"
    sampling: str = "sobol"
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def n_inputs(self) -> int:
        p = PROBLEMS[self.problem]
        return p.dims or max(2 if self.problem == "rosenbrock" else 1, int(self.dims))

    @property
    def effective_test_noise(self) -> float:
        return self.train_noise if self.same_noise else self.test_noise

    def file_stem(self) -> str:
        d = f"_D{self.n_inputs}" if PROBLEMS[self.problem].dims is None else ""
        noise = f"_noise{self.train_noise:g}" if self.train_noise else ""
        if self.effective_test_noise != self.train_noise:
            noise += f"_testnoise{self.effective_test_noise:g}"
        folds = f"x{self.n_folds}" if self.n_folds > 1 else ""
        return f"{self.problem}{d}_n{self.n_train}{folds}_test{self.n_test}{noise}_{self.sampling}_seed{self.seed}"


def unit_samples(n: int, d: int, sampling: str, rng: np.random.Generator) -> np.ndarray:
    """n points in [0, 1]^d (one call; see ``unit_blocks`` for test + folds)."""
    if n <= 0:
        return np.zeros((0, d))
    from scipy.stats import qmc

    if sampling == "sobol":
        with warnings.catch_warnings():  # Sobol prefers powers of 2; other sizes are still fine
            warnings.simplefilter("ignore")
            return qmc.Sobol(d, scramble=True, seed=rng).random(n)
    if sampling == "lhs":
        return qmc.LatinHypercube(d, seed=rng).random(n)
    if sampling == "random":
        return rng.random((n, d))
    raise ValueError(f"Unknown sampling {sampling!r}")


def unit_blocks(g: "GenSpec", d: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """The test block and one block per fold, in [0, 1]^d.

    Nested by construction: fold k (and the test set) is the same whatever n_folds is,
    so asking for 10 folds gives the 5 folds of a 5-fold request plus 5 more.

    * sobol: one scrambled Sobol sequence, cut into consecutive blocks: test first, then
      fold 1, fold 2, ... Points never repeat, and each block is itself spread evenly
      (a block of 2^m points starting at a multiple of 2^m is a balanced Sobol net).
    * random: one random stream, cut the same way.
    * lhs: each block is its own Latin hypercube from its own seed (an LHS cut in pieces
      is not an LHS). Repeats have probability zero for continuous inputs.
    """
    n_tr, n_te, K = int(g.n_train), int(g.n_test), int(g.n_folds)
    if g.sampling in ("sobol", "random"):
        U = unit_samples(n_te + K * n_tr, d, g.sampling, np.random.default_rng(g.seed))
        return U[:n_te], [U[n_te + k * n_tr: n_te + (k + 1) * n_tr] for k in range(K)]
    if g.sampling == "lhs":
        test = unit_samples(n_te, d, "lhs", np.random.default_rng([g.seed, 0]))
        return test, [unit_samples(n_tr, d, "lhs", np.random.default_rng([g.seed, k + 1])) for k in range(K)]
    raise ValueError(f"Unknown sampling {g.sampling!r}")


def _noise(n: int, scale: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "gaussian":
        return rng.standard_normal(n) * scale
    if kind == "uniform":
        return (rng.random(n) - 0.5) * 2 * scale * math.sqrt(3)
    raise ValueError(f"Unknown noise type {kind!r}")


def fold_label(k: int, n_folds: int) -> str:
    return "train" if n_folds <= 1 else f"train_{k}"


def generate(g: GenSpec) -> pd.DataFrame:
    """Test rows, then each fold's training rows, as one table: inputs..., y, split.

    ``split`` is "test", and "train" (one fold) or "train_1" ... "train_K".
    Each block gets its noise from its own seeded stream, so noise is nested too.
    """
    p = PROBLEMS[g.problem]
    d = g.n_inputs
    if g.n_train < 2:
        raise ValueError("Use at least 2 training points.")
    if g.n_folds < 1:
        raise ValueError("Use at least 1 fold.")
    bounds = np.array(p.bounds if p.dims else [p.bounds] * d, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    U_test, U_folds = unit_blocks(g, d)
    X_test = lo + U_test * (hi - lo)
    y_test = p.fn(X_test).astype(float)
    ref = float(np.std(y_test)) if g.n_test > 1 else 1.0  # noise scale reference: clean test outputs
    test_noise = g.effective_test_noise
    if test_noise > 0 and g.n_test:
        y_test = y_test + _noise(g.n_test, test_noise * ref, g.noise_type, np.random.default_rng([g.seed, 1_000_000]))
    blocks_X, blocks_y, labels = [X_test], [y_test], ["test"] * g.n_test
    for k, U in enumerate(U_folds, start=1):
        X = lo + U * (hi - lo)
        y = p.fn(X).astype(float)
        if g.train_noise > 0:
            y = y + _noise(len(y), g.train_noise * ref, g.noise_type, np.random.default_rng([g.seed, 1_000_000 + k]))
        blocks_X.append(X)
        blocks_y.append(y)
        labels += [fold_label(k, g.n_folds)] * len(y)
    names = list(p.names) if p.names else [f"x{i + 1}" for i in range(d)]
    df = pd.DataFrame(np.vstack(blocks_X), columns=names)
    df["y"] = np.concatenate(blocks_y)
    df[SPLIT_COLUMN] = labels
    return df
