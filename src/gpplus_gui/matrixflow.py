"""The GP as matrices: how the training inputs and the hyperparameters become K, f and y, and one prediction.

Two pictures (SVG), built from the user's own data and the current (slider) hyperparameters:

1. Building the model: ``X`` (N x D) and the hyperparameter blocks (each kernel parameter as a 1 x d block,
   e.g. one ω per input for an ARD RBF, a 1 x 1 output scale) give ``K = k(X, X)`` (N x N). Then
   ``f ~ N(c·1, K)`` (N x 1, one draw shown), ``ε ~ N(0, σ²ₙ I)`` (N x 1) and ``y = f + ε`` (N x 1).
2. One prediction: a test input ``x*`` (1 x D) gives ``k* = k(x*, X)`` (1 x N); with the training y,
   ``ŷ = c + k* (K + σ²ₙ I)⁻¹ (y - c)`` (1 x 1) and ``σ*² = k(x*, x*) - k* (K + σ²ₙ I)⁻¹ k*ᵀ`` (1 x 1).

This matches what GP+ computes for a single-output exact GP (gpytorch's ``ExactGP`` with a constant mean and a
Gaussian likelihood): the training covariance is ``K + σ²ₙ I`` and the predictive mean / variance are the
standard conditional Gaussian formulas. With the trained values of a run (Covariance > Use the trained values)
the picture reproduces GP+'s own test prediction: on wing, ŷ = 0.637 against GP+'s 0.6366, and σ*² + σ²ₙ =
2.31e-5 against GP+'s predictive variance 2.31e-5 (scaled units). Big matrices are drawn shrunk (at most ``MAX_CELLS`` cells a side,
averaging blocks); the labels always give the real sizes.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Optional

import numpy as np

MAX_CELLS = 36
MAX_ROWS = 800  # training rows used by both pictures (more: an evenly spaced subset, said in the captions)
CELL = 4.0  # px per drawn cell (big matrices)
SMALL = 12.0  # px per cell for vectors and small blocks


@dataclass
class Block:
    name: str  # e.g. "X", "K"
    rows: int  # real size
    cols: int
    values: np.ndarray  # what is drawn (possibly shrunk)
    caption: str = ""
    diverging: bool = False


def _shrink(a: np.ndarray, max_cells: int = MAX_CELLS) -> np.ndarray:
    a = np.atleast_2d(np.asarray(a, dtype=float))
    r, c = a.shape

    def edges(n):
        k = min(n, max_cells)
        return np.linspace(0, n, k + 1).astype(int)
    er, ec = edges(r), edges(c)
    out = np.empty((len(er) - 1, len(ec) - 1))
    for i in range(len(er) - 1):
        for j in range(len(ec) - 1):
            blk = a[er[i]:max(er[i + 1], er[i] + 1), ec[j]:max(ec[j + 1], ec[j] + 1)]
            out[i, j] = np.nanmean(blk) if blk.size else np.nan
    return out


_SEQ = ["#f7fcf0", "#ccebc5", "#7bccc4", "#2b8cbe", "#084081"]
_DIV = ["#b2182b", "#f4a582", "#f7f7f7", "#92c5de", "#2166ac"]


def _hex(c: str) -> tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def _colour(t: float, ramp: list[str]) -> str:
    if not np.isfinite(t):
        return "#cccccc"
    t = min(max(t, 0.0), 1.0) * (len(ramp) - 1)
    i = min(int(t), len(ramp) - 2)
    f = t - i
    a, b = _hex(ramp[i]), _hex(ramp[i + 1])
    return "#%02x%02x%02x" % tuple(round(a[k] + (b[k] - a[k]) * f) for k in range(3))


def _cells(b: Block, x0: float, y0: float, px: float) -> list[str]:
    v = b.values
    finite = v[np.isfinite(v)]
    if b.diverging:
        m = float(np.max(np.abs(finite))) if finite.size else 1.0
        lo, hi, ramp = -m, m, _DIV
    else:
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        ramp = _SEQ
    span = hi - lo if hi > lo else 1.0
    out = []
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            out.append(f"<rect x='{x0 + j * px:.1f}' y='{y0 + i * px:.1f}' width='{px + 0.15:.2f}' "
                       f"height='{px + 0.15:.2f}' fill='{_colour((v[i, j] - lo) / span, ramp)}'/>")
    return out


def _px(b: Block) -> float:
    big = max(b.values.shape)
    return SMALL if big <= 12 else max(CELL, min(SMALL, 150.0 / big))


def _block_svg(b: Block, x: float, y: float) -> tuple[list[str], float, float]:
    px = _px(b)
    w, h = b.values.shape[1] * px, b.values.shape[0] * px
    parts = _cells(b, x, y, px)
    parts.append(f"<rect x='{x}' y='{y}' width='{w:.1f}' height='{h:.1f}' fill='none' stroke='#6b7280' "
                 f"stroke-width='1'/>")
    parts.append(f"<text x='{x + w / 2:.1f}' y='{y - 6}' text-anchor='middle' font-size='13' font-weight='600' "
                 f"fill='currentColor'>{html.escape(b.name)}</text>")
    parts.append(f"<text x='{x + w / 2:.1f}' y='{y + h + 14:.1f}' text-anchor='middle' font-size='11' "
                 f"fill='currentColor'>{b.rows} × {b.cols}</text>")
    if b.caption:
        parts.append(f"<text x='{x + w / 2:.1f}' y='{y + h + 27:.1f}' text-anchor='middle' font-size='10' "
                     f"fill='#8a919c'>{html.escape(b.caption)}</text>")
    return parts, w, h


def _op(x: float, y: float, text: str) -> str:
    return (f"<text x='{x:.1f}' y='{y:.1f}' text-anchor='middle' dominant-baseline='middle' font-size='18' "
            f"fill='currentColor'>{html.escape(text)}</text>")


def row_svg(items: list, height_pad: float = 60.0) -> str:
    """Lay blocks and operator strings out left to right (a list item may be a list of blocks: a stacked column)."""
    parts: list[str] = []
    x, top = 10.0, 26.0
    sizes = []
    for it in items:
        if isinstance(it, str):
            sizes.append((26.0, 0.0))
            continue
        col = it if isinstance(it, list) else [it]
        ws = [max(b.values.shape[1] * _px(b), 6.2 * max(len(b.caption), len(b.name) * 1.4)) for b in col]
        hs = [b.values.shape[0] * _px(b) for b in col]
        sizes.append((max(ws) + 24, sum(hs) + 48 * (len(col) - 1)))  # wide enough for the captions too
    tallest = max((h for _, h in sizes), default=40.0)
    mid = top + tallest / 2
    for it, (w, h) in zip(items, sizes):
        if isinstance(it, str):
            parts.append(_op(x + w / 2, mid, it))
            x += w
            continue
        col = it if isinstance(it, list) else [it]
        y = mid - h / 2
        for b in col:
            bw = b.values.shape[1] * _px(b)
            p, _, bh = _block_svg(b, x + (w - 24 - bw) / 2 + 12, y)
            parts += p
            y += bh + 48
        x += w
    width, height = x + 10, top + tallest + height_pad
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{width:.0f}' height='{height:.0f}' "
            f"viewBox='0 0 {width:.0f} {height:.0f}' style='color: inherit; font-family: inherit'>"
            + "".join(parts) + "</svg>")


# ---------------------------------------------------------------------------- the two pictures
def hyper_blocks(hypers) -> list[Block]:
    """One block per kernel parameter (``adapter.Hyper`` entries grouped by parameter), 1 x d each."""
    groups: dict[str, list] = {}
    for h in hypers:
        groups.setdefault(h.param, []).append(h)
    out = []
    for param, hs in groups.items():
        hs = sorted(hs, key=lambda h: h.index)
        leaf = param.split(".")[-1]
        tag = hs[0].label.split("]")[0].strip("[") if hs[0].label.startswith("[") else ""
        name = {"raw_lengthscale": "ω", "raw_outputscale": "σ²", "raw_period": "p"}.get(leaf, leaf)
        if "cat_kernel" in param:
            name += " (categorical)"
        elif "source_kernel" in param:
            name += " (source)"
        if tag:
            name = f"{name} [{tag}]"
        vals = np.array([[h.value for h in hs]])
        out.append(Block(name, 1, len(hs), vals, "log10 values"))
    return out


def _rows_note(n: int, n_total) -> str:
    return f" ({n} of {n_total} rows used)" if n_total and n_total > n else ""


def build_svg(X: np.ndarray, hypers, K: np.ndarray, noise_var: float, mean_c: float, seed: int = 0,
              n_total=None) -> str:
    """X, hyperparameter blocks → K → f → y = f + ε, with one prior draw of f and ε."""
    n, d = X.shape
    note = _rows_note(n, n_total)
    rng = np.random.default_rng(seed)
    try:
        L = np.linalg.cholesky(0.5 * (K + K.T) + 1e-6 * np.eye(n) * max(1.0, float(np.abs(K).max())))
        f = mean_c + L @ rng.standard_normal(n)
    except np.linalg.LinAlgError:
        f = np.full(n, mean_c)
    eps = rng.standard_normal(n) * np.sqrt(max(noise_var, 0.0))
    y = f + eps
    blocks = hyper_blocks(hypers)
    items: list = [Block("X", n, d, _shrink(X), "training inputs" + note)]
    if blocks:
        items += ["⊕", blocks]
    items += ["→", Block("K = k(X, X)", n, n, _shrink(K), "prior covariance"),
              "→", Block("f", n, 1, _shrink(f[:, None]), "f ~ N(c·1, K)", diverging=False),
              "+", Block("ε", n, 1, _shrink(eps[:, None]), f"σ²ₙ = {noise_var:.3g}", diverging=True),
              "=", Block("y", n, 1, _shrink(y[:, None]), "one draw")]
    return row_svg(items)


def predict_svg(X: np.ndarray, y_train: np.ndarray, x_star: np.ndarray, kernel_fn, noise_var: float,
                mean_c: float, n_total=None) -> tuple[str, float, float]:
    """x* → k* → ŷ, σ*² for one test input. ``kernel_fn(A, B)`` gives the kernel matrix between rows."""
    n, d = X.shape
    k_star = np.asarray(kernel_fn(x_star[None, :], X)).reshape(1, n)
    k_ss = float(np.asarray(kernel_fn(x_star[None, :], x_star[None, :])).reshape(-1)[0])
    Kn = np.asarray(kernel_fn(X, X)) + noise_var * np.eye(n)
    try:
        alpha = np.linalg.solve(Kn, y_train - mean_c)
        v = np.linalg.solve(Kn, k_star.T)
    except np.linalg.LinAlgError:
        alpha, v = np.linalg.lstsq(Kn, y_train - mean_c, rcond=None)[0], np.linalg.lstsq(Kn, k_star.T, rcond=None)[0]
    y_hat = float(mean_c + (k_star @ alpha).reshape(-1)[0])
    var = max(float(k_ss - (k_star @ v).reshape(-1)[0]), 0.0)
    items = [Block("x*", 1, d, _shrink(x_star[None, :]), "a test input"),
             "→", Block("k* = k(x*, X)", 1, n, _shrink(k_star), "similarity to each training row"
                        + _rows_note(n, n_total)),
             "→", [Block("ŷ", 1, 1, np.array([[y_hat]]), f"{y_hat:.3g} (scaled y)"),
                   Block("σ*²", 1, 1, np.array([[var]]), f"{var:.3g} (f; a new y adds σ²ₙ)")]]
    return row_svg(items), y_hat, var


def task_covariance(state: dict) -> "np.ndarray | None":
    """B = W Wᵀ + diag(v) from a trained multi-output model's state_dict (gpytorch IndexKernel; v = softplus(raw_var))."""
    W = state.get("covar_module.task_covar_module.covar_factor")
    raw = state.get("covar_module.task_covar_module.raw_var")
    if W is None or raw is None:
        return None
    W, raw = np.asarray(W, dtype=float), np.asarray(raw, dtype=float).reshape(-1)
    return W @ W.T + np.diag(np.logaddexp(0.0, raw))


def multitask_svg(Kx: np.ndarray, B: np.ndarray, outputs: list, rank: int, learned: bool, n_total=None) -> str:
    """The multi-output covariance: B (between outputs, T × T) ⊗ Kx (between rows, n × n) = K (nT × nT)."""
    n, T = len(Kx), len(B)
    note = _rows_note(n, n_total)
    b_cap = (f"learned: W Wᵀ + diag(v), rank {rank}" if learned else
             "before training: output correlation of the data (training learns B)")
    K = np.kron(B, _shrink(Kx, max(4, MAX_CELLS // T)))  # drawn from the shrunk Kx: never builds the nT × nT matrix
    items = [Block("B (outputs)", T, T, _shrink(B), b_cap), "⊗",
             Block("Kx = k(X, X)", n, n, _shrink(Kx), "shared by every output, hyperparameters above" + note), "=",
             Block("K = B ⊗ Kx", n * T, n * T, _shrink(K), f"{T} × {T} blocks, one per pair of outputs")]
    return row_svg(items)
