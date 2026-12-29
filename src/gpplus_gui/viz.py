"""Small drawings made as SVG text (no plotting library needed).

``matrix_svg`` draws the data as shaded matrices: X (rows = samples, columns = inputs)
next to y. Large data is abbreviated with dots: the first and last rows / columns are
drawn and the middle is replaced by ⋮ and ⋯, with bars that give the true sizes.
When the data has a train/test label column, a ``split`` bar is drawn to the right of y:
one bar over all rows, stacked by label (test, train_1, train_2, ...) in their true
proportions, with a legend that gives the count and share of each.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from html import escape
from typing import Optional, Sequence

import numpy as np

# light -> dark colour per column kind
PALETTE = {
    "continuous": ((232, 240, 251), (31, 78, 156)),   # blue
    "categorical": ((241, 233, 251), (106, 47, 176)),  # purple
    "source": ((226, 246, 242), (17, 122, 101)),      # teal
    "output": ((253, 240, 225), (194, 98, 10)),        # orange
}


# train/test label colours: test is brown (the "split" role colour), train folds get distinct hues
SPLIT_TEST = "#6d4c41"
SPLIT_FOLDS = ("#43a047", "#f9a825", "#e53935", "#00acc1", "#7cb342", "#ec407a", "#546e7a", "#ff7043")
SPLIT_UNUSED = "#cfd8dc"  # rows left out of the test set and every fold (folds made for an imported table)


def split_colours(labels: Sequence[str]) -> dict[str, str]:
    """Colour per train/test label: "test" first, then "train" / "train_1", "train_2", ... in fold order,
    and "unused" (light grey) last."""
    def order(label: str) -> tuple[int, int, str]:
        if label == "test":
            return (0, 0, label)
        if label == "unused":
            return (2, 0, label)
        tail = label.rpartition("_")[2]
        return (1, int(tail) if tail.isdigit() else 0, label)
    out = {}
    for label in sorted(set(labels), key=order):
        if label in ("test", "unused"):
            out[label] = SPLIT_TEST if label == "test" else SPLIT_UNUSED
        else:
            out[label] = SPLIT_FOLDS[(len(out) - ("test" in out)) % len(SPLIT_FOLDS)]
    return out


@dataclass
class Column:
    name: str
    values: np.ndarray  # numbers, or anything for categorical (shaded by level)
    kind: str = "continuous"


def _shade(values: np.ndarray, kind: str) -> tuple[np.ndarray, list[str]]:
    """Map a column to 0..1 for colour, and to short text for tooltips."""
    if kind in ("categorical", "source") and not np.issubdtype(np.asarray(values).dtype, np.number):
        text = np.asarray(values).astype(str)
        levels = sorted(set(text.tolist()))
        idx = np.array([levels.index(t) for t in text], dtype=float)
        frac = idx / max(len(levels) - 1, 1)
        return frac, text.tolist()
    v = np.asarray(values, dtype=float)
    finite = v[np.isfinite(v)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    frac = (v - lo) / (hi - lo) if hi > lo else np.full_like(v, 0.5)
    return frac, [f"{x:.4g}" for x in v]


def _colour(frac: float, kind: str) -> str:
    if not np.isfinite(frac):
        return "#ffffff"
    (r0, g0, b0), (r1, g1, b1) = PALETTE.get(kind, PALETTE["continuous"])
    f = 0.08 + 0.92 * float(np.clip(frac, 0, 1))
    return f"rgb({round(r0 + (r1 - r0) * f)},{round(g0 + (g1 - g0) * f)},{round(b0 + (b1 - b0) * f)})"


def _pick(n: int, limit: int) -> list[Optional[int]]:
    """Indices to draw; None marks the dots that stand in for the hidden middle."""
    if n <= limit:
        return list(range(n))
    head = (limit + 1) // 2
    tail = limit - head
    return list(range(head)) + [None] + list(range(n - tail, n))


def matrix_svg(x_cols: Sequence[Column], y_cols: Sequence[Column], max_rows: int = 10, max_cols: int = 12,
               cell: int = 16, x_label: str = "X", y_label: str = "y", x_unit: str = "inputs",
               split: Optional[Sequence[str]] = None) -> str:
    """Shaded X and y matrices; ``split`` (one train/test label per row) adds a stacked split bar on the right."""
    n = len(x_cols[0].values) if x_cols else (len(y_cols[0].values) if y_cols else 0)
    rows = _pick(n, max_rows)
    blocks = [(x_label, list(x_cols), _pick(len(x_cols), max_cols), x_unit),
              (y_label, list(y_cols), _pick(len(y_cols), max(2, max_cols // 3)), "outputs" if len(y_cols) != 1 else "output")]
    blocks = [b for b in blocks if b[1]]

    longest = max([min(len(c.name), 12) for c in list(x_cols) + list(y_cols)] + [1])
    left, top, gap = 44, int(16 + longest * 5.4), 30
    widths = [len(cols_shown) * cell for _, _, cols_shown, _ in blocks]
    # each block gets a slot wide enough for its size label underneath
    slots = [max(w, int(6.6 * (len(title) + 4 + len(str(n)) + len(str(len(cols)))))) for (title, cols, _, _), w in zip(blocks, widths)]
    grid_h = len(rows) * cell
    width = left + sum(slots) + gap * (len(blocks) - 1) + 70
    height = top + grid_h + 46
    if split is not None:
        labels = [str(v).strip().lower() for v in split]
        colours = split_colours(labels)
        tally = Counter(labels)
        counts = {k: tally[k] for k in colours}
        legend_w = max(len(f"{k}  {v} (100%)") for k, v in counts.items()) * 6.6 + 18
        width += len(str(n)) * 6.6 + 34 + cell + 12 + legend_w
        height = max(height, top + len(colours) * 16 + 8)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           'font-family="Roboto, Arial, sans-serif" font-size="11">']

    # row labels (1-based sample numbers)
    for r, idx in enumerate(rows):
        y = top + r * cell + cell * 0.7
        label = "⋮" if idx is None else str(idx + 1)
        out.append(f'<text x="{left - 6}" y="{y:.1f}" text-anchor="end" fill="#777">{label}</text>')

    x0 = left
    last_right = x0
    for (title, cols, shown, unit), w, slot in zip(blocks, widths, slots):
        x0 += (slot - w) / 2  # centre the cells in their slot
        shades = {j: _shade(cols[j].values, cols[j].kind) for j in shown if j is not None}
        for c, j in enumerate(shown):
            cx = x0 + c * cell
            # column name, rotated
            name = "⋯" if j is None else cols[j].name
            name = name if len(name) <= 12 else name[:11] + "…"
            out.append(f'<text transform="translate({cx + cell * 0.65:.1f},{top - 5}) rotate(-55)" fill="#444">'
                       f'{escape(name)}</text>')
            for r, i in enumerate(rows):
                cy = top + r * cell
                if j is None or i is None:
                    glyph = "⋱" if (j is None and i is None) else ("⋯" if j is None else "⋮")
                    out.append(f'<text x="{cx + cell / 2:.1f}" y="{cy + cell * 0.72:.1f}" text-anchor="middle" '
                               f'fill="#888" font-size="13">{glyph}</text>')
                    continue
                frac, text = shades[j]
                out.append(f'<rect x="{cx + 0.5}" y="{cy + 0.5}" width="{cell - 1}" height="{cell - 1}" rx="2" '
                           f'fill="{_colour(frac[i], cols[j].kind)}"><title>{escape(cols[j].name)}, row {i + 1}: '
                           f'{escape(text[i])}</title></rect>')
        # size bar under the block
        by = top + grid_h + 10
        out.append(f'<path d="M{x0 + 1} {by - 4}V{by}H{x0 + w - 1}V{by - 4}" fill="none" stroke="#999"/>')
        out.append(f'<text x="{x0 + w / 2:.1f}" y="{by + 16}" text-anchor="middle" fill="#333">'
                   f'<tspan font-weight="600">{escape(title)}</tspan>: {n} × {len(cols)}</text>')
        last_right = x0 + w
        x0 += w + (slot - w) / 2 + gap

    # row-count bar on the right
    bx = last_right + 10
    out.append(f'<path d="M{bx - 4} {top + 1}H{bx}V{top + grid_h - 1}H{bx - 4}" fill="none" stroke="#999"/>')
    out.append(f'<text x="{bx + 6}" y="{top + grid_h / 2 + 4:.1f}" fill="#333">{n} rows</text>')

    if split is not None:
        # one bar over all rows, stacked by label (test, train_1, train_2, ...) in their true proportions
        sx, acc = bx + 6 + len(f"{n} rows") * 6.2 + 24, 0
        out.append(f'<text transform="translate({sx + cell * 0.65:.1f},{top - 5}) rotate(-55)" fill="#444">split</text>')
        for label, colour in colours.items():
            h = grid_h * counts[label] / max(n, 1)
            out.append(f'<rect x="{sx + 0.5}" y="{top + acc + 0.5:.2f}" width="{cell - 1}" height="{max(h - 1, 0.5):.2f}" '
                       f'fill="{colour}"><title>{escape(label)}: {counts[label]} rows '
                       f'({100 * counts[label] / max(n, 1):.0f}%)</title></rect>')
            acc += h
        by = top + grid_h + 10
        out.append(f'<path d="M{sx + 1} {by - 4}V{by}H{sx + cell - 1}V{by - 4}" fill="none" stroke="#999"/>')
        out.append(f'<text x="{sx + cell / 2:.1f}" y="{by + 16}" text-anchor="middle" fill="#333">'
                   f'<tspan font-weight="600">split</tspan></text>')
        lx = sx + cell + 12
        for k, (label, colour) in enumerate(colours.items()):
            ly = top + k * 16
            out.append(f'<rect x="{lx}" y="{ly + 2}" width="11" height="11" rx="2" fill="{colour}"/>')
            out.append(f'<text x="{lx + 16}" y="{ly + 11.5}" fill="#333">{escape(label)} '
                       f'<tspan fill="#777">{counts[label]} ({100 * counts[label] / max(n, 1):.0f}%)</tspan></text>')
    out.append("</svg>")
    return "".join(out)
