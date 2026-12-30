"""Table designs: which metric columns a results table has, in which order, how it is formatted and exported.

A :class:`TableDesign` is plain data (saved by name in ``~/.gpplus_gui/table_designs.json``), so the same
table can be made again for another run, another set of folds or another set of experiments:

* ``columns``: metric keys of :data:`gpplus_gui.metrics.METRICS`, in the order they appear.
* ``decimals``: per column, digits after the point (absent: the metric's own format).
* ``bold_best``: mark the best value of each column (lower / higher is better, from the metric).
* ``aggs``: rows under the table (mean / median over the rows, with or without ± std).
* ``transpose``: metrics as rows and runs as columns (handy for few runs and many metrics).
* LaTeX: booktabs rules, caption, label, font size, fit to the text width, column spacing, placement.

Rows are given as ``(label, GPRun)`` pairs, from :func:`gpplus_gui.metrics.fold_rows` (the folds of a run),
:func:`gpplus_gui.metrics.model_rows` or :func:`experiment_rows` (one row per experiment file).
Renderers: :func:`render` with ``"csv"``, ``"md"`` or ``"tex"``.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .paths import CONFIG_DIR
from typing import Optional

from . import metrics as M

SIZES = ("normalsize", "small", "footnotesize", "scriptsize", "tiny")
FORMATS = {"csv": "CSV", "md": "Markdown", "tex": "LaTeX (booktabs)"}


@dataclass
class TableDesign:
    name: str = "My table"
    columns: list[str] = field(default_factory=lambda: list(M.DEFAULT_COLUMNS))
    row_title: str = "Run"
    decimals: dict[str, int] = field(default_factory=dict)
    bold_best: bool = True
    aggs: dict[str, dict] = field(default_factory=dict)
    transpose: bool = False
    caption: str = ""
    label: str = "tab:results"
    size: str = "small"
    fit_width: bool = False
    colsep_pt: float = 6.0
    booktabs: bool = True
    placement: str = "t"
    pivot: str = ""  # a column key: datasets as rows, models as columns, this value in the cells (study rows)

    def clean(self, registry: Optional[dict] = None) -> "TableDesign":
        reg = registry or M.BY_KEY
        self.columns = [k for k in dict.fromkeys(self.columns) if k in reg]
        self.decimals = {k: int(v) for k, v in self.decimals.items() if k in reg and v is not None
                         and 0 <= int(v) <= 12}
        self.aggs = M.clean_aggs(self.aggs) if reg is M.BY_KEY else {
            k: v for k, v in (self.aggs or {}).items() if k in reg and isinstance(v, dict) and any(v.values())}
        if self.pivot and self.pivot not in reg:
            self.pivot = ""
        if self.size not in SIZES:
            self.size = "small"
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TableDesign":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known).clean()


# ---------------------------------------------------------------------------- saved designs
def _store() -> Path:
    return CONFIG_DIR / "table_designs.json"


def load_designs(path: Optional[Path] = None) -> dict[str, TableDesign]:
    p = path or _store()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {name: TableDesign.from_dict(d) for name, d in raw.items() if isinstance(d, dict)}


def save_design(design: TableDesign, path: Optional[Path] = None) -> None:
    p = path or _store()
    designs = {k: v.to_dict() for k, v in load_designs(p).items()}
    designs[design.name] = design.clean().to_dict()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(designs, indent=2), encoding="utf-8")


def delete_design(name: str, path: Optional[Path] = None) -> None:
    p = path or _store()
    designs = {k: v.to_dict() for k, v in load_designs(p).items() if k != name}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(designs, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------- rows
def experiment_rows(paths) -> list[tuple[str, object, Optional[int]]]:
    """One row per experiment file: its name and the run it showed (untrained experiments are left out)."""
    from .experiment import SUFFIX, read_info, unpack
    from .runfile import GPRun

    out = []
    for p in paths:
        p = Path(p)
        try:
            info = read_info(p)
            shown = (info.get("runs") or {}).get("shown")
            if not shown:
                continue
            out.append((p.name[: -len(SUFFIX)], GPRun(unpack(p) / shown), None))
        except Exception:  # noqa: BLE001
            continue
    from .metrics import per_output

    return per_output(out)


# ---------------------------------------------------------------------------- study rows (plain dicts)
@dataclass(frozen=True)
class Col:
    """A column of plain-dict rows (same fields the table needs from a metric)."""
    key: str
    label: str
    fmt: str = ".4g"
    better: Optional[str] = None
    group: str = "Results"
    help: str = ""


STUDY_COLUMNS = {c.key: c for c in (
    Col("fits", "Fits", "text"),
    Col("RRMSE_median", "RRMSE (median)", ".4f", "lower"),
    Col("RRMSE_iqr", "RRMSE IQR", ".4f"),
    Col("NIS_median", "NIS (median)", ".4f", "lower"),
    Col("NIS_iqr", "NIS IQR", ".4f"),
    Col("coverage_mean", "95% coverage", "pct"),
    Col("time_mean_s", "Train time (mean)", "secs", "lower"),
    Col("time_per_restart_s", "Time per restart", "secs", "lower"),
    Col("log_mean_s", "Logging time (mean)", "secs", "lower", "Cost"),
    Col("gprun_kb_mean", "Run file (KB, mean)", ".0f", "lower", "Cost"),
)}
STUDY_DEFAULT = ["RRMSE_median", "NIS_median", "coverage_mean", "time_mean_s"]


def study_columns(summary: list[dict]) -> dict:
    """STUDY_COLUMNS plus a column per output score of multi-output models ("RRMSE_median[lift]")."""
    reg = dict(STUDY_COLUMNS)
    for key in sorted({k for r in summary for k in r if "[" in k and k.endswith("]")}):
        base, name = key[:-1].split("[", 1)
        like = reg.get(base)
        if like is not None:
            reg[key] = Col(key, f"{like.label} · {name}", like.fmt, like.better, "Per output")
    return reg


def study_rows(summary: list[dict]) -> list[dict]:
    """``study.summary`` rows with a row label ("dataset · model") for the table."""
    return [{**r, "row": f"{r.get('dataset')} · {r.get('model')}"} for r in summary]


# ---------------------------------------------------------------------------- formatting
def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def cell(value, key: str, design: TableDesign, registry: Optional[dict] = None) -> str:
    m = (registry or M.BY_KEY)[key]
    if key in design.decimals and m.fmt not in ("text", "secs") and _num(value) is not None:
        v = float(value)
        return f"{v * 100:.{design.decimals[key]}f}%" if m.fmt == "pct" else f"{v:.{design.decimals[key]}f}"
    return M.fmt(value, m.fmt)


def best_rows(values: list[dict], key: str, registry: Optional[dict] = None) -> set[int]:
    """Indices of the best value(s) of a column (none when the metric has no better direction)."""
    better = (registry or M.BY_KEY)[key].better
    nums = [(_num(r.get(key)), i) for i, r in enumerate(values)]
    nums = [(v, i) for v, i in nums if v is not None]
    if not better or len(nums) < 2:
        return set()
    target = min(v for v, _ in nums) if better == "lower" else max(v for v, _ in nums)
    return {i for v, i in nums if v == target}


def _pivot(vals: list[dict], design: TableDesign, reg: dict):
    """Datasets as rows, models as columns, one value per cell; the best of each dataset (row) marked."""
    key = design.pivot
    datasets = list(dict.fromkeys(v.get("dataset") for v in vals))
    models = list(dict.fromkeys(v.get("model") for v in vals))
    at = {(v.get("dataset"), v.get("model")): v.get(key) for v in vals}
    head = [design.row_title or "Dataset"] + [str(m) for m in models]
    body, marks = [], []
    for ds in datasets:
        rowvals = [{"x": at.get((ds, m))} for m in models]
        best = best_rows(rowvals, "x", {"x": reg[key]}) if design.bold_best else set()
        body.append([str(ds)] + [cell(at.get((ds, m)), key, design, reg) for m in models])
        marks.append([False] + [j in best for j in range(len(models))])
    return head, body, marks, len(body)


def table(rows, design: TableDesign, registry: Optional[dict] = None
          ) -> tuple[list[str], list[list[str]], list[list[bool]], int]:
    """Header, body cells (text), which cells are best and how many body rows are data (the rest are mean /
    median rows). ``rows``: ``(label, run, fold)`` tuples (metric columns of ``metrics.METRICS``), or plain dicts
    with a ``"row"`` label and the column keys of ``registry`` (e.g. :data:`STUDY_COLUMNS`)."""
    reg = registry or M.BY_KEY
    design.clean(reg)
    cols = design.columns
    plain = bool(rows) and isinstance(rows[0], dict)
    vals = [dict(r) for r in rows] if plain else M.values(rows, cols)
    if design.pivot and plain:
        return _pivot(vals, design, reg)
    best = {k: best_rows(vals, k, reg) for k in cols} if design.bold_best else {k: set() for k in cols}
    head = [design.row_title] + [reg[k].label for k in cols]
    body = [[str(v["row"])] + [cell(v.get(k), k, design, reg) for k in cols] for v in vals]
    marks = [[False] + [i in best[k] for k in cols] for i in range(len(vals))]
    for agg in (M.aggregate_rows(vals, cols, design.aggs) if reg is M.BY_KEY else []):
        body.append([str(agg["row"])] + [str(agg.get(k, "")) for k in cols])
        marks.append([False] * (len(cols) + 1))
    if design.transpose:
        head2 = [""] + [r[0] for r in body]
        body2 = [[head[j]] + [r[j] for r in body] for j in range(1, len(head))]
        marks2 = [[False] + [m[j] for m in marks] for j in range(1, len(head))]
        return head2, body2, marks2, len(body2)
    return head, body, marks, len(vals)


def _tex(s: str) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("%", r"\%"), ("_", r"\_"), ("&", r"\&"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    return s.replace("²", "$^2$").replace("ρ", r"$\rho$").replace("±", r"$\pm$").replace("λ", r"$\lambda$") \
        .replace("σ", r"$\sigma$")


def render(rows, design: TableDesign, kind: str, registry: Optional[dict] = None) -> str:
    head, body, marks, n_data = table(rows, design, registry)
    if kind == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(head)
        w.writerows(body)
        return buf.getvalue()
    if kind == "md":
        def b(t, on):
            return f"**{t}**" if on and t not in ("", "-") else t
        lines = ["| " + " | ".join(head) + " |", "|" + "|".join([":---"] + ["---:"] * (len(head) - 1)) + "|"]
        lines += ["| " + " | ".join(b(t, m) for t, m in zip(r, mk)) + " |" for r, mk in zip(body, marks)]
        return "\n".join(lines)
    if kind != "tex":
        raise ValueError(f"Unknown table format {kind!r}")
    top, mid, bot = (r"\toprule", r"\midrule", r"\bottomrule") if design.booktabs else (r"\hline",) * 3
    spec = "l" + "r" * (len(head) - 1)
    out = []
    if design.booktabs:
        out.append(r"% needs \usepackage{booktabs}" + (r" and \usepackage{graphicx}" if design.fit_width else ""))
    out += [rf"\begin{{table}}[{design.placement or 't'}]", r"\centering"]
    if design.size != "normalsize":
        out.append(rf"\{design.size}")
    if abs(design.colsep_pt - 6.0) > 1e-9:
        out.append(rf"\setlength{{\tabcolsep}}{{{design.colsep_pt:g}pt}}")
    if design.caption:
        out.append(rf"\caption{{{_tex(design.caption)}}}")
    if design.label:
        out.append(rf"\label{{{design.label}}}")
    if design.fit_width:
        out.append(r"\resizebox{\linewidth}{!}{%")
    out += [rf"\begin{{tabular}}{{{spec}}}", top, " & ".join(_tex(h) for h in head) + r" \\", mid]
    for i, (r, mk) in enumerate(zip(body, marks)):
        if i == n_data and i > 0:
            out.append(mid)  # a rule above the mean / median rows
        cells = [rf"\textbf{{{_tex(t)}}}" if on and t not in ("", "-") else _tex(t) for t, on in zip(r, mk)]
        out.append(" & ".join(cells) + r" \\")
    out += [bot, r"\end{tabular}"]
    if design.fit_width:
        out.append("}")
    out.append(r"\end{table}")
    return "\n".join(out)
