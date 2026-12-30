"""The results table above the Training view: rows of runs, columns of metrics, both pluggable.

* ``METRICS`` is the one place a column is defined: key, label, how to compute it from a run file, how to format
  it, and whether higher or lower is better. Adding a metric is one entry here (the table, its column picker and
  its CSV / Markdown / LaTeX export pick it up).
* A row source lists the rows: today the folds of the last run (``fold_rows``). The table only sees
  ``(label, GPRun)`` pairs, so a later "compare models on the same problem" mode can list GP model 1, GP model 2,
  ... with ``model_rows`` without touching the metrics.

Planned (not built yet): user-defined metric rules in the GUI (e.g. other normalizations of RRMSE / NIS, a
predictive cross-entropy on the test rows), stored as small formulas over the arrays a run file keeps
(y_test, test_mean, test_std, ...). Until then, new metrics are added to ``METRICS``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .capabilities import KERNEL_FLOWS as _KF_ON
from .kfnotes import VARIANT_NOTE as _KF_NOTE


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    fn: Callable  # (GPRun) -> value or None
    fmt: str = ".4g"  # format spec, or "secs" / "pct" / "text"
    better: Optional[str] = None  # "lower" / "higher" / None
    default: bool = False  # shown before the user picks columns
    group: str = "Test"
    help: str = ""


def _m(key):
    return lambda r: r.test_metrics.get(key)


def _sel(key):
    def f(r):
        if r.selected is None:
            return None
        return r.restarts[r.selected].get(key)
    return f


def _agreement(r):
    from .trainviz import _agreement as agree

    return agree(r)


def _arr(r, name):
    try:
        return np.asarray(r[name], dtype=float).reshape(-1) if name in r else None
    except Exception:  # noqa: BLE001
        return None


def ncrps(r) -> Optional[float]:
    """CRPS of the Gaussian predictive on the test rows divided by std(y_test) (paper Eq. 9-10).

    Closed form per point: σ [z (2Φ(z) − 1) + 2φ(z) − 1/√π], z = (y − μ)/σ. Computed in the scaled y units the GP
    predicts in; the ratio to std(y_test) is the same in original units for affine y transforms (standardize,
    min-max), not for log / power transforms."""
    y = _arr(r, "y_test_scaled")
    if y is None or r.selected is None:
        return None
    try:
        mu = np.asarray(r.prediction("test_mean"), dtype=float).reshape(-1)
        sd = np.maximum(np.asarray(r.prediction("test_std"), dtype=float).reshape(-1), 1e-300)
    except Exception:  # noqa: BLE001
        return None
    ok = np.isfinite(mu) & np.isfinite(sd) & np.isfinite(y)
    if not ok.any() or np.std(y[ok]) == 0:
        return None
    z = (y[ok] - mu[ok]) / sd[ok]
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    crps = np.mean(sd[ok] * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi)))
    return float(crps / np.std(y[ok]))


def _stat(name: str, how: str):
    funcs = {"mean": np.mean, "std": np.std, "median": np.median, "min": np.min, "max": np.max, "n": len}

    def f(r):
        a = _arr(r, name)
        if a is None or a.size == 0:
            return None
        a = a[np.isfinite(a)]
        return float(funcs[how](a)) if a.size else None
    return f


METRICS: list[Metric] = [
    Metric("rrmse", "Test RRMSE", _m("rrmse"), ".4f", "lower", True, "Test", "RMSE / std(y_test), original units"),
    Metric("nis", "Test NIS", _m("nis"), ".4f", "lower", True, "Test", "Normalized interval score of the 95% interval"),
    Metric("coverage", "95% coverage", _m("coverage95"), "pct", None, True, "Test"),
    Metric("loss", "Train loss", _sel("loss"), ".4g", "lower", True, "Training", "Selected restart's final loss"),
    Metric("best", "Restarts at best loss", _agreement, "text", None, True, "Training"),
    Metric("time", "Train time", lambda r: r.train_time_s, "secs", "lower", True, "Training",
           "Wall clock of the whole training (restarts may run in parallel), recording taken out"),
    Metric("per_restart", "Avg time per restart", lambda r: r.mean_restart_time_s, "secs", "lower", True, "Training",
           "Each restart's own time without its recording, averaged"),
    Metric("log_time", "Logging time", lambda r: r.log_info.get("log_s"), "secs", "lower", group="Training",
           help="Recording the history during training (wall) plus scoring and saving it afterwards"),
    Metric("gprun_kb", "Run file (KB)", lambda r: r.log_info["gprun_bytes"] / 1024, ".0f", "lower", group="Training"),
    Metric("n_logged", "Logged iterations", lambda r: r.log_info.get("n_logged"), ".0f", None, group="Training",
           help="Recorded iterations of all restarts (every record_every-th)"),
    # optional columns
    Metric("rmse", "Test RMSE", _m("rmse"), ".4g", "lower", group="Test"),
    Metric("mae", "Test MAE", _m("mae"), ".4g", "lower", group="Test"),
    Metric("r2", "Test R²", _m("r2"), ".4f", "higher", group="Test"),
    Metric("nlpd", "Test NLPD", _m("nlpd"), ".4g", "lower", group="Test", help="Scaled y units"),
    Metric("ncrps", "Test NCRPS", ncrps, ".4f", "lower", group="Test",
           help="CRPS of the Gaussian predictive / std(y_test) (paper Eq. 9-10)"),
    Metric("z_std", "Std of z-scores", _m("z_std"), ".3g", None, group="Test", help="1 = calibrated"),
    Metric("iterations", "Iterations", _sel("n_iter"), "text", None, group="Training"),
    Metric("kflow", "Kernel flow ρ", _sel("kflow_rho"), ".4g", "lower", group="Training", help="Training data only. " + _KF_NOTE),
    Metric("restarts", "Restarts", lambda r: r.n_restarts, "text", None, group="Training"),
    Metric("objective", "Loss", lambda r: (r.manifest.get("settings") or {}).get("OBJECTIVE", "mle"), "text",
           group="Training"),
    Metric("n_train", "Train rows", _stat("y_train_original", "n"), "text", group="Data"),
    Metric("n_test", "Test rows", _stat("y_test", "n"), "text", group="Data"),
]
if not _KF_ON:  # Kernel Flows hidden in this build
    METRICS = [m for m in METRICS if m.key != "kflow"]
for _side, _name, _label in (("train", "y_train_original", "train y"), ("test", "y_test", "test y"),
                             ("train", "X_train", "train x (scaled, all inputs)")):
    for _how in ("mean", "std", "median", "min", "max"):
        METRICS.append(Metric(f"{_label.split(' ')[0]}_{_label.split(' ')[1]}_{_how}", f"{_label} {_how}",
                              _stat(_name, _how), ".4g", group="Data"))

BY_KEY = {m.key: m for m in METRICS}
DEFAULT_COLUMNS = [m.key for m in METRICS if m.default]


# ---------------------------------------------------------------------------- your own metrics
# Settings > Custom metrics: one per line, "Label = module:function" (optionally "Label = module:function lower").
# The function gets (y_true, mean, std) of the test rows in original y units (numpy arrays) and returns a float.
USER_PREFIX = "user:"


def parse_user_metrics(text: str) -> list[tuple[str, str, Optional[str]]]:
    """(label, "module:function", better) for each line; blank lines and # comments are skipped."""
    out = []
    for raw in (text or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        label, target = (p.strip() for p in line.split("=", 1))
        parts = target.split()
        better = parts[1].lower() if len(parts) > 1 and parts[1].lower() in ("lower", "higher") else None
        if label and parts and ":" in parts[0]:
            out.append((label, parts[0], better))
    return out


def _load(target: str):
    import importlib

    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def _user_fn(target: str):
    def f(r):
        from .trainviz import _interval_original

        y = np.asarray(r["y_test"], dtype=float)
        mean = np.asarray(r.prediction("test_mean_original" if "test_mean_original" in r else "test_mean"), float)
        ok = np.isfinite(y) & np.isfinite(mean)
        bars = _interval_original(r, ok)
        std = (bars[1] - bars[0]) / (2 * 1.96) if bars is not None else np.full(int(ok.sum()), np.nan)
        return float(_load(target)(y[ok], mean[ok], std))
    return f


def register_user_metrics(text: str) -> list[str]:
    """Add the user's metrics as table columns (group "Custom"); returns problems (bad module, ...) to show."""
    global METRICS
    METRICS = [m for m in METRICS if not m.key.startswith(USER_PREFIX)]
    problems = []
    for label, target, better in parse_user_metrics(text):
        try:
            _load(target)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{label}: cannot load {target} ({exc})")
            continue
        METRICS.append(Metric(USER_PREFIX + label, label, _user_fn(target), ".4g", better, group="Custom",
                              help=f"Your metric {target}(y_true, mean, std) on the test rows, original units"))
    BY_KEY.clear()
    BY_KEY.update({m.key: m for m in METRICS})
    return problems


# ---------------------------------------------------------------------------- rows
def per_output(rows) -> list[tuple[str, object, Optional[int]]]:
    """A multi-output run becomes one row per output ("name · output"); every metric then works unchanged."""
    out = []
    for label, run, fold in rows:
        if getattr(run, "is_multi_output", False) and not hasattr(run, "output_index"):
            out += [(f"{label} · {name}", run.output_view(j), fold) for j, name in enumerate(run.outputs)]
        else:
            out.append((label, run, fold))
    return out


def fold_rows(paths) -> list[tuple[str, object, Optional[int]]]:
    """Rows for the folds of one run: (label, GPRun, fold number)."""
    from .runfile import GPRun, fold_of

    out = []
    for p in paths:
        try:
            out.append((f"{fold_of(p)}", GPRun(p), fold_of(p)))
        except Exception:  # noqa: BLE001
            continue
    return per_output(out)


def model_rows(paths, labels=None) -> list[tuple[str, object, Optional[int]]]:
    """Rows for different models on the same problem (GP model 1, GP model 2, ...): a future table mode."""
    from .runfile import GPRun

    return per_output([(labels[i] if labels else f"GP model {i + 1}", GPRun(p), None) for i, p in enumerate(paths)])


# ---------------------------------------------------------------------------- values and export
def fmt(value, spec: str) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    if spec == "text":
        return str(value)
    if spec == "pct":
        return format(float(value), ".0%")
    if spec == "secs":
        v = float(value)
        return f"{v:.2f} s" if v < 10 else f"{v:.1f} s" if v < 120 else f"{int(v // 60)} min {int(round(v % 60)):02d} s"
    return format(float(value), spec)


def values(rows, columns: list[str]) -> list[dict]:
    """Raw values: one dict per row, ``{"row": label, key: value}``."""
    out = []
    for label, run, _ in rows:
        d = {"row": label}
        for key in columns:
            m = BY_KEY.get(key)
            try:
                d[key] = m.fn(run) if m else None
            except Exception:  # noqa: BLE001  (an old file without the array)
                d[key] = None
        out.append(d)
    return out


def _cell(r: dict, k: str) -> str:
    """A formatted cell: aggregate rows already hold text."""
    return str(r.get(k, "")) if r.get("_aggregate") else fmt(r.get(k), BY_KEY[k].fmt)


def to_csv(rows: list[dict], columns: list[str], row_title: str = "Fold") -> str:
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([row_title] + [BY_KEY[k].label for k in columns])
    for r in rows:
        w.writerow([r["row"]] + ["" if r.get(k) is None else r[k] for k in columns])  # aggregate rows: text
    return buf.getvalue()


def to_markdown(rows: list[dict], columns: list[str], row_title: str = "Fold") -> str:
    head = [row_title] + [BY_KEY[k].label for k in columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([str(r["row"])] + [_cell(r, k) for k in columns]) + " |")
    return "\n".join(lines)


def to_latex(rows: list[dict], columns: list[str], row_title: str = "Fold") -> str:
    def esc(s: str) -> str:
        return str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("²", "$^2$") \
            .replace("ρ", r"$\rho$")

    head = [row_title] + [BY_KEY[k].label for k in columns]
    lines = [r"\begin{tabular}{l" + "r" * len(columns) + "}", r"\hline",
             " & ".join(esc(h) for h in head) + r" \\", r"\hline"]
    for r in rows:
        lines.append(" & ".join([esc(r["row"])] + [esc(_cell(r, k)).replace("±", r"$\pm$") for k in columns]) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- aggregates over rows (folds)
# Per metric: which aggregates to show over the rows (folds) and whether each carries "± std".
# {"mean": bool, "mean_std": bool, "median": bool, "median_std": bool}. Works for every metric in METRICS.
AGG_KEYS = ("mean", "mean_std", "median", "median_std")
DEFAULT_TABLE_AGGS: dict[str, dict] = {}  # the table shows no aggregate rows unless asked
DEFAULT_BOX_AGGS: dict[str, dict] = {  # the summary boxes of several folds, as before
    "rrmse": {"mean": True, "mean_std": True}, "nis": {"mean": True, "mean_std": True},
    "coverage": {"mean": True},
}


def clean_aggs(aggs: Optional[dict]) -> dict[str, dict]:
    """Keep known metrics and flags; drop metrics with nothing ticked."""
    out = {}
    for key, flags in (aggs or {}).items():
        if key in BY_KEY and isinstance(flags, dict):
            f = {k: bool(flags.get(k)) for k in AGG_KEYS if flags.get(k)}
            if f.get("mean_std") and not f.get("mean"):
                f["mean"] = True
            if f.get("median_std") and not f.get("median"):
                f["median"] = True
            if f:
                out[key] = f
    return out


def _numbers(vals) -> np.ndarray:
    out = []
    for v in vals:
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out.append(x)
    return np.array(out)


def aggregate(vals, how: str) -> tuple[Optional[float], Optional[float]]:
    """(mean or median, std) of the numeric values; (None, None) when there are none."""
    a = _numbers(vals)
    if not a.size:
        return None, None
    centre = float(np.mean(a) if how == "mean" else np.median(a))
    return centre, float(np.std(a)) if a.size > 1 else None


def agg_text(key: str, vals, how: str, with_std: bool) -> str:
    m = BY_KEY[key]
    centre, sd = aggregate(vals, how)
    if centre is None:
        return "-"
    spec = m.fmt if m.fmt not in ("text",) else ".4g"
    text = fmt(centre, spec)
    if with_std and sd is not None:
        text += " ± " + (fmt(sd, spec) if spec in ("pct", "secs") else format(sd, ".2g"))
    return text


def aggregate_rows(rows: list[dict], columns: list[str], aggs: dict) -> list[dict]:
    """Extra rows ("Mean", "Median") for the table: per column the aggregate text, blank where not asked."""
    aggs = clean_aggs(aggs)
    out = []
    for how, label in (("mean", "Mean"), ("median", "Median")):
        if not any(aggs.get(k, {}).get(how) for k in columns):
            continue
        r = {"row": label, "_aggregate": True}
        for k in columns:
            f = aggs.get(k, {})
            r[k] = agg_text(k, [x.get(k) for x in rows], how, f.get(f"{how}_std", False)) if f.get(how) else ""
        out.append(r)
    return out


def summary_boxes(runs, aggs: Optional[dict] = None, over: str = "folds") -> list[tuple[str, str]]:
    """(label, value) summary boxes of several runs: each asked aggregate of each metric."""
    aggs = clean_aggs(DEFAULT_BOX_AGGS if aggs is None else aggs)
    rows = values([(str(i), r, None) for i, r in enumerate(runs)], list(aggs))
    out = []
    for key, f in aggs.items():
        for how in ("mean", "median"):
            if f.get(how):
                out.append((f"{BY_KEY[key].label} ({how} over {over})",
                            agg_text(key, [x.get(key) for x in rows], how, f.get(f"{how}_std", False))))
    return out
