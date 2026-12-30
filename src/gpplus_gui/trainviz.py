"""ECharts options for the Training tab, built from a ``GPRun`` (``runfile.py``).

Plain functions that return dicts, so they can be tested without a window.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .runfile import GPRun

SELECTED = "#d9534f"
OTHER = "#4f6fd9"
FAILED = "#999999"


def _f(x) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _title(text: str, sub: str = "") -> dict:
    return {"text": text, "subtext": sub, "left": "center",
            "textStyle": {"fontSize": 12, "fontWeight": "normal"}, "subtextStyle": {"fontSize": 10}}


def _base(title: str, xname: str, yname: str, sub: str = "", xtype: str = "value", ytype: str = "value") -> dict:
    return {
        "title": _title(title, sub),
        "grid": {"left": 60, "right": 20, "top": 60 if sub else 40, "bottom": 40},
        "tooltip": {"trigger": "item"},
        "xAxis": {"type": xtype, "name": xname, "nameLocation": "middle", "nameGap": 24, "scale": True,
                  "axisLabel": {"fontSize": 9}},
        "yAxis": {"type": ytype, "name": yname, "nameLocation": "middle", "nameGap": 44, "scale": True,
                  "axisLabel": {"fontSize": 9}},
        "animation": False,
    }


def _agreement(run: GPRun, tol: float = 1e-3) -> str:
    """How many restarts end within ``tol`` (relative, at least 1e-3 absolute) of the best loss."""
    losses = [_f(r.get("loss")) for r in run.restarts]
    ok = [v for v in losses if v is not None]
    if not ok:
        return "-"
    best = min(ok)
    k = sum(1 for v in ok if v - best <= max(tol, tol * abs(best)))
    return f"{k} of {len(losses)}"


BOX_GROUPS = ("Test scores", "Training", "Cost of recording")
_COST_WORDS = ("logging", "recording", "logged", "run file", "kernel flow")
_TEST_WORDS = ("test", "rrmse", "nis", "coverage", "z-score", "r²", "nlpd", "rmse", "ncrps")


def box_group(label: str) -> str:
    """Which group a summary box goes in (by its label, so fold summaries and old layouts sort too)."""
    lab = label.lower()
    if any(w in lab for w in _COST_WORDS):
        return "Cost of recording"
    if any(w in lab for w in _TEST_WORDS):
        return "Test scores"
    return "Training"


def summary_rows(run: GPRun) -> list[tuple[str, str]]:
    """(label, value) pairs for the summary cards."""
    m = run.test_metrics
    sel = run.restarts[run.selected] if run.selected is not None else {}
    n_fail = sum(1 for r in run.restarts if r.get("error"))
    rows = [
        ("Selected restart", f"#{run.selected} of {run.n_restarts}" + (f" ({n_fail} failed)" if n_fail else "")),
        ("Training loss", f"{sel.get('loss'):.4g}" if sel.get("loss") is not None else "-"),
        ("Iterations", str(sel.get("n_iter", "-"))),
        ("Restarts reaching the best loss", _agreement(run)),
        ("Train time", f"{run.train_time_s:.1f} s" if run.train_time_s else "-"),
    ]
    timing = run.manifest.get("timing") or {}
    if timing.get("fit_s"):
        rows.append(("Optimizer time (all restarts)", f"{timing['fit_s']:.2f} s"))
        share = timing.get("record_share")
        rows.append(("Recording time (not training)",
                     f"{timing.get('record_s', 0):.2f} s" + (f" ({share:.0%})" if share is not None else "")))
    log = run.log_info
    if log.get("log_s") is not None:
        parts = [f"{lab} {log[k]:.1f} s" for lab, k in (("test curves", "test_curve_s"), ("kernel flow", "kflow_s"))
                 if log.get(k)]
        rows.append(("Logging time (record + save)", f"{log['log_s']:.1f} s"
                     + (f" (saving {log['save_s']:.1f} s" + "".join(f", {p}" for p in parts) + ")"
                        if log.get("save_s") is not None else "")))
    if log.get("n_logged") is not None:
        rows.append(("Logged iterations", f"{log['n_logged']}" + (f" (every {log['record_every']})"
                                                                   if log.get("record_every") else "")))
    rows.append(("Run file", f"{log['gprun_bytes'] / 1024:.0f} KB"))
    if sel.get("kflow_rho") is not None and _kf_shown():
        rows.append(("Kernel flow ρ (train data)", f"{sel['kflow_rho']:.4g}"))
    for key, label, fmt in (("rrmse", "Test RRMSE", ".4g"), ("nis", "Test NIS", ".4g"),
                            ("rmse", "Test RMSE", ".4g"), ("r2", "Test R²", ".4f"), ("nlpd", "Test NLPD", ".4g"),
                            ("coverage95", "95% interval coverage", ".0%"), ("z_std", "Std of z-scores", ".3g")):
        if m.get(key) is not None:
            rows.append((label, format(m[key], fmt)))
    return rows


def _is_sel(run, r: int) -> bool:
    """The selected restart (or, for several folds at once, any fold's selected restart)."""
    chosen = getattr(run, "selected_set", None)
    return r in chosen if chosen is not None else r == run.selected


def _sel_note(run) -> str:
    if getattr(run, "selected_set", None) is None:
        return "red = selected restart"
    return ("colours per fold: square = its restarts, line = its pick"
            if getattr(run, "distinct_folds", False) else "red = each fold's pick")


def dot_style(n: int, base: float = 7.0, alpha: float = 0.7) -> tuple[float, float]:
    """(symbol size, opacity) for a scatter of ``n`` points: smaller and more see-through as points crowd.

    ~7 px and 0.7 opacity up to ~100 points; ~4 px at 1,000; ~2 px and 0.2 opacity for tens of thousands."""
    n = max(int(n), 1)
    size = min(base, max(1.5, base / max(n / 100.0, 1.0) ** 0.25))
    opacity = min(alpha, max(0.2, alpha * (100.0 / n) ** 0.35)) if n > 100 else alpha
    return round(size, 2), round(opacity, 3)


def _main_color(run, r: int) -> str:
    return run.main_color(r) if hasattr(run, "main_color") else OTHER


def _restart_color(run: GPRun, r: int) -> str:
    if run.restarts[r].get("error"):
        return FAILED
    if _is_sel(run, r):
        return run.highlight_color(r) if hasattr(run, "highlight_color") else SELECTED
    return _main_color(run, r)


def fold_legend(opt: dict, run) -> dict:
    """Several folds in different colours: a legend entry per fold (main-colour square on a highlight-colour line)."""
    if not getattr(run, "distinct_folds", False) or not opt.get("series"):
        return opt
    names = []
    for fold, (main, hi) in zip(run.folds, run.pairs):
        name = f"fold {fold}"
        names.append(name)
        opt["series"].append({"name": name, "type": "line", "data": [], "symbol": "rect", "symbolSize": 9,
                              "lineStyle": {"color": hi, "width": 3}, "itemStyle": {"color": main}})
    legend = opt.get("legend")
    if isinstance(legend, dict) and legend.get("data"):
        legend["data"] = list(legend["data"]) + names
    else:
        top = int(opt.setdefault("grid", {}).get("top", 60))
        opt["grid"]["top"] = top + 18
        opt["legend"] = {"data": names, "top": top - 4, "left": "center", "textStyle": {"fontSize": 10},
                         "itemWidth": 22, "itemHeight": 10}
    return opt


PLOT_POINTS = 400  # per restart line: long histories are thinned for drawing (the .gprun keeps every point)


def _thin(n: int, k: int = PLOT_POINTS) -> slice | np.ndarray:
    """Indices to draw of a line with ``n`` points: all, or ``k`` evenly spaced ones plus the last."""
    if n <= k:
        return slice(None)
    return np.unique(np.r_[np.linspace(0, n - 1, k).astype(int), n - 1])


def loss_chart(run: GPRun) -> dict:
    """Training loss against iteration, one line per restart; the selected one in red."""
    finals = [_f(r.get("loss")) for r in run.restarts]
    best = min([v for v in finals if v is not None], default=0.0)
    per_fold = hasattr(run, "best_loss")  # several folds: each against its own fold's best
    sub = (f"each fold against its own best; {_sel_note(run)}" if per_fold
           else f"best final loss {best:.4g}; {_sel_note(run)}")
    opt = _base("Training loss above the best restart's final loss", "iteration", "loss - best (log scale)",
                sub=sub, ytype="log")
    opt["tooltip"] = {"trigger": "item", "formatter": "{a}"}
    series = []
    for r in range(run.n_restarts):
        it, loss, _ = run.trace(r)
        if len(it) == 0:
            continue
        sel = _is_sel(run, r)
        b = run.best_loss(r) if per_fold else best
        gap = np.maximum(loss.astype(float) - b, 1e-6)  # log axis: the selected run ends at 1e-6
        keep = _thin(len(it))
        series.append({"name": f"restart {r}", "type": "line", "showSymbol": False, "z": 3 if sel else 2,
                       "data": [[int(a), _f(b)] for a, b in zip(it[keep], gap[keep])],
                       "lineStyle": {"width": 2.5 if sel else 1, "color": _restart_color(run, r),
                                     "opacity": 1 if sel else 0.45},
                       "itemStyle": {"color": _restart_color(run, r)}})
    opt["series"] = series
    return opt


def test_curve_chart(run: GPRun, metric: str = "rrmse") -> Optional[dict]:
    """A test metric against iteration, one line per restart (scored after training)."""
    if not hasattr(run, "test_curve") or "test_curve_offsets" not in run:
        return None
    name = metric.upper()
    sub = f"{getattr(run, 'test_curve_note', 'scored after training')}; {_sel_note(run)}"
    opt = _base(f"Test {name} vs iteration", "iteration", f"test {name} (log scale)", sub=sub, ytype="log")
    opt["tooltip"] = {"trigger": "item", "formatter": "{a}"}
    series = []
    for r in range(run.n_restarts):
        it, val = run.test_curve(r, metric)
        pts = [[int(a), _f(b)] for a, b in zip(it, val) if _f(b) is not None and _f(b) > 0]
        if not pts:
            continue
        sel = _is_sel(run, r)
        series.append({"name": f"restart {r}", "type": "line", "showSymbol": len(pts) < 12, "z": 3 if sel else 2,
                       "data": pts, "lineStyle": {"width": 2.5 if sel else 1, "color": _restart_color(run, r),
                                                  "opacity": 1 if sel else 0.45},
                       "itemStyle": {"color": _restart_color(run, r)}})
    if not series:
        return None
    opt["series"] = series
    return opt


def _kf_shown() -> bool:
    from .capabilities import KERNEL_FLOWS

    return KERNEL_FLOWS


def kflow_chart(run: GPRun) -> Optional[dict]:
    """Kernel flow ρ against iteration, one line per restart (training data only: deployment view too)."""
    if not hasattr(run, "kflow_curve") or "kflow_curve_offsets" not in run:
        return None
    opt = _base("Kernel flow ρ vs iteration (training data)", "iteration", "ρ",
                sub=_sel_note(run) + " · fixed random halves (a Kernel Flows variant)")
    opt["tooltip"] = {"trigger": "item", "formatter": "{a}"}
    series = []
    for r in range(run.n_restarts):
        it, val = run.kflow_curve(r)
        pts = [[int(a), _f(b)] for a, b in zip(it, val) if _f(b) is not None]
        if not pts:
            continue
        sel = _is_sel(run, r)
        series.append({"name": f"restart {r}", "type": "line", "showSymbol": len(pts) < 12, "z": 3 if sel else 2,
                       "data": pts, "lineStyle": {"width": 2.5 if sel else 1, "color": _restart_color(run, r),
                                                  "opacity": 1 if sel else 0.45},
                       "itemStyle": {"color": _restart_color(run, r)}})
    if not series:
        return None
    opt["series"] = series
    return opt


def trajectory_chart(run: GPRun, hyper: int) -> dict:
    """One hyperparameter against iteration for every restart, starting point marked."""
    label = run.hyper_labels[hyper]
    opt = _base(label, "iteration", "value", sub=f"circles = starting values, {_sel_note(run)}")
    series = []
    starts = []
    for r in range(run.n_restarts):
        it, _, theta = run.trace(r)
        sel = _is_sel(run, r)
        if len(it):
            keep = _thin(len(it))
            series.append({"name": f"restart {r}", "type": "line", "showSymbol": False, "z": 3 if sel else 2,
                           "data": [[int(a), _f(b)] for a, b in zip(it[keep], theta[keep, hyper])],
                           "lineStyle": {"width": 2.5 if sel else 1, "color": _restart_color(run, r),
                                         "opacity": 1 if sel else 0.45}})
        v0 = _f(run["theta_init"][r, hyper])
        if v0 is not None:
            starts.append({"value": [0, v0], "itemStyle": {"color": _restart_color(run, r)}})
    series.append({"name": "start", "type": "scatter", "symbolSize": 6, "data": starts})
    opt["series"] = series
    return opt


FINALS_STYLES = {"strip": "Dots (every value)", "box": "Box and whisker", "violin": "Violin",
                 "meanstd": "Mean ± std"}


def _tukey_keep(v: np.ndarray) -> np.ndarray:
    """True for values inside 1.5 IQR of the quartiles (Tukey's fences)."""
    if v.size < 4:
        return np.ones(v.shape, bool)
    q1, q3 = np.percentile(v, [25, 75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return (v >= lo) & (v <= hi)


def _kde(v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian kernel density (Silverman's bandwidth), scaled to a peak of 1."""
    sd = float(np.std(v)) if v.size > 1 else 0.0
    bw = 1.06 * sd * v.size ** (-0.2) if sd > 0 else max(abs(float(v.mean())) * 0.05, 1e-3)
    d = np.exp(-0.5 * ((grid[:, None] - v[None, :]) / bw) ** 2).sum(axis=1)
    return d / d.max() if d.max() > 0 else d


def finals_chart(run: GPRun, show: str = "all", style: str = "strip", outliers: bool = True,
                 yaxis: str = "shared") -> dict:
    """Final value of every hyperparameter across restarts (spread = how much restarts disagree).

    ``show``: "all" restarts or each fold's "chosen" restart only. ``style``: FINALS_STYLES. ``outliers`` False hides
    values outside Tukey's fences (1.5 IQR) per hyperparameter. ``yaxis`` "per": each hyperparameter scaled to its own
    min-max (labelled under its name), so one far-off column (e.g. the mean constant) no longer flattens the rest."""
    labels = run.hyper_labels
    th = np.asarray(run["theta_final"], dtype=float)
    rows = [r for r in range(th.shape[0]) if show != "chosen" or _is_sel(run, r)]
    cols, hidden = [], 0
    for j in range(th.shape[1]):
        pts = [(th[r, j], r) for r in rows if np.isfinite(th[r, j])]
        if not outliers and pts:
            keep = _tukey_keep(np.array([v for v, _ in pts]))
            hidden += int((~keep).sum())
            pts = [p for p, k in zip(pts, keep) if k]
        cols.append(pts)
    ranges = []
    for pts in cols:
        vals = [v for v, _ in pts]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        ranges.append((lo, hi if hi > lo else lo + 1.0))

    def y(j, v):
        if yaxis != "per":
            return v
        lo, hi = ranges[j]
        return (v - lo) / (hi - lo)

    names = [f"{lbl}\n[{ranges[j][0]:.3g}, {ranges[j][1]:.3g}]" if yaxis == "per" else lbl
             for j, lbl in enumerate(labels)]
    title = "Final hyperparameters of " + ("each chosen restart" if show == "chosen" else "every restart")
    notes = [_sel_note(run)]
    if hidden:
        notes.append(f"{hidden} outlier value(s) hidden (1.5 IQR)")
    if yaxis == "per":
        notes.append("each column scaled to its own [min, max]")
    opt = _base(title, "", "value (scaled per column)" if yaxis == "per" else "value", sub="; ".join(notes),
                xtype="category")
    opt["xAxis"].update(data=names, axisLabel={"fontSize": 9, "rotate": 0 if yaxis == "per" else 35, "interval": 0})
    opt["grid"]["bottom"] = 70 if yaxis == "per" else 110
    opt["tooltip"] = {"trigger": "item"}
    other, sel = [], []
    for j, pts in enumerate(cols):
        for v, r in pts:
            item = {"value": [j, _f(y(j, v)), r, _f(v)]}
            if _is_sel(run, r):
                sel.append({**item, "itemStyle": {"color": _restart_color(run, r)}})
            else:
                other.append({**item, "itemStyle": {"color": _main_color(run, r), "opacity": 0.5}})
    series = []
    if style == "box":
        data = []
        for j, pts in enumerate(cols):
            v = np.array([y(j, a) for a, _ in pts]) if pts else np.array([np.nan])
            data.append([_f(np.nanmin(v)), *[_f(q) for q in np.nanpercentile(v, [25, 50, 75])], _f(np.nanmax(v))])
        series.append({"name": "spread", "type": "boxplot", "data": data, "z": 1,
                       "itemStyle": {"color": "rgba(79,111,217,0.15)", "borderColor": OTHER}})
    elif style == "violin":
        polys = []
        for j, pts in enumerate(cols):
            v = np.array([y(j, a) for a, _ in pts])
            if v.size < 2:
                polys.append([])
                continue
            pad = 0.1 * (v.max() - v.min() or 1.0)
            grid = np.linspace(v.min() - pad, v.max() + pad, 60)
            w = 0.4 * _kde(v, grid)
            polys.append([[float(a), float(g)] for a, g in zip(w, grid)] + [[-float(a), float(g)] for a, g in
                                                                              zip(w[::-1], grid[::-1])])
        import json

        series.append({"name": "spread", "type": "custom", "z": 1, "data": [[j] for j in range(len(cols))],
                       ":renderItem": "(params, api) => { const P = " + json.dumps(polys) + "; "
                       "const i = params.dataIndex; const bw = api.size([1, 0])[0]; "
                       "const pts = P[i].map(p => { const q = api.coord([i, p[1]]); return [q[0] + p[0] * bw, q[1]]; }); "
                       "if (!pts.length) return; "
                       "return {type: 'polygon', shape: {points: pts}, style: {fill: 'rgba(79,111,217,0.18)', "
                       "stroke: '" + OTHER + "', lineWidth: 1}}; }"})
    elif style == "meanstd":
        means = []
        for j, pts in enumerate(cols):
            v = np.array([y(j, a) for a, _ in pts])
            if not v.size:
                continue
            m, sd = float(v.mean()), float(v.std())
            means.append([j, _f(m)])
            series.append({"type": "line", "data": [[j, _f(m - sd)], [j, _f(m + sd)]], "showSymbol": True,
                           "symbol": "path://M-1,0 L1,0", "symbolSize": [14, 2], "z": 1,
                           "lineStyle": {"color": OTHER, "width": 2}, "itemStyle": {"color": OTHER},
                           "tooltip": {"show": False}})
        series.append({"name": "mean ± std", "type": "scatter", "symbol": "diamond", "symbolSize": 10,
                       "data": means, "itemStyle": {"color": OTHER}, "z": 2})
    if style == "strip":
        series.append({"name": "other restarts", "type": "scatter", "symbolSize": dot_style(len(other))[0],
                       "data": other,
                       "itemStyle": {"color": OTHER, "opacity": 0.5}, "z": 2})
    series.append({"name": "selected", "type": "scatter", "symbolSize": 9, "data": sel,
                   "itemStyle": {"color": SELECTED}, "z": 3})
    opt["series"] = series
    return opt


def restart_test_chart(run: GPRun, metric: str = "rrmse") -> Optional[dict]:
    """Training loss (what selection uses) against a test metric (what we care about), per restart."""
    name = metric.upper()
    pts = [(r, _f(x.get("loss")), _f(x.get(f"test_{metric}"))) for r, x in enumerate(run.restarts)]
    pts = [p for p in pts if p[1] is not None and p[2] is not None]
    if len(pts) < 2:
        return None
    opt = _base(f"Does the lowest training loss give the best test {name}?", "final training loss",
                f"test {name}", sub=f"one point per restart; {_sel_note(run)} (lowest loss)")
    opt["tooltip"] = {"trigger": "item", "formatter": f"restart {{@[2]}}: loss {{@[0]}}, {name} {{@[1]}}"}
    pts = sorted(pts, key=lambda p: _is_sel(run, p[0]))  # chosen restarts drawn last, on top
    opt["series"] = [{"type": "scatter", "symbolSize": 9, "data": [
        {"value": [l, e, r], "symbolSize": 12 if _is_sel(run, r) else 8,
         "itemStyle": {"color": _restart_color(run, r), "opacity": 1.0 if _is_sel(run, r) else 0.55,
                       "borderColor": "#ffffff" if _is_sel(run, r) else None, "borderWidth": 1 if _is_sel(run, r) else 0}}
        for r, l, e in pts]}]
    return opt


def _parity_points(run) -> Optional[tuple]:
    """(true, predicted) test values of one run's selected model, original units; None when it has none."""
    if "y_test" not in run or run.selected is None or run["y_test"].size == 0:
        return None
    y = run["y_test"]
    pred = run.prediction("test_mean_original" if "test_mean_original" in run else "test_mean")
    ok = np.isfinite(pred) & np.isfinite(y)
    return (y[ok], pred[ok]) if ok.any() else None


def _parity_folds(run) -> Optional[dict]:
    """Several folds: every fold's test points in its main colour (see-through, so overlaps show), with a legend."""
    parts = []
    for i, (sub, fold) in enumerate(zip(run.runs, run.folds)):
        pts = _parity_points(sub)
        if pts is not None:
            parts.append((fold, run.pairs[i % len(run.pairs)][0] if getattr(run, "distinct_folds", False) else OTHER,
                          pts))
    if not parts:
        return None
    lo = float(min(min(y.min(), p.min()) for _, _, (y, p) in parts))
    hi = float(max(max(y.max(), p.max()) for _, _, (y, p) in parts))
    opt = _base("Test set: predicted against true", "true y", "predicted y",
                sub=f"each fold's selected model, original units ({len(parts)} folds)")
    size, alpha = dot_style(sum(len(y) for _, _, (y, _p) in parts), alpha=0.5)
    series = [{"name": f"fold {fold}", "type": "scatter", "symbolSize": size,
               "data": [[_f(a), _f(b)] for a, b in zip(y, p)], "itemStyle": {"color": color, "opacity": alpha}}
              for fold, color, (y, p) in parts]
    series.append({"type": "line", "data": [[lo, lo], [hi, hi]], "showSymbol": False,
                   "lineStyle": {"type": "dashed", "color": "#888"}, "tooltip": {"show": False}})
    opt["series"] = series
    top = int(opt["grid"].get("top", 60))
    opt["grid"]["top"] = top + 18
    opt["legend"] = {"data": [f"fold {f}" for f, _, _ in parts], "top": top - 4, "left": "center",
                     "textStyle": {"fontSize": 10}, "itemWidth": 12, "itemHeight": 10}
    return opt


def _interval_original(run, ok) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """The 95% predictive interval of the test points in original y units, or None when it cannot be told.

    The run keeps the mean and std in scaled units and the mean in original units; the scaled -> original map
    (the output transform, monotone) is read off the pairs the file holds (test means and test targets in both
    units), so log and other non-linear output transforms are handled too."""
    need = ("test_std", "test_mean", "test_mean_original", "y_test", "y_test_scaled")
    if any(n not in run for n in need):
        return None
    try:
        ms, sd = run.prediction("test_mean")[ok], run.prediction("test_std")[ok]
        mo = run.prediction("test_mean_original")[ok]
        xs = np.concatenate([ms, np.asarray(run["y_test_scaled"], float)[ok]])
        ys = np.concatenate([mo, np.asarray(run["y_test"], float)[ok]])
        good = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[good], ys[good]
        if xs.size < 2 or not np.isfinite(sd).all():
            return None
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        slope, icpt = np.polyfit(xs, ys, 1)
        if np.allclose(ys, slope * xs + icpt, rtol=1e-6, atol=1e-9 * max(1.0, float(np.abs(ys).max()))):
            f = lambda v: slope * v + icpt  # noqa: E731  linear transform (standardize, min-max): exact
        else:
            f = lambda v: np.interp(v, xs, ys)  # noqa: E731  monotone transform: read off the pairs
        lo, up = f(ms - 1.96 * sd), f(ms + 1.96 * sd)
        return np.minimum(lo, up), np.maximum(lo, up)
    except Exception:  # noqa: BLE001
        return None


def light_recording(run) -> bool:
    """True when the run was made with light recording (no test curves along the restarts)."""
    try:
        return (run.manifest.get("settings") or {}).get("RECORDING") == "light"
    except AttributeError:
        return False


def note_chart(title: str, text: str) -> dict:
    """An empty plot card with a short note in the middle (e.g. a plot this run did not record)."""
    return {"title": _title(title, ""), "animation": False, "xAxis": {"show": False}, "yAxis": {"show": False},
            "series": [], "graphic": [{"type": "text", "left": "center", "top": "middle",
                                       "style": {"text": text, "fontSize": 12, "fill": "#8a919c",
                                                 "width": 320, "overflow": "break", "textAlign": "center"}}]}


def parity_chart(run: GPRun) -> Optional[dict]:
    """Predicted against true test values (original units) with ±2σ bars where y is standardized-like."""
    if hasattr(run, "runs") and hasattr(run, "folds"):
        return _parity_folds(run)
    if "y_test" not in run or run.selected is None or run["y_test"].size == 0:
        return None
    y = run["y_test"]
    pred = run.prediction("test_mean_original" if "test_mean_original" in run else "test_mean")
    ok = np.isfinite(pred) & np.isfinite(y)
    if not ok.any():
        return None
    bars = _interval_original(run, ok)
    lo, hi = float(min(y[ok].min(), pred[ok].min())), float(max(y[ok].max(), pred[ok].max()))
    if bars is not None:
        lo, hi = min(lo, float(np.nanmin(bars[0]))), max(hi, float(np.nanmax(bars[1])))
    opt = _base("Test set: predicted against true", "true y", "predicted y",
                sub="selected model, original units" + (", bars = 95% interval" if bars is not None else ""))
    opt["series"] = ([] if bars is None else [
        {"type": "line", "showSymbol": False, "connectNulls": False, "silent": True, "tooltip": {"show": False},
         "lineStyle": {"color": OTHER, "opacity": 0.35, "width": 1},
         "data": [pt for a, l, u in zip(y[ok], bars[0], bars[1]) for pt in ([_f(a), _f(l)], [_f(a), _f(u)],
                                                                             [_f(a), "-"])]}]) + [
        {"type": "scatter", "symbolSize": dot_style(int(ok.sum()))[0],
         "data": [[_f(a), _f(b)] for a, b in zip(y[ok], pred[ok])],
         "itemStyle": {"color": OTHER, "opacity": dot_style(int(ok.sum()))[1]}},
        {"type": "line", "data": [[lo, lo], [hi, hi]], "showSymbol": False,
         "lineStyle": {"type": "dashed", "color": "#888"}, "tooltip": {"show": False}},
    ]
    return opt


def zscore_chart(run: GPRun) -> Optional[dict]:
    """Histogram of test z-scores (y - mean) / std against the standard normal a calibrated GP gives."""
    if "y_test_scaled" not in run or run.selected is None:
        return None
    z = (run["y_test_scaled"] - run.prediction("test_mean")) / np.maximum(run.prediction("test_std"), 1e-300)
    z = z[np.isfinite(z)]
    if z.size < 2:
        return None
    edges = np.linspace(-4, 4, 17)
    counts, _ = np.histogram(np.clip(z, -3.999, 3.999), bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    normal = [z.size * width * math.exp(-0.5 * c * c) / math.sqrt(2 * math.pi) for c in centres]
    opt = _base("Calibration: test z-scores", "z = (y - mean) / std", "count",
                sub="bars = model, line = what a well-calibrated GP gives", xtype="category")
    opt["xAxis"]["data"] = [f"{c:.1f}" for c in centres]
    opt["tooltip"] = {"trigger": "axis"}
    opt["series"] = [
        {"name": "test points", "type": "bar", "data": counts.tolist(), "itemStyle": {"color": OTHER},
         "barCategoryGap": "5%"},
        {"name": "standard normal", "type": "line", "data": [round(v, 3) for v in normal], "showSymbol": False,
         "smooth": True, "lineStyle": {"color": SELECTED}},
    ]
    return opt


def fit_1d_chart(run: GPRun) -> Optional[dict]:
    """1D models: the fitted mean with its 95% band, the training points and the test points."""
    if "grid_x" not in run:
        return None
    gx = run["grid_x"]
    opt = _base("Fitted GP (1D)", "x (after input scaling)", "y", sub="line = mean, band = 95% interval")
    opt["tooltip"] = {"trigger": "item"}
    lower, upper = run["grid_lower"], run["grid_upper"]
    series = [
        {"name": "lower", "type": "line", "data": [[_f(a), _f(b)] for a, b in zip(gx, lower)], "showSymbol": False,
         "lineStyle": {"opacity": 0}, "stack": "band", "tooltip": {"show": False}},
        {"name": "95% band", "type": "line", "data": [[_f(a), _f(h - l)] for a, l, h in zip(gx, lower, upper)],
         "showSymbol": False, "lineStyle": {"opacity": 0}, "stack": "band",
         "areaStyle": {"color": OTHER, "opacity": 0.18}, "tooltip": {"show": False}},
        {"name": "mean", "type": "line", "data": [[_f(a), _f(b)] for a, b in zip(gx, run["grid_mean"])],
         "showSymbol": False, "lineStyle": {"color": OTHER, "width": 2}},
    ]
    if "X_test" in run and "y_test" in run:
        size, alpha = dot_style(len(run["y_test"]), base=4.0, alpha=0.6)
        series.append({"name": "test", "type": "scatter", "symbolSize": size,
                       "data": [[_f(a), _f(b)] for a, b in zip(run["X_test"][:, 0], run["y_test"])],
                       "itemStyle": {"color": "#888", "opacity": alpha}})
    if "X_train" in run and "y_train_original" in run:
        series.append({"name": "train", "type": "scatter", "symbolSize": 8,
                       "data": [[_f(a), _f(b)] for a, b in zip(run["X_train"][:, 0], run["y_train_original"])],
                       "itemStyle": {"color": SELECTED}})
    opt["series"] = series
    opt["legend"] = {"data": ["mean", "train", "test"], "bottom": 0, "textStyle": {"fontSize": 10}}
    opt["grid"]["bottom"] = 56
    opt["xAxis"]["nameGap"] = 20
    return opt
