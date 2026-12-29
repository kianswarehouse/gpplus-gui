"""Draw a second run over the Training view's plots, to compare two experiments by eye.

The other run adds only what compares cleanly: its selected restart's line on the plots against iteration
(loss, test RRMSE / NIS, hyperparameter trajectories), its test points on the predicted-vs-true and
per-restart test plots, its fitted mean on the 1D fit, its z-score counts on the calibration plot and its
selected restart's final values. Everything it adds is near black, dashed or hollow, and a legend names both runs.
"""

from __future__ import annotations

import copy
from typing import Optional

COLOR = "#1f2937"  # near black: apart from the run's own blue / red and every fold colour (multirun.FOLD_COLORS)
THIS = "#d9534f"  # the run on show: its selected restart (trainviz.SELECTED)
ON_ITERATION = ("loss", "rrmse_vs_iter", "nis_vs_iter", "kflow")
HYPER = "hyper:"


def _selected_lines(opt: dict) -> list[dict]:
    """The selected restart's lines (drawn on top, z = 3), or the first line when none is marked."""
    lines = [s for s in opt.get("series", []) if s.get("type") == "line"]
    sel = [s for s in lines if s.get("z") == 3]
    return sel or lines[:1]


def _dashed(s: dict, name: str) -> dict:
    s = copy.deepcopy(s)
    s.update(name=name, z=4, showSymbol=False)
    s["lineStyle"] = {"type": "dashed", "width": 2, "color": COLOR, "opacity": 0.9}
    s["itemStyle"] = {"color": COLOR}
    s.pop("areaStyle", None)
    s.pop("stack", None)
    return s


def _hollow(s: dict, name: str) -> dict:
    s = copy.deepcopy(s)
    data = [d["value"] if isinstance(d, dict) and "value" in d else d for d in s.get("data", [])]
    s.update(name=name, z=4, data=data, symbol="emptyCircle", symbolSize=6)
    s["itemStyle"] = {"color": COLOR, "borderColor": COLOR, "opacity": 0.65}
    return s


def added_series(key: str, base: dict, other: dict, name: str) -> list[dict]:
    """The series of ``other`` to draw on ``base`` (same plot key, two runs). Empty when they do not compare."""
    if key in ON_ITERATION or key.startswith(HYPER):
        return [_dashed(s, name) for s in _selected_lines(other)]
    if key == "parity":
        pts = [s for s in other.get("series", []) if s.get("type") == "scatter"][:1]
        return [_hollow(s, name) for s in pts]
    if key in ("rrmse_vs_loss", "nis_vs_loss"):
        return [_hollow(s, name) for s in other.get("series", []) if s.get("type") == "scatter"]
    if key == "fit1d":
        return [_dashed(s, name) for s in other.get("series", []) if s.get("name") == "mean"]
    if key == "zscore":
        if base.get("xAxis", {}).get("data") != other.get("xAxis", {}).get("data"):
            return []
        bars = [s for s in other.get("series", []) if s.get("type") == "bar"][:1]
        return [{**_dashed({**s, "type": "line"}, name), "step": "middle"} for s in bars]
    if key == "finals":
        if base.get("xAxis", {}).get("data") != other.get("xAxis", {}).get("data"):
            return []  # different hyperparameters: no shared x axis
        sel = [s for s in other.get("series", []) if s.get("name") == "selected"]
        return [_hollow(s, name) for s in sel]
    return []


def apply(charts: dict[str, dict], other: dict[str, dict], name: str, this: str = "this run") -> dict[str, dict]:
    """Copies of ``charts`` with ``other``'s series added where the two compare, and a legend naming both runs
    (``this``: the run on show, drawn as before)."""
    out = {}
    for key, opt in charts.items():
        extra = added_series(key, opt, other[key], name) if key in other else []
        if not extra:
            out[key] = opt
            continue
        new = copy.deepcopy(opt)
        marker = {"name": this, "type": "line", "data": [], "lineStyle": {"color": THIS, "width": 2.5},
                  "itemStyle": {"color": THIS}}  # no points: only names the run on show in the legend
        new["series"] = list(new.get("series", [])) + [marker] + extra
        legend = new.get("legend")
        if isinstance(legend, dict) and legend.get("data"):
            legend["data"] = list(legend["data"]) + [this, name]
        else:
            grid = new.setdefault("grid", {})
            top = int(grid.get("top", 60))
            grid["top"] = top + 18  # room for the legend between the (sub)title and the plot
            new["legend"] = {"data": [this, name], "top": top - 4, "left": "center", "textStyle": {"fontSize": 10},
                             "itemWidth": 22, "itemHeight": 10}
        out[key] = new
    return out


def label(rec: Optional[dict]) -> str:
    """Legend name of an overlaid run: 'run 19:29:03 (σ² × Matern)'."""
    if not rec:
        return "other run"
    model = rec.get("model") or "edited script"
    return f"run {rec.get('time', '')} ({model})"
