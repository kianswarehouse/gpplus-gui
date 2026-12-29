"""Plot style: master defaults for every Training-view plot, and per-plot overrides (the plot's gear).

``apply(opt, style)`` restyles a finished ECharts option, so every chart builder stays as it is:
restart lines (z 2 = other restarts, z 3 = chosen) get the line widths and type; scatter points get the dot size
and opacity scales (chosen points, the larger ones drawn on top, keep their own scale); fonts scale with the
zoom; one-run colours (blue / red) can be replaced per plot. A save-as-image button exports the plot as drawn, and the
zoom buttons (box zoom, zoom in / out, reset view; ``chartzoom``) zoom it.
"""

from __future__ import annotations

import copy
from typing import Optional

from . import chartzoom
from .trainviz import OTHER, SELECTED

# name -> (label, choices, default). "" in a per-plot override means "use the master default".
FIELDS: dict[str, tuple[str, dict, object]] = {
    "other_width": ("Line width: other restarts", {0.5: "0.5", 1.0: "1", 1.5: "1.5", 2.0: "2", 3.0: "3"}, 1.0),
    "sel_width": ("Line width: chosen restart", {1.5: "1.5", 2.5: "2.5", 3.5: "3.5", 5.0: "5"}, 2.5),
    "line_type": ("Line type", {"solid": "Solid", "dashed": "Dashed", "dotted": "Dotted"}, "solid"),
    "dot_scale": ("Dot size: other points", {0.5: "50%", 0.75: "75%", 1.0: "100%", 1.5: "150%", 2.0: "200%"}, 1.0),
    "sel_dot_scale": ("Dot size: chosen points", {0.75: "75%", 1.0: "100%", 1.5: "150%", 2.0: "200%"}, 1.0),
    "opacity_scale": ("Opacity: other restarts / points", {0.5: "50%", 0.75: "75%", 1.0: "100%", 1.25: "125%",
                                                           1.5: "150%"}, 1.0),
    "font_scale": ("Text size (zoom)", {0.75: "75%", 1.0: "100%", 1.25: "125%", 1.5: "150%", 2.0: "200%"}, 1.0),
    "height": ("Plot height", {"S": "Small", "M": "Medium", "L": "Large", "XL": "Extra large", "auto": "Auto"},
               "auto"),
    "main_color": ("Main colour (one run)", None, ""),
    "hi_color": ("Highlight colour (one run)", None, ""),
}
HEIGHTS = {"S": 220, "M": 288, "L": 384, "XL": 520}
MIN_PX, MAX_PX = 120, 1600  # a height dragged to a number of pixels (the plot's bottom edge) stays in this range


def defaults() -> dict:
    return {k: v[2] for k, v in FIELDS.items()}


def clean(style: Optional[dict], allow_default: bool = False) -> dict:
    """Known fields with valid values (``allow_default``: keep "" = use the master default)."""
    out = {}
    for k, v in (style or {}).items():
        if k not in FIELDS:
            continue
        choices = FIELDS[k][1]
        if v == "" and (allow_default or choices is None):
            out[k] = ""
        elif k == "height" and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = max(MIN_PX, min(MAX_PX, int(v)))  # dragged to this many pixels
        elif choices is None and isinstance(v, str) and v.startswith("#"):
            out[k] = v
        elif choices is not None:
            for c in choices:
                if c == v or (isinstance(c, float) and isinstance(v, (int, float)) and abs(c - float(v)) < 1e-9):
                    out[k] = c
    return out


def effective(master: Optional[dict], override: Optional[dict]) -> dict:
    s = defaults()
    s.update({k: v for k, v in clean(master).items() if v != ""})
    s.update({k: v for k, v in clean(override, allow_default=True).items() if v != ""})
    return s


def height_px(style: dict, span: int) -> int:
    """Chart height: the style's choice, else by width (wide plots taller)."""
    h = style.get("height", "auto")
    if isinstance(h, int) and not isinstance(h, bool):
        return h
    if h in HEIGHTS:
        return HEIGHTS[h]
    return 384 if span >= 8 else 288 if span >= 4 else 240


def _scale_font(d: dict, key: str, f: float, base: int) -> None:
    st = d.setdefault(key, {})
    st["fontSize"] = round(float(st.get("fontSize", base)) * f, 1)


def apply(opt: dict, style: dict) -> dict:
    """A restyled copy of a chart option."""
    if not opt:
        return opt
    o = copy.deepcopy(opt)
    recolor = {}
    if style.get("main_color"):
        recolor[OTHER.lower()] = style["main_color"]
    if style.get("hi_color"):
        recolor[SELECTED.lower()] = style["hi_color"]

    def col(c):
        return recolor.get(str(c).lower(), c) if isinstance(c, str) else c

    for s in o.get("series", []):
        if not s.get("data"):
            continue  # legend markers
        z = s.get("z")
        if s.get("type") == "line" and z in (2, 3):
            ls = s.setdefault("lineStyle", {})
            ls["width"] = style["sel_width"] if z == 3 else style["other_width"]
            ls["type"] = style["line_type"]
            if z == 2 and "opacity" in ls:
                ls["opacity"] = min(1.0, float(ls["opacity"]) * style["opacity_scale"])
            ls["color"] = col(ls.get("color"))
            if "itemStyle" in s:
                s["itemStyle"]["color"] = col(s["itemStyle"].get("color"))
        elif s.get("type") == "scatter":
            chosen_series = z == 3 or s.get("name") == "selected"
            if isinstance(s.get("symbolSize"), (int, float)):
                s["symbolSize"] = round(s["symbolSize"] * (style["sel_dot_scale"] if chosen_series
                                                            else style["dot_scale"]), 2)
            it = s.setdefault("itemStyle", {})
            it["color"] = col(it.get("color"))
            if not chosen_series and "opacity" in it:
                it["opacity"] = min(1.0, float(it["opacity"]) * style["opacity_scale"])
            for d in s["data"]:
                if not isinstance(d, dict):
                    continue
                dit = d.get("itemStyle") or {}
                chosen = chosen_series or float(dit.get("opacity", 0.0)) >= 1.0 or (
                    isinstance(d.get("symbolSize"), (int, float)) and d["symbolSize"] >= 11)
                if isinstance(d.get("symbolSize"), (int, float)):
                    d["symbolSize"] = round(d["symbolSize"] * (style["sel_dot_scale"] if chosen else style["dot_scale"]),
                                            2)
                if dit:
                    dit["color"] = col(dit.get("color"))
                    if not chosen and "opacity" in dit:
                        dit["opacity"] = min(1.0, float(dit["opacity"]) * style["opacity_scale"])
    f = float(style.get("font_scale", 1.0))
    if f != 1.0:
        t = o.setdefault("title", {})
        _scale_font(t, "textStyle", f, 12)
        _scale_font(t, "subtextStyle", f, 10)
        for ax in ("xAxis", "yAxis"):
            if isinstance(o.get(ax), dict):
                _scale_font(o[ax], "axisLabel", f, 9)
                _scale_font(o[ax], "nameTextStyle", f, 11)
        if isinstance(o.get("legend"), dict):
            _scale_font(o["legend"], "textStyle", f, 10)
        g = o.setdefault("grid", {})
        for side, base in (("left", 60), ("bottom", 40), ("top", 60)):
            if isinstance(g.get(side), (int, float)):
                g[side] = int(g[side] * (1 + 0.6 * (f - 1)))
    o["toolbox"] = {"right": 52, "top": 0, "itemSize": 12,
                    "feature": {"saveAsImage": {"pixelRatio": 2, "title": "Save as PNG"}}}
    o = chartzoom.add_zoom(o)
    if "dataZoom" in o and isinstance(o.get("title"), dict) and o["title"].get("text"):
        _below_toolbox(o)
    return o


TOOLBOX_ROW = 22  # px the title, legend and plot move down so a long centred title clears the zoom buttons


def _below_toolbox(o: dict) -> None:
    t = o["title"]
    if not isinstance(t.get("top"), (int, float)):
        t["top"] = 5 + TOOLBOX_ROW
    g = o.setdefault("grid", {})
    g["top"] = int(g.get("top", 60)) + TOOLBOX_ROW
    lg = o.get("legend")
    for leg in lg if isinstance(lg, list) else [lg]:
        if isinstance(leg, dict) and isinstance(leg.get("top"), (int, float)):
            leg["top"] += TOOLBOX_ROW
