"""Zoom controls for every Cartesian ECharts plot: one helper, ``add_zoom(opt)``, used wherever a chart is drawn.

The plot's toolbox (top right) gets:

* **Box zoom** (magnifier): click it, then drag a box over the plot to zoom into it (x and y). Its second
  icon undoes the last zoom.
* **Zoom in** / **Zoom out**: halve / double the visible window around its centre, on every zoomable axis.
* **Reset view**: back to the full range of every axis.
* **Save as PNG** (kept).

Ctrl + mouse wheel zooms at the pointer and dragging the plot pans it (``inside`` dataZoom), along linear axes:
ECharts would zoom a log axis linearly in its values (all the zoom ends up in the top decade), so log axes zoom with
the box and the buttons only, which work in log space. A plain mouse wheel still scrolls the page (``PAGE_JS``).
Lines and points are never dropped at the edges (``filterMode: "none"``), so a zoomed plot keeps whole curves.

A category x axis (bars, histograms) zooms like a value axis; a category y axis (rows of labels) never zooms. The
custom buttons are JavaScript functions sent with NiceGUI's ``":"`` option keys; ECharts calls them as
``onclick(ecModel, api, name, event)``.
"""

from __future__ import annotations

from typing import Optional

ZOOM_X, ZOOM_Y = "gp-zoom-x", "gp-zoom-y"  # ids of the inside (Ctrl + wheel / drag to pan) dataZoom components
ZOOM_STEP = 2.0  # Zoom in / out: the visible window shrinks / grows by this factor
MIN_WINDOW = 0.5  # the smallest window Zoom in goes to, in % of the full range

# Icons (stroked paths, 24 x 24): magnifier with + / -, and four corners (fit the whole plot).
ICON_IN = "path://M10,3a7,7 0 1,0 0.01,0ZM15,15L21,21M7,10H13M10,7V13"
ICON_OUT = "path://M10,3a7,7 0 1,0 0.01,0ZM15,15L21,21M7,10H13"
ICON_RESET = "path://M3,9V3H9M15,3H21V9M21,15V21H15M9,21H3V15"

# Shrink (f < 1) or grow (f > 1) every dataZoom window around its centre, kept inside the full range. ECharts keeps
# a window as a percentage that is linear in the data values (and rounds small values away), so on a log axis the
# window is scaled in log space, around its centre on the plot, and sent as values.
_SCALE_JS = """function (ecModel, api) {
  var f = %s, minW = %s, batch = [];
  ecModel.eachComponent('dataZoom', function (m) {
    var proxy = m.findRepresentativeAxisProxy && m.findRepresentativeAxisProxy();
    var w = proxy && proxy.getWindow && proxy.getWindow();
    var r = w ? w.percent : m.getPercentRange(), v = w ? w.value : null;
    if (!r) { return; }
    var span = r[1] - r[0];
    if (v && proxy.getAxisModel().get('type') === 'log' && span > 1e-9 && v[0] > 0 && v[1] > v[0]) {
      var lo = v[0] - r[0] / span * (v[1] - v[0]), hi = lo + 100 / span * (v[1] - v[0]);
      if (lo > 0) {
        var L0 = Math.log(v[0]), L1 = Math.log(v[1]), Llo = Math.log(lo), Lhi = Math.log(hi);
        var c = (L0 + L1) / 2, h = Math.min((Lhi - Llo) / 2, Math.max((Lhi - Llo) * minW / 200, (L1 - L0) / 2 * f));
        var a = c - h, b = c + h;
        if (a < Llo) { b += Llo - a; a = Llo; }
        if (b > Lhi) { a -= b - Lhi; b = Lhi; }
        batch.push({dataZoomId: m.id, startValue: Math.exp(Math.max(a, Llo)), endValue: Math.exp(b)});
        return;
      }
    }
    var c2 = (r[0] + r[1]) / 2, h2 = Math.min(50, Math.max(minW / 2, span / 2 * f));
    var s = c2 - h2, e = c2 + h2;
    if (s < 0) { e -= s; s = 0; }
    if (e > 100) { s -= e - 100; e = 100; }
    batch.push({dataZoomId: m.id, start: Math.max(0, s), end: Math.min(100, e)});
  });
  if (batch.length) { api.dispatchAction({type: 'dataZoom', batch: batch}); }
}"""
_RESET_JS = """function (ecModel, api) {
  var batch = [];
  ecModel.eachComponent('dataZoom', function (m) { batch.push({dataZoomId: m.id, start: 0, end: 100}); });
  if (batch.length) { api.dispatchAction({type: 'dataZoom', batch: batch}); }
}"""


# Page script (once per page, in the head). ECharts' inside dataZoom takes every mouse wheel over the plot area,
# even with zoomOnMouseWheel "ctrl", so a plain wheel would not scroll the page there. A plain wheel is kept from
# reaching the charts (capture phase, at the document), so the page scrolls; Ctrl + wheel still goes to the chart.
PAGE_JS = """<script>
(() => {
  if (window.__gpChartZoom) return;
  window.__gpChartZoom = true;
  document.addEventListener('wheel', (e) => {
    if (!e.ctrlKey && e.target && e.target.closest && e.target.closest('[_echarts_instance_]')) e.stopPropagation();
  }, {capture: true});
})();
</script>"""


def _axis_types(axis) -> list[str]:
    axes = axis if isinstance(axis, list) else [axis] if isinstance(axis, dict) else []
    return [str((a or {}).get("type", "value")) for a in axes]


def zoom_axes(opt: dict) -> tuple[bool, bool]:
    """(zoom along x, zoom along y): Cartesian plots only. A category y axis (rows of labels) never zooms; a
    category x axis (bars, histograms) does, unless y is a category axis too."""
    if not isinstance(opt, dict) or "xAxis" not in opt or "yAxis" not in opt:
        return False, False
    xs, ys = _axis_types(opt["xAxis"]), _axis_types(opt["yAxis"])
    y_ok = bool(ys) and "category" not in ys
    x_ok = bool(xs) and ("category" not in xs or y_ok)
    return x_ok, y_ok


def add_zoom(opt: dict, toolbox: Optional[dict] = None) -> dict:
    """``opt`` (changed in place and returned) with the zoom toolbox, Ctrl + wheel zoom and drag to pan.

    ``toolbox``: where the toolbox sits (``right`` / ``top`` / ``itemSize``); an existing toolbox's place and its
    other features (such as Save as PNG) are kept. Plots without x and y axes are returned unchanged.
    """
    zx, zy = zoom_axes(opt)
    if not (zx or zy):
        return opt
    tb = opt.get("toolbox") if isinstance(opt.get("toolbox"), dict) else {}
    tb = {"right": 10, "top": 0, "itemSize": 12, "itemGap": 8, **tb, **(toolbox or {})}
    feats = dict(tb.get("feature") or {})
    zoom = {"filterMode": "none", "title": {"zoom": "Box zoom: click, then drag a box over the plot",
                                            "back": "Undo the last zoom"}}
    if not zx:
        zoom["xAxisIndex"] = False
    if not zy:
        zoom["yAxisIndex"] = False
    feats["dataZoom"] = zoom
    feats["myZoomIn"] = {"show": True, "title": "Zoom in (x2)", "icon": ICON_IN,
                         ":onclick": _SCALE_JS % (1 / ZOOM_STEP, MIN_WINDOW)}
    feats["myZoomOut"] = {"show": True, "title": "Zoom out (x2)", "icon": ICON_OUT,
                          ":onclick": _SCALE_JS % (ZOOM_STEP, MIN_WINDOW)}
    feats["myResetView"] = {"show": True, "title": "Reset view (full range)", "icon": ICON_RESET,
                            ":onclick": _RESET_JS}
    save = feats.pop("saveAsImage", None)
    if save is not None:  # keep Save as PNG last
        feats["saveAsImage"] = save
    tb["feature"] = feats
    opt["toolbox"] = tb
    inside = {"type": "inside", "filterMode": "none", "zoomOnMouseWheel": "ctrl", "moveOnMouseWheel": False,
              "moveOnMouseMove": True, "preventDefaultMouseMove": True}
    dz = [d for d in (opt.get("dataZoom") or []) if isinstance(d, dict) and d.get("id") not in (ZOOM_X, ZOOM_Y)] \
        if isinstance(opt.get("dataZoom"), list) else []
    off = {"zoomOnMouseWheel": False, "moveOnMouseMove": False}  # log axis: kept only to hold its zoom window
    if zx:
        dz.append({**inside, "id": ZOOM_X, "xAxisIndex": "all", **(off if "log" in _axis_types(opt["xAxis"]) else {})})
    if zy:
        dz.append({**inside, "id": ZOOM_Y, "yAxisIndex": "all", **(off if "log" in _axis_types(opt["yAxis"]) else {})})
    opt["dataZoom"] = dz
    return opt


def without_zoom_state(opt: dict) -> dict:
    """A copy of ``opt`` without its toolbox and dataZoom, for a live update ECharts merges into the chart: the
    chart keeps the zoom the user set (an option with dataZoom in it would put the range back)."""
    return {k: v for k, v in opt.items() if k not in ("toolbox", "dataZoom")}


def with_zoom_range(opt: dict, ranges: Optional[dict]) -> dict:
    """``opt`` with the user's last zoom (``ranges``: dataZoom id -> [startValue, endValue]) put back into its
    inside dataZoom components, for an update that redraws the chart from scratch."""
    for d in opt.get("dataZoom") or []:
        r = (ranges or {}).get(d.get("id"))
        if r is not None and len(r) == 2 and all(isinstance(v, (int, float)) for v in r):
            d["startValue"], d["endValue"] = r[0], r[1]
    return opt


# JavaScript that reads a chart's zoom: [[id, start %, end %, startValue, endValue], ...] of the inside dataZooms.
def read_zoom_js(element_id: int) -> str:
    return (f"(() => {{ const c = getElement({element_id})?.chart; if (!c) return null;"
            " return c.getModel().findComponents({mainType: 'dataZoom'})"
            f".filter(m => m.id === '{ZOOM_X}' || m.id === '{ZOOM_Y}')"
            " .map(m => [m.id, ...m.getPercentRange(), ...m.getValueRange()]); })()")


def ranges_from(rows) -> dict:
    """Zoom windows worth keeping from ``read_zoom_js`` rows: id -> [startValue, endValue] (full range: none)."""
    out = {}
    for row in rows or []:
        try:
            zid, s, e, v0, v1 = row
        except (TypeError, ValueError):
            continue
        if isinstance(s, (int, float)) and isinstance(e, (int, float)) and (s > 0.01 or e < 99.99):
            out[str(zid)] = [float(v0), float(v1)]
    return out
