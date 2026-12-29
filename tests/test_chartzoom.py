"""Zoom controls every Cartesian plot gets (chartzoom.add_zoom), and keeping a live plot's zoom across updates."""

import copy

from gpplus_gui import chartzoom, plotstyle


def _line(xtype="value", ytype="log"):
    return {"xAxis": {"type": xtype}, "yAxis": {"type": ytype}, "series": [{"type": "line", "data": [[0, 1]]}],
            "toolbox": {"right": 52, "feature": {"saveAsImage": {"title": "Save as PNG"}}}}


def test_add_zoom_toolbox_and_datazoom():
    o = chartzoom.add_zoom(_line(ytype="value"))
    feats = o["toolbox"]["feature"]
    assert list(feats) == ["dataZoom", "myZoomIn", "myZoomOut", "myResetView", "saveAsImage"]  # Save as PNG kept, last
    assert o["toolbox"]["right"] == 52  # an existing toolbox keeps its place
    assert feats["dataZoom"]["filterMode"] == "none" and "xAxisIndex" not in feats["dataZoom"]
    assert set(feats["dataZoom"]["title"]) == {"zoom", "back"}
    for name in ("myZoomIn", "myZoomOut", "myResetView"):
        assert feats[name]["title"] and feats[name]["icon"].startswith("path://")
        assert feats[name][":onclick"].lstrip().startswith("function (ecModel, api)")  # NiceGUI turns it into JS
    assert "dispatchAction" in feats["myResetView"][":onclick"] and "start: 0, end: 100" in feats["myResetView"][":onclick"]
    ids = {d["id"]: d for d in o["dataZoom"]}
    assert set(ids) == {chartzoom.ZOOM_X, chartzoom.ZOOM_Y}
    for d in ids.values():
        assert d["type"] == "inside" and d["zoomOnMouseWheel"] == "ctrl" and d["filterMode"] == "none"
    assert ids[chartzoom.ZOOM_X]["xAxisIndex"] == "all" and ids[chartzoom.ZOOM_Y]["yAxisIndex"] == "all"
    assert chartzoom.add_zoom(copy.deepcopy(o)) == o  # applying twice changes nothing
    log = chartzoom.add_zoom(_line())  # log y: box zoom and the buttons only (no linear Ctrl + wheel zoom)
    ly = {d["id"]: d for d in log["dataZoom"]}[chartzoom.ZOOM_Y]
    assert ly["zoomOnMouseWheel"] is False and ly["moveOnMouseMove"] is False
    assert "yAxisIndex" not in log["toolbox"]["feature"]["dataZoom"]
    assert "Math.log" in log["toolbox"]["feature"]["myZoomIn"][":onclick"]  # buttons zoom log axes in log space


def test_zoom_axes_by_axis_type():
    o = chartzoom.add_zoom(_line("category", "value"))  # bars: x zooms like a value axis
    assert {d["id"] for d in o["dataZoom"]} == {chartzoom.ZOOM_X, chartzoom.ZOOM_Y}
    o = chartzoom.add_zoom(_line("log", "category"))  # rows of labels: never along y
    assert [(d["id"], d["zoomOnMouseWheel"]) for d in o["dataZoom"]] == [(chartzoom.ZOOM_X, False)]  # log x
    assert o["toolbox"]["feature"]["dataZoom"]["yAxisIndex"] is False
    assert chartzoom.zoom_axes(_line("category", "category")) == (False, False)
    pie = {"series": [{"type": "pie", "data": [1]}]}
    assert chartzoom.add_zoom(dict(pie)) == pie  # not Cartesian: unchanged


def test_plotstyle_apply_adds_zoom():
    o = plotstyle.apply(_line(), plotstyle.defaults())
    assert "myZoomIn" in o["toolbox"]["feature"] and "saveAsImage" in o["toolbox"]["feature"]
    assert len(o["dataZoom"]) == 2


def test_live_zoom_kept():
    o = chartzoom.add_zoom(_line(ytype="value"))
    merged = chartzoom.without_zoom_state(o)
    assert "dataZoom" not in merged and "toolbox" not in merged and merged["series"] == o["series"]
    rows = [[chartzoom.ZOOM_X, 10.0, 40.0, 5.0, 20.0], [chartzoom.ZOOM_Y, 0.0, 100.0, 0.1, 9.0], ["bad"]]
    ranges = chartzoom.ranges_from(rows)
    assert ranges == {chartzoom.ZOOM_X: [5.0, 20.0]}  # the full-range y axis is not pinned
    chartzoom.with_zoom_range(o, ranges)
    d = {z["id"]: z for z in o["dataZoom"]}
    assert d[chartzoom.ZOOM_X]["startValue"] == 5.0 and d[chartzoom.ZOOM_X]["endValue"] == 20.0
    assert "startValue" not in d[chartzoom.ZOOM_Y]
    assert "getPercentRange" in chartzoom.read_zoom_js(7) and "getElement(7)" in chartzoom.read_zoom_js(7)
