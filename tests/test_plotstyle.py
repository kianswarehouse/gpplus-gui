"""Plot style: master defaults, per-plot overrides, and how a chart option is restyled."""

from gpplus_gui import plotstyle
from gpplus_gui.trainlayout import Layout
from gpplus_gui.trainviz import OTHER, SELECTED


def _opt():
    return {"title": {"text": "t", "textStyle": {"fontSize": 12}}, "grid": {"left": 60, "top": 60, "bottom": 40},
            "xAxis": {"axisLabel": {"fontSize": 9}}, "yAxis": {"axisLabel": {"fontSize": 9}},
            "series": [{"type": "line", "z": 2, "data": [[0, 1]], "lineStyle": {"width": 1, "color": OTHER,
                                                                                "opacity": 0.45}},
                       {"type": "line", "z": 3, "data": [[0, 1]], "lineStyle": {"width": 2.5, "color": SELECTED}},
                       {"type": "scatter", "symbolSize": 8, "data": [
                           {"value": [0, 1], "symbolSize": 8, "itemStyle": {"color": OTHER, "opacity": 0.55}},
                           {"value": [1, 1], "symbolSize": 12, "itemStyle": {"color": SELECTED, "opacity": 1.0}}]},
                       {"type": "line", "name": "fold 1", "data": []}]}


def test_effective_and_clean():
    d = plotstyle.defaults()
    assert plotstyle.effective(None, None) == d
    eff = plotstyle.effective({"line_type": "dashed", "other_width": 2}, {"other_width": 3, "line_type": ""})
    assert eff["line_type"] == "dashed" and eff["other_width"] == 3.0  # per plot over master; "" = master
    assert plotstyle.clean({"line_type": "wavy", "font_scale": 1.5, "main_color": "#123456", "x": 1}) == {
        "font_scale": 1.5, "main_color": "#123456"}
    assert plotstyle.height_px({"height": "XL"}, 6) == 520 and plotstyle.height_px({"height": "auto"}, 12) == 384


def test_apply():
    st = plotstyle.effective({"line_type": "dotted", "other_width": 2.0, "sel_width": 5.0, "dot_scale": 0.5,
                              "sel_dot_scale": 2.0, "opacity_scale": 0.5, "font_scale": 2.0,
                              "main_color": "#00ff00", "hi_color": "#000080"}, None)
    o = plotstyle.apply(_opt(), st)
    other, chosen, pts = o["series"][0], o["series"][1], o["series"][2]
    assert other["lineStyle"] == {"width": 2.0, "color": "#00ff00", "opacity": 0.225, "type": "dotted"}
    assert chosen["lineStyle"]["width"] == 5.0 and chosen["lineStyle"]["color"] == "#000080"
    assert pts["data"][0]["symbolSize"] == 4.0 and pts["data"][1]["symbolSize"] == 24.0
    assert pts["data"][0]["itemStyle"]["opacity"] == 0.275 and pts["data"][1]["itemStyle"]["opacity"] == 1.0
    assert o["title"]["textStyle"]["fontSize"] == 24.0 and o["xAxis"]["axisLabel"]["fontSize"] == 18.0
    assert "saveAsImage" in o["toolbox"]["feature"]
    assert _opt()["series"][0]["lineStyle"]["width"] == 1  # the original is not changed


def test_styles_persist(tmp_path):
    lay = Layout(path=tmp_path / "l.json")
    lay.style_defaults = {"line_type": "dashed"}
    lay.plot_styles = {"loss": {"height": "L"}}
    lay.save()
    again = Layout.load(tmp_path / "l.json")
    assert again.style_defaults == {"line_type": "dashed"} and again.plot_styles == {"loss": {"height": "L"}}
