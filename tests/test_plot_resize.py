"""Plot sizes dragged at a plot's edges: widths in grid units, heights in pixels, saved and reset with the layout."""

from gpplus_gui import plotstyle
from gpplus_gui.trainlayout import MAX_HEIGHT, MIN_HEIGHT, Layout, custom_span, width_label


def test_set_span_named_or_custom(tmp_path):
    lay = Layout(path=tmp_path / "l.json", columns=2)
    lay.set_span("loss", 6)  # a named width where one fits
    assert lay.widths["loss"] == "1/2" and lay.span("loss") == 6
    lay.set_span("loss", 5)
    assert lay.widths["loss"] == "5/12" and lay.span("loss") == 5 and width_label("5/12") == "5/12"
    lay.set_span("kflow", 40)  # clamped to the grid
    assert lay.span("kflow") == 12
    lay.set_span("parity", 0)
    assert lay.span("parity") == 1
    back = Layout.load(tmp_path / "l.json")
    assert back.widths == lay.widths and back.span("loss") == 5
    assert custom_span("13/12") is None and custom_span("x/12") is None and custom_span("7/12") == 7
    assert Layout(widths={"a": "13/12", "b": "7/12", "c": "1/2"}).widths == {"b": "7/12", "c": "1/2"}


def test_set_height_and_style(tmp_path):
    lay = Layout(path=tmp_path / "l.json")
    lay.plot_styles["loss"] = {"line_type": "dashed"}
    lay.set_height("loss", 333)
    assert lay.plot_styles["loss"] == {"line_type": "dashed", "height": 333}
    st = plotstyle.effective(lay.style_defaults, lay.plot_styles["loss"])
    assert st["height"] == 333 and plotstyle.height_px(st, 6) == 333
    lay.set_height("loss", 5)
    assert lay.plot_styles["loss"]["height"] == MIN_HEIGHT
    lay.set_height("loss", 10 ** 6)
    assert lay.plot_styles["loss"]["height"] == MAX_HEIGHT
    assert Layout.load(tmp_path / "l.json").plot_styles["loss"]["height"] == MAX_HEIGHT
    lay.set_height("loss", None)
    assert lay.plot_styles["loss"] == {"line_type": "dashed"}
    lay.set_height("kflow", 300)
    lay.set_height("kflow", None)
    assert "kflow" not in lay.plot_styles  # nothing left: no empty entry
    assert plotstyle.clean({"height": 250}) == {"height": 250}
    assert plotstyle.clean({"height": True}) == {} and plotstyle.clean({"height": "L"}) == {"height": "L"}


def test_reset_sizes(tmp_path):
    lay = Layout(path=tmp_path / "l.json")
    lay.set_span("loss", 5)
    lay.set_span("kflow", 7)
    lay.set_height("loss", 400)
    lay.plot_styles["kflow"] = {"height": 500, "font_scale": 1.5}
    lay.reset_sizes(["loss"])  # one plot
    assert "loss" not in lay.widths and "loss" not in lay.plot_styles and lay.widths["kflow"] == "7/12"
    lay.reset_sizes()  # every plot; other style fields stay
    assert lay.widths == {} and lay.plot_styles == {"kflow": {"font_scale": 1.5}}
    lay.set_height("kflow", 300)
    lay.reset(["Box"], ["loss", "kflow"])  # the layout's Reset puts the sizes back too
    assert lay.widths == {} and lay.plot_styles == {"kflow": {"font_scale": 1.5}}
