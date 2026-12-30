import base64

from gpplus_gui import figexport as F


def test_presets_and_names(tmp_path):
    store = tmp_path / "p.json"
    assert [p.name for p in F.load_presets(store)][:2] == ["Paper, single column", "Paper, double column"]
    F.save_preset(F.FigPreset("mine", 4, 3, 600, 10), store)
    assert F.load_presets(store)[-1].dpi == 600
    assert F.safe_name("my_gp_Test RRMSE vs iteration") == "my_gp_Test_RRMSE_vs_iteration"
    png = b"\x89PNG\r\n"
    assert F.decode("data:image/png;base64," + base64.b64encode(png).decode(), "png") == png
    assert F.decode("<svg/>", "svg") == b"<svg/>"
