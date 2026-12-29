import json

from gpplus_gui.trainlayout import HYPER, MAX_DEFAULT_TRAJECTORIES, Layout


def test_layout_merge_move_toggle_persist(tmp_path):
    path = tmp_path / "layout.json"
    lay = Layout(path=path)
    hypers = [HYPER + f"h{i}" for i in range(6)]
    plots = ["loss", "parity", "finals"] + hypers
    lay.merge(["Test RRMSE", "Test NIS"], plots)
    assert lay.visible("plots", plots) == ["loss", "parity", "finals"] + hypers[:MAX_DEFAULT_TRAJECTORIES]
    lay.move("plots", "finals", 1, among=lay.visible("plots", plots))  # past the shown neighbour
    assert lay.visible("plots", plots) == ["loss", "parity", hypers[0], "finals"] + hypers[1:4]
    lay.move("boxes", "Test NIS", -1)
    lay.toggle("plots", "loss", False)
    again = Layout.load(path)
    assert [k for k, _ in again.boxes] == ["Test NIS", "Test RRMSE"]
    assert "loss" not in again.visible("plots", plots)
    # a run without the parity chart keeps its place in the order
    assert again.visible("plots", ["finals", "loss"]) == ["finals"]
    again.reset(["Test RRMSE"], ["loss"])
    assert again.boxes == [["Test RRMSE", True]] and again.plots == [["loss", True]]


def test_trajectories_stay_together(tmp_path):
    lay = Layout()
    lay.merge([], ["loss", HYPER + "noise", HYPER + "x1"])
    lay.merge([], ["loss", "nis_vs_iter", HYPER + "noise", HYPER + "x1", HYPER + "x2"])
    assert [k for k, _ in lay.plots] == ["loss", "nis_vs_iter", HYPER + "noise", HYPER + "x1", HYPER + "x2"]


def test_old_layout_regrouped(tmp_path):
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"boxes": [], "plots": [["loss", True], [HYPER + "noise", True], ["zscore", True],
                                                    [HYPER + "x1", True]]}))
    lay = Layout.load(p)
    assert [k for k, _ in lay.plots] == ["loss", "zscore", HYPER + "noise", HYPER + "x1"]


def test_broken_file_starts_fresh(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("{nope")
    assert Layout.load(p).plots == []


def test_deployment_view_persists(tmp_path):
    p = tmp_path / "l.json"
    lay = Layout(path=p)
    lay.deployment_view = True
    lay.save()
    assert Layout.load(p).deployment_view is True


def test_default_plot_order(tmp_path):
    from gpplus_gui.trainlayout import DEFAULT_ORDER, FIXED_PLOTS
    hypers = [HYPER + h for h in ("Lengthscale ω (log10), x1", "Output scale (log10)", "Noise (log10)",
                                  "Lengthscale ω (log10), x2", "Mean constant")]
    lay = Layout()
    lay.merge([], list(FIXED_PLOTS) + hypers)  # the order all_charts lists them in
    assert [k for k, _ in lay.plots] == DEFAULT_ORDER + ["fit1d", hypers[0], hypers[3]]
    lay = Layout()
    lay.reset([], list(FIXED_PLOTS) + hypers)
    assert [k for k, _ in lay.plots][:len(DEFAULT_ORDER)] == DEFAULT_ORDER


def test_layout_before_v3_takes_default_order(tmp_path):
    p = tmp_path / "v2.json"
    p.write_text(json.dumps({"version": 2, "boxes": [], "plots": [
        ["loss", True], ["rrmse_vs_iter", False], ["parity", True], [HYPER + "x1", True], [HYPER + "Noise (log10)", True]]}))
    lay = Layout.load(p)
    assert lay.plots == [["loss", True], ["parity", True], ["rrmse_vs_iter", False],
                         [HYPER + "Noise (log10)", True], [HYPER + "x1", True]]


def test_move_to(tmp_path):
    lay = Layout()
    lay.plots = [["a", True], ["b", True], ["c", True], ["d", True]]
    assert lay.move_to("plots", "a", "c")  # dragged down onto c: lands after it
    assert [k for k, _ in lay.plots] == ["b", "c", "a", "d"]
    assert lay.move_to("plots", "d", "b")  # dragged up onto b: lands before it
    assert [k for k, _ in lay.plots] == ["d", "b", "c", "a"]
    assert not lay.move_to("plots", "d", "d")


def test_columns_and_widths_persist(tmp_path):
    from gpplus_gui.trainlayout import WIDE, WIDTHS, Layout

    path = tmp_path / "layout.json"
    lay = Layout(path=path)
    lay.merge(["a"], ["loss", "parity", "finals"])
    assert lay.columns == 2 and lay.span("loss") == 6 and lay.span("finals") == 12  # finals is wide
    lay.set_columns(3)
    lay.set_width("loss", "full")
    lay.set_width("parity", "1/4")
    again = Layout.load(path)
    assert again.columns == 3 and again.widths == {"loss": "full", "parity": "1/4"}
    assert (again.span("loss"), again.span("parity"), again.span("zscore")) == (12, 3, 4)
    again.set_width("loss", "auto")  # back to following Columns
    assert "loss" not in Layout.load(path).widths and Layout.load(path).span("loss") == 4
    again.set_columns(9)  # not a choice: ignored
    assert Layout.load(path).columns == 3
    path.write_text('{"version": 3, "boxes": [], "plots": [], "columns": 7, "widths": {"loss": "huge"}}')
    bad = Layout.load(path)
    assert bad.columns == 2 and bad.widths == {}
    bad.set_width("parity", "1/3")
    bad.reset([], ["loss", "parity"])
    assert bad.widths == {} and bad.columns == 2
    assert all(12 % (12 // n) == 0 for n in (1, 2, 3, 4)) and set(WIDTHS) >= {"auto", "full", "1/2", "1/3", "1/4"}
    assert "finals" in WIDE


def test_sections_can_be_hidden(tmp_path):
    from gpplus_gui.trainlayout import Layout

    lay = Layout(path=tmp_path / "l.json")
    assert lay.sections == {"boxes": True, "plots": True}
    lay.set_section("boxes", False)
    lay.set_section("nonsense", False)
    again = Layout.load(tmp_path / "l.json")
    assert again.sections == {"boxes": False, "plots": True}


def test_plot_settings_persist_and_change_the_chart(tmp_path):
    import numpy as np

    from gpplus_gui import trainviz
    from gpplus_gui.runfile import GPRun, save_run
    from gpplus_gui.trainlayout import Layout, settings_for

    assert settings_for("finals", None) == {"show": "all", "style": "strip", "outliers": True, "yaxis": "shared"}
    assert settings_for("finals", {"style": "nope", "outliers": "x"})["style"] == "strip"
    lay = Layout(path=tmp_path / "l.json")
    lay.set_plot_setting("finals", "style", "violin")
    lay.set_plot_setting("finals", "outliers", False)
    assert Layout.load(tmp_path / "l.json").plot_settings["finals"]["style"] == "violin"

    th = np.array([[0.0, 1.0], [0.1, 1.1], [0.2, 0.9], [0.05, 190.0], [0.15, 1.05]])
    restarts = [{"restart": r, "loss": float(r)} for r in range(5)]
    arrays = {"theta_init": th, "theta_final": th, "trace_offsets": np.zeros(6, int)}
    run = GPRun(save_run(tmp_path / "r.gprun", {"restarts": restarts, "selected": 0,
                                                "hypers": [{"label": "a"}, {"label": "mean"}]}, arrays))
    strip = trainviz.finals_chart(run)
    assert sum(len(s["data"]) for s in strip["series"]) == 10
    clean = trainviz.finals_chart(run, outliers=False)
    assert "outlier" in clean["title"]["subtext"] and sum(len(s["data"]) for s in clean["series"]) == 9
    chosen = trainviz.finals_chart(run, show="chosen")
    assert sum(len(s["data"]) for s in chosen["series"]) == 2
    per = trainviz.finals_chart(run, yaxis="per")
    ys = [d["value"][1] for s in per["series"] for d in s["data"]]
    assert min(ys) == 0.0 and max(ys) == 1.0 and "[" in per["xAxis"]["data"][1]
    for style in ("box", "violin", "meanstd"):
        opt = trainviz.finals_chart(run, style=style)
        assert any(s.get("type") in ("boxplot", "custom", "line") for s in opt["series"])
    from gpplus_gui.trainlayout import chart

    opt = chart(run, "finals", settings_for("finals", {"show": "chosen"}))
    assert opt["title"]["text"].endswith("each chosen restart")
