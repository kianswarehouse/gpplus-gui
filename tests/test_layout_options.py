"""Settings > Layout and Settings > Runs: persistence, the per-run copies and the run overlay."""

import os
import time
from pathlib import Path

from gpplus_gui import overlay, runarchive
from gpplus_gui.settings import Settings
from gpplus_gui.uiprefs import CHOICES, LAYOUT_FIELDS, UiPrefs


# ---------------------------------------------------------------- layout settings
def test_layout_defaults_are_the_usual_look():
    p = UiPrefs()
    assert (p.step_style, p.console_side, p.console_start, p.chips, p.code_mode, p.density, p.text_size) == \
        ("stepper", "bottom", "folded", "full", "auto", "comfortable", 100)
    assert p.show_bar and not p.show_order_open
    assert set(p.layout()) == set(LAYOUT_FIELDS)
    for name, options in CHOICES.items():  # each default is the first choice listed in Settings
        assert getattr(p, name) == next(iter(options))


def test_layout_round_trip_and_reset(tmp_path):
    path = tmp_path / "ui.json"
    p = UiPrefs.load(path)
    p.step_style, p.console_side, p.chips, p.text_size, p.show_bar = "tabs", "right", "compact", 110, False
    p.builder_width = 700
    p.save(path)
    q = UiPrefs.load(path)
    assert q.layout() == p.layout()
    q.reset_layout()
    assert q.layout() == UiPrefs().layout() and q.builder_width == UiPrefs().builder_width
    path.write_text('{"step_style": "spiral", "text_size": 333, "density": "compact"}')
    r = UiPrefs.load(path)
    assert r.step_style == "stepper" and r.text_size == 100 and r.density == "compact"


def test_console_start_and_code_mode():
    p = UiPrefs(console_open=True)
    assert not p.console_starts_open()  # default: folded at start
    p.console_start, p.console_open = "remember", False
    assert not p.console_starts_open()  # "remember": as it was left
    p.console_start = "open"
    assert p.console_starts_open()
    p.console_open, p.console_start = True, "folded"
    assert not p.console_starts_open()
    assert UiPrefs().code_breakpoint() == 1600
    assert UiPrefs(code_mode="beside").code_breakpoint() == 0
    assert UiPrefs(code_mode="over").code_breakpoint() > 10000


def test_run_settings_persist(tmp_path):
    path = tmp_path / "settings.json"
    s = Settings()
    assert s.archive_runs and s.keep_runs == 0 and s.allow_overlay  # defaults: keep all, overlay allowed
    s.archive_runs, s.keep_runs, s.allow_overlay = False, 5, False
    s.save(path)
    t = Settings.load(path)
    assert (t.archive_runs, t.keep_runs, t.allow_overlay) == (False, 5, False)


# ---------------------------------------------------------------- one file per run
def _run_files(folder: Path, name: str, folds: int = 0) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}_fold{k}.gprun" for k in range(1, folds + 1)] if folds else [folder / f"{name}.gprun"]
    for p in paths:
        p.write_bytes(os.urandom(16))
    return paths


def test_archive_keeps_each_run(tmp_path):
    proj = tmp_path / "proj"
    first = runarchive.archive(_run_files(proj, "m", folds=3), proj, "m", stamp="20261218-100000")
    assert [p.name for p in first] == [f"m_20261218-100000_fold{k}.gprun" for k in (1, 2, 3)]
    assert all(p.parent == proj / "runs" / "m" and runarchive.is_archived(p) for p in first)
    again = runarchive.archive(_run_files(proj, "m", folds=3), proj, "m", stamp="20261218-100000")
    assert again[0].name == "m_20261218-100000-2_fold1.gprun"  # same second: still its own run
    single = runarchive.archive(_run_files(proj, "m"), proj, "m", stamp="20261218-100500")
    assert single[0].name == "m_20261218-100500.gprun"
    assert (proj / "m.gprun").exists() and (proj / "m_fold1.gprun").exists()  # the script's files stay
    assert not runarchive.is_archived(proj / "m.gprun")
    assert [len(g) for g in runarchive.runs(proj, "m")] == [3, 3, 1]
    assert runarchive.group_of(first[1]) == "m_20261218-100000"


def test_prune_and_delete(tmp_path):
    proj = tmp_path / "proj"
    groups = []
    for i in range(4):
        files = runarchive.archive(_run_files(proj, "m", folds=2), proj, "m", stamp=f"20261218-10000{i}")
        t = time.time() - 100 + i
        for p in files:
            os.utime(p, (t, t))
        groups.append(files)
    assert runarchive.prune(proj, "m", 0) == []  # 0 keeps all
    gone = runarchive.prune(proj, "m", 2)
    assert set(gone) == set(groups[0] + groups[1])
    assert [g[0].name for g in runarchive.runs(proj, "m")] == [groups[2][0].name, groups[3][0].name]
    assert runarchive.delete(groups[3] + [proj / "missing.gprun"]) == groups[3]
    assert len(runarchive.runs(proj, "m")) == 1
    assert runarchive.runs(proj, "other") == []


# ---------------------------------------------------------------- overlay
def _line(name, z, pts):
    return {"name": name, "type": "line", "z": z, "data": pts, "lineStyle": {"width": 1}}


def test_overlay_adds_only_comparable_series():
    base = {"loss": {"series": [_line("restart 0", 2, [[0, 1]]), _line("restart 1", 3, [[0, 2]])]},
            "parity": {"series": [{"type": "scatter", "data": [[1, 1]]}, {"type": "line", "data": [[0, 0], [1, 1]]}]},
            "finals": {"xAxis": {"data": ["a", "b"]}, "series": [{"name": "selected", "type": "scatter", "data": []}]},
            "zscore": {"xAxis": {"data": ["-1", "1"]}, "series": [{"type": "bar", "data": [1, 2]}]},
            "only_here": {"series": [_line("restart 0", 3, [])]}}
    other = {"loss": {"series": [_line("restart 0", 3, [[0, 5]]), _line("restart 1", 2, [[0, 6]])]},
             "parity": {"series": [{"type": "scatter", "data": [{"value": [2, 2]}]},
                                   {"type": "line", "data": [[0, 0], [2, 2]]}]},
             "finals": {"xAxis": {"data": ["a", "c"]}, "series": [{"name": "selected", "type": "scatter",
                                                                   "data": [[0, 1]]}]},
             "zscore": {"xAxis": {"data": ["-1", "1"]}, "series": [{"type": "bar", "data": [3, 4]}]}}
    out = overlay.apply(base, other, "run 10:00 (σ² × RBF)")
    loss = out["loss"]["series"]
    assert len(loss) == 4 and loss[-1]["data"] == [[0, 5]]  # a legend marker + the other run's selected restart
    assert loss[-2]["data"] == [] and loss[-2]["name"] == "this run"
    assert loss[-1]["lineStyle"]["type"] == "dashed" and loss[-1]["name"] == "run 10:00 (σ² × RBF)"
    assert loss[-1]["lineStyle"]["color"] == overlay.COLOR != overlay.THIS
    assert out["loss"]["legend"]["data"] == ["this run", "run 10:00 (σ² × RBF)"]
    par = out["parity"]["series"]
    assert len(par) == 4 and par[-1]["data"] == [[2, 2]] and par[-1]["symbol"] == "emptyCircle"
    assert out["finals"] is base["finals"]  # different hyperparameters: not overlaid
    z = out["zscore"]["series"][-1]
    assert z["type"] == "line" and z["data"] == [3, 4]
    assert out["only_here"] is base["only_here"]
    assert len(base["loss"]["series"]) == 2  # the run's own charts are not changed


def test_overlay_extends_an_existing_legend():
    base = {"fit1d": {"legend": {"data": ["mean", "train"]}, "series": [{"name": "mean", "type": "line", "data": []}]}}
    other = {"fit1d": {"series": [{"name": "mean", "type": "line", "data": [[0, 1]], "stack": "x"}]}}
    out = overlay.apply(base, other, "run B")
    assert out["fit1d"]["legend"]["data"] == ["mean", "train", "this run", "run B"]
    assert "stack" not in out["fit1d"]["series"][-1]
    assert overlay.label({"time": "10:00:00", "model": ""}) == "run 10:00:00 (edited script)"


def test_overlay_colour_is_apart_from_fold_colours():
    from gpplus_gui.multirun import FOLD_COLORS
    from gpplus_gui.trainviz import OTHER, SELECTED

    assert overlay.COLOR.lower() not in {c.lower() for c in FOLD_COLORS + [OTHER, SELECTED]}


# ---------------------------------------------------------------- fold ticks (regression)
def test_fold_ticks_follow_the_run_on_show(tmp_path):
    """After a restart the Training view showed fold 1 with no fold ticked, so ticking fold 2 replaced
    fold 1 instead of showing both. The ticks now follow the fold file on show."""
    from gpplus_gui.multirun import shown_folds

    folds = [tmp_path / f"m_fold{k}.gprun" for k in (1, 2, 3)]
    assert shown_folds([], folds, folds[0]) == [1]  # restored session: fold 1 on show, nothing ticked
    assert sorted(set(shown_folds([], folds, folds[0])) | {2}) == [1, 2]  # then ticking 2 shows both
    assert shown_folds([1, 2], folds, folds[0]) == [1, 2]  # already ticked: unchanged
    assert shown_folds([3], folds, folds[1]) == [2]
    assert shown_folds([], folds, tmp_path / "other.gprun") == []  # a file outside the fold set
    assert shown_folds([2], [], folds[0]) == [2] and shown_folds([1], folds, None) == [1]


def test_fold_colour_pairs():
    from gpplus_gui.multirun import FOLD_PAIRS, GREY, fold_pairs

    assert len(FOLD_PAIRS) >= 10 and len(set(FOLD_PAIRS)) == len(FOLD_PAIRS)
    assert fold_pairs([1, 3], [1, 2, 3]) == [FOLD_PAIRS[0], FOLD_PAIRS[1]]  # in tick order
    assert fold_pairs([1, 2, 3], [1, 2, 3]) == FOLD_PAIRS[:3]  # two or three folds: always told apart
    assert fold_pairs([1, 2, 3, 4], [1, 2, 3, 4]) == [FOLD_PAIRS[0]] * 4  # all of 4+ ticked: one scheme
    assert fold_pairs([1, 2, 3, 4], [1, 2, 3, 4], color_all=True) == FOLD_PAIRS[:4]
    many = list(range(1, 13))
    p = fold_pairs(many, many, color_all=True)
    assert all(m == GREY for m, _ in p) and p[0][1] == FOLD_PAIRS[0][1]  # more than 10: grey + coloured picks
    assert fold_pairs([1, 3], [1, 2, 3], custom={"3": ["#000001", "#000002"]})[1] == ("#000001", "#000002")


def test_multirun_colours_and_legend(tmp_path):
    import numpy as np

    from gpplus_gui import trainviz
    from gpplus_gui.multirun import MultiRun
    from gpplus_gui.runfile import GPRun, save_run

    def run(path, sel):
        restarts = [{"restart": r, "loss": float(r), "test_rrmse": 0.1 * r} for r in range(3)]
        arrays = {"trace_offsets": np.array([0, 2, 4, 6]), "trace_iter": np.array([0, 1] * 3),
                  "trace_loss": np.ones(6, np.float32), "trace_theta": np.zeros((6, 1), np.float32),
                  "theta_init": np.zeros((3, 1)), "theta_final": np.zeros((3, 1))}
        return GPRun(save_run(path, {"restarts": restarts, "selected": sel, "hypers": [{"label": "a"}]}, arrays))

    m = MultiRun([run(tmp_path / "a_fold1.gprun", 0), run(tmp_path / "a_fold3.gprun", 1)], [1, 3],
                 pairs=[("#111111", "#222222"), ("#333333", "#444444")])
    assert [m.main_color(k) for k in range(6)] == ["#111111"] * 3 + ["#333333"] * 3
    assert trainviz._restart_color(m, 0) == "#222222" and trainviz._restart_color(m, 4) == "#444444"
    assert trainviz._restart_color(m, 1) == "#111111" and trainviz._restart_color(m, 5) == "#333333"
    opt = trainviz.fold_legend(trainviz.loss_chart(m), m)
    assert opt["legend"]["data"] == ["fold 1", "fold 3"]
    pts = trainviz.restart_test_chart(m, "rrmse")["series"][0]["data"]
    assert [p["value"][2] for p in pts][-2:] == [0, 4]  # the picks are drawn last (on top)


def test_parity_with_several_folds(tmp_path):
    import numpy as np

    from gpplus_gui import trainviz
    from gpplus_gui.multirun import MultiRun
    from gpplus_gui.runfile import GPRun, save_run

    def run(path, shift):
        y = np.linspace(0, 1, 5).astype(np.float32)
        arrays = {"y_test": y, "test_mean_original": (y + shift)[None, :], "theta_init": np.zeros((1, 1)),
                  "trace_offsets": np.array([0, 0])}
        return GPRun(save_run(path, {"restarts": [{"restart": 0, "loss": 1.0}], "selected": 0,
                                     "hypers": [{"label": "a"}], "test": {"prediction_rows": "selected"}}, arrays))

    m = MultiRun([run(tmp_path / "a_fold1.gprun", 0.0), run(tmp_path / "a_fold2.gprun", 0.1)], [1, 2],
                 pairs=[("#111111", "#222222"), ("#333333", "#444444")])
    opt = trainviz.parity_chart(m)
    assert opt is not None and opt["legend"]["data"] == ["fold 1", "fold 2"]
    folds = [s for s in opt["series"] if s["type"] == "scatter"]
    assert [s["itemStyle"]["color"] for s in folds] == ["#111111", "#333333"] and len(folds[0]["data"]) == 5
    assert all(s["itemStyle"]["opacity"] < 0.6 for s in folds)


def test_dot_style_scales_with_points():
    from gpplus_gui.trainviz import dot_style

    small, mid, big = dot_style(50), dot_style(1000), dot_style(20000)
    assert small == (7.0, 0.7)
    assert big[0] < mid[0] < small[0] and big[1] < mid[1] < small[1]
    assert big[0] >= 1.5 and big[1] >= 0.2


def test_builder_sections_remembered(tmp_path):
    """Default builder: sections that open on their own (the old one-at-a-time stepper stays as "linked")."""
    path = tmp_path / "ui.json"
    p = UiPrefs.load(path)
    assert p.step_style == "stepper" and p.open_sections == "data"
    assert {"stepper", "linked", "tabs"} == set(CHOICES["step_style"])
    p.open_sections, p.step_style = "data,trainer", "linked"
    p.save(path)
    q = UiPrefs.load(path)
    assert q.open_sections == "data,trainer" and q.step_style == "linked"
    assert "open_sections" not in LAYOUT_FIELDS  # remembered as you work, not a Settings choice
