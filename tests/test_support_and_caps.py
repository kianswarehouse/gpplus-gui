"""Help & Support tickets (GitHub issue links, saving) and the checks for what the installed GP+ can do."""

import zipfile
from urllib.parse import parse_qs, urlparse

import pytest

from gpplus_gui import capabilities as caps
from gpplus_gui import help as H
from gpplus_gui import support as S
from gpplus_gui.codegen import generate_script
from gpplus_gui.spec import ModelSpec, VariableSpec


def _q(url):
    u = urlparse(url)
    return u, {k: v[0] for k, v in parse_qs(u.query).items()}


def test_issue_url_encodes_title_body_and_label():
    t = S.Ticket(kind="feature", title="Plots & tables: 100% better?", message="Line 1\nLine 2 with #hash & ünïcode")
    url, short = S.issue_url(t, "owner/repo")
    u, q = _q(url)
    assert not short and u.netloc == "github.com" and u.path == "/owner/repo/issues/new"
    assert q["title"] == "[Feature request] Plots & tables: 100% better?"
    assert "Line 2 with #hash & ünïcode" in q["body"] and q["labels"] == "enhancement"
    assert " " not in url and "#" not in url  # all encoded


@pytest.mark.parametrize("kind,lab", [(k, v[1]) for k, v in S.TYPES.items()])
def test_every_type_has_its_label(kind, lab):
    _, q = _q(S.issue_url(S.Ticket(kind=kind, message="hi"), "o/r")[0])
    assert q["labels"] == lab and q["title"].startswith(f"[{S.TYPES[kind][0]}]")


def test_contact_stays_out_of_the_public_issue_unless_allowed():
    t = S.Ticket(message="m", name="Ada", email="ada@example.com")
    assert "ada@example.com" not in _q(S.issue_url(t, "o/r")[0])[1]["body"]
    assert "ada@example.com" in S.markdown(t, for_issue=False)  # the saved / copied ticket keeps it
    t.include_contact = True
    assert "Ada, ada@example.com" in _q(S.issue_url(t, "o/r")[0])[1]["body"]


def test_long_bodies_are_shortened_to_fit():
    t = S.Ticket(message="word " * 5000)
    url, short = S.issue_url(t, "o/r", max_len=3000)
    assert short and len(url) <= 3000 and "Shortened to fit" in _q(url)[1]["body"]


def test_system_info_can_be_left_out_and_has_no_paths():
    info = S.system_info()
    assert {"GP+ GUI", "GP+", "Python", "OS"} <= set(info)
    assert not any(":\\" in str(v) or "/Users/" in str(v) for v in info.values())
    t = S.Ticket(message="m", system=info)
    assert "<summary>System</summary>" in S.markdown(t)
    t.include_system = False
    assert "System" not in S.markdown(t)


def test_bad_repository_is_refused():
    with pytest.raises(ValueError):
        S.issue_url(S.Ticket(message="m"), "not a repo")


def test_save_writes_markdown_pictures_and_zip(tmp_path):
    t = S.Ticket(kind="bug", title="t", message="m", images=[("shot one.png", b"\x89PNG"), ("../x.jpg", b"jpg")])
    folder, zpath = S.save(t, tmp_path)
    names = sorted(p.name for p in folder.iterdir())
    assert names == ["01_shot_one.png", "02_x.jpg", "ticket.md"]
    with zipfile.ZipFile(zpath) as z:
        assert sorted(z.namelist()) == names


def test_help_covers_every_page_and_in_progress_note():
    assert {"overview", "data", "gp", "trainer", "training", "studies", "benchmarks"} <= set(H.SECTIONS)
    assert "datasets" in H.SECTIONS["studies"]["text"] and "benchmarks" in H.IN_PROGRESS


def test_capabilities_follow_the_installed_gpplus(monkeypatch):
    import gpplus.kernels

    assert caps.kernel_available("gaussian") and caps.kernel_available("power_exponential")
    spec = ModelSpec()
    spec.kernel.kind = "gaussian"
    assert caps.problems(spec) == []
    monkeypatch.delattr(gpplus.kernels, "PeriodicKernel", raising=False)
    assert not caps.kernel_available("periodic")
    spec.kernel.kind = "periodic"
    assert any(caps.NEWER_GP in p for p in caps.problems(spec))


def test_generated_scripts_check_gpplus_features():
    spec = ModelSpec()
    spec.variables = [VariableSpec("x1"), VariableSpec("x2"), VariableSpec("y", "output")]
    spec.kernel.kind = "gaussian"
    code = generate_script(spec, data_path="data.csv")
    assert "BACKEND_KW" in code and "backend=BACKEND," not in code and "_missing" not in code
    if not caps.kernel_available("periodic"):  # an older GP+: the spec is refused before any script is written
        spec.kernel.kind = "periodic"
        with pytest.raises(ValueError, match="newer GP"):
            generate_script(spec, data_path="data.csv")
        return
    spec.kernel.kind = "periodic"
    code = generate_script(spec, data_path="data.csv")
    assert "_missing = [c for c in ['PeriodicKernel']" in code and caps.NEEDS_NEWER_GP in code
    compile(code, "s.py", "exec")


def test_sub_sections_default_to_dropdowns_and_switch_back(tmp_path):
    from types import SimpleNamespace

    from gpplus_gui.app import StepPanels
    from gpplus_gui.uiprefs import CHOICES, LAYOUT_FIELDS, UiPrefs

    assert UiPrefs().substep_style == "dropdowns" and set(CHOICES["substep_style"]) == {"dropdowns", "tabs"}
    assert "substep_style" in LAYOUT_FIELDS  # Settings > Layout keeps it
    p = UiPrefs(substep_style="sideways").checked()
    assert p.substep_style == "dropdowns"
    g = StepPanels()
    opened = []
    g.exps = {"load": SimpleNamespace(value=False, set_value=lambda v: opened.append(("load", v))),
              "vars": SimpleNamespace(value=True, set_value=lambda v: opened.append(("vars", v)))}
    g.set_value("load")
    g.set_value("vars")  # already open: left alone
    assert g.value == "vars" and opened == [("load", True)]


def test_starts_and_averaging_in_scripts_and_checks():
    spec = ModelSpec()
    spec.variables = [VariableSpec("x1"), VariableSpec("x2"), VariableSpec("y", "output")]
    spec.train.starts, spec.train.average_restarts, spec.train.average_power = "narrow_wide", True, 0.3
    if caps.has("narrow_wide") and caps.has("ensemble"):
        code = generate_script(spec, data_path="data.csv")
        assert "initializer_class=NarrowWideParameterInitializer" in code
        assert "GPEnsemble(power=0.3, cutoff=12.0)" in code and "averaged_fits=n_fits" in code
        compile(code, "s.py", "exec")
    else:  # an older GP+: refused with the reason
        probs = caps.problems(spec)
        assert sum(caps.NEWER_TRAINER in p for p in probs) == 2


def test_about_rows_list_versions_and_features():
    rows = dict(S.about_rows())
    assert {"GP+ GUI", "GP+", "Python", "Kernels available", "Restart averaging (GPEnsemble)"} <= set(rows)


def test_hidden_features_are_listed_and_kept_in_projects(monkeypatch):
    import gpplus.kernels

    spec = ModelSpec()
    spec.variables = [VariableSpec("x1"), VariableSpec("x2"), VariableSpec("y", "output")]
    spec.kernel.kind = "periodic"
    spec.train.starts = "narrow_wide"
    saved = spec.to_json()
    monkeypatch.delattr(gpplus.kernels, "PeriodicKernel", raising=False)
    monkeypatch.setattr(caps, "has", lambda f: f not in ("narrow_wide", "ensemble"))
    assert "Periodic kernel" in caps.missing() and "Narrow / wide starts" in caps.missing()
    again = ModelSpec.from_json(saved)  # opening a project made with a newer GP+
    assert again.kernel.kind == "periodic" and again.train.starts == "narrow_wide"  # kept, not dropped
    probs = " ".join(again.problems())
    assert "Periodic" in probs and "Narrow / wide starts" in probs  # named in Warnings; Run is blocked
    assert "pip install" in caps.UPGRADE_HELP


def test_night_mode_is_a_remembered_layout_choice(tmp_path):
    from gpplus_gui.app import DARK_CSS
    from gpplus_gui.uiprefs import LAYOUT_FIELDS, UiPrefs

    assert UiPrefs().dark is False and "dark" in LAYOUT_FIELDS
    p = UiPrefs(dark=True)
    p.save(tmp_path / "ui.json")
    assert UiPrefs.load(tmp_path / "ui.json").dark is True
    assert ".body--dark .nicegui-echart" in DARK_CSS  # plots follow night mode (exports stay light)


def test_comparison_model_scripts_ignore_gpplus_only_options():
    from gpplus_gui.codegen import generate_external_script

    spec = ModelSpec()
    spec.variables = [VariableSpec("x1"), VariableSpec("x2"), VariableSpec("y", "output")]
    spec.train.starts, spec.train.average_restarts = "narrow_wide", True
    code = generate_external_script(spec, "gpplus_gui.external_models:mean_baseline", data_path="data.csv")
    assert "GPEnsemble" not in code and "NarrowWide" not in code
    compile(code, "s.py", "exec")
