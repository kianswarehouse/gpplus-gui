from gpplus_gui import shell


def test_shortcut_normalising_and_matching():
    assert shell._norm("Shift+Ctrl+S") == "ctrl+shift+s"
    assert shell._norm("cmd+k") == "ctrl+k"
    assert shell.pretty("ctrl+shift+p") == "Ctrl+Shift+P"
    assert shell.matches("sav exp", "Experiments: Save experiment...")
    assert not shell.matches("night table", "View: Night mode on / off")


def test_commands_register_and_run():
    sh = shell.Shell()
    hits = []
    sh.add("a", "Do A", "Test", lambda: hits.append("a"), "ctrl+alt+a")
    sh.add("b", "Do B", "Test", lambda: 1 / 0)
    assert sh.by_key["ctrl+alt+a"].id == "a"
    sh.run("a")
    assert hits == ["a"]
    sh.run("missing")  # unknown ids do nothing
