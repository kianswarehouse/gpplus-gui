"""The app shell: commands, shortcuts, status bar, undo / redo.

A mixin of :class:`gpplus_gui.app.MainPage`: the methods use ``self`` (the page) and the names of
``pagecommon``. Moved here from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class ShellMixin:
    # ------------------------------------------------------------------ mode and settings
    # ------------------------------------------------------------------ shell: commands, shortcuts, status bar
    def build_shell(self) -> None:
        """Register every command (palette + shortcuts) and draw the status bar (shell.py)."""
        sh, add = self.shell, self.shell.add
        for problem in metrics.register_user_metrics(SETTINGS.custom_metrics):  # Settings > Custom test metrics
            self.log(f"[custom metric] {problem}")
        add("palette", "Command palette", "View", sh.palette, "ctrl+k", global_=True, hint="search commands")
        add("palette2", "Command palette", "View", sh.palette, "ctrl+shift+p", global_=True)
        add("file.new", "New session", "File", self.confirm_new_session, "ctrl+alt+n")
        add("file.open", "Open project...", "File", lambda: self.confirm_discard(self.open_project_dialog, "open a project"),
            "ctrl+o", global_=True)
        add("file.save", "Save project", "File", self.save_project, "ctrl+s", global_=True)
        add("file.saveas", "Save project as...", "File", self.save_project_as, "ctrl+shift+s", global_=True)
        add("exp.save", "Save experiment...", "Experiments", self.save_experiment_dialog, "ctrl+alt+s",
            hint="setup data trained model gpexp")
        add("exp.manager", "Open the experiments manager", "Experiments", self.experiments_dialog, "ctrl+e",
            hint="open rename duplicate delete import")
        add("exp.table", "Table designer...", "Results", lambda: self.open_table_designer(), "ctrl+t",
            hint="latex csv markdown columns")
        add("run.run", "Run (train the model)", "Run", self.run_script, "ctrl+enter", global_=True)
        add("run.stop", "Stop the running script", "Run", self.stop_script, "ctrl+shift+x")
        add("view.builder", "Builder", "Go to", lambda: self.mode.set_value("builder"), "alt+1")
        add("view.study", "Studies", "Go to", lambda: self.mode.set_value("study"), "alt+2")
        add("view.bench", "Benchmarks", "Go to", lambda: self.mode.set_value("bench"), "alt+3")
        for i, (view, (label, _icon)) in enumerate([(v, d) for sec in SECTIONS.values() for v, d in sec["views"].items()]):
            add(f"view.{view}", f"{label} view", "Go to",
                lambda v=view: (self.mode.set_value("builder"), self.show_view(v)), f"ctrl+{i + 1}")
        add("view.code", "Show or hide the script", "View", lambda: self.code_drawer.toggle(), "ctrl+j")
        add("view.dark", "Night mode on / off", "View", self.toggle_dark, "ctrl+alt+d", hint="dark theme light")
        add("view.settings", "Settings", "View", self.settings_dialog, "ctrl+,", hint="preferences options")
        add("help.help", "Help & support", "Help", lambda: support.open_dialog(), "f1", hint="guide report bug")
        add("help.keys", "Keyboard shortcuts", "Help", sh.shortcuts_dialog, "ctrl+/")
        add("data.inspect", "Data inspector", "Data", self.data_inspector, "ctrl+i", hint="table rows columns")
        add("run.predict", "Predict on a new data file...", "Run", self.predict_dialog, "ctrl+shift+e",
            hint="new data csv excel predictions export")
        add("edit.undo", "Undo (builder settings)", "Edit", self.undo, "ctrl+z")
        add("edit.redo", "Redo (builder settings)", "Edit", self.redo, "ctrl+y")
        add("edit.redo2", "Redo (builder settings)", "Edit", self.redo, "ctrl+shift+z")
        self.history = History()
        if getattr(self.s, "saved_snapshot", None) is None:
            self.mark_saved()  # what the app opened with counts as saved
        self._history_df = id(self.s.df)
        self.history.record(self.s.spec)
        ui.timer(0.5, self._record_history)
        add("view.start", "Start page", "View", self.start_page, "ctrl+shift+h", hint="welcome recent examples new")
        add("view.explorer", "Experiment explorer (side panel)", "View", self.toggle_explorer, "ctrl+b",
            hint="experiments sidebar list")
        self.build_explorer()
        sh.install_keys()
        ui.on("gp_report_error", lambda: support.open_dialog("report"))
        add("view.notices", "Notifications (errors and warnings)", "View", self.notices_dialog, "ctrl+shift+m",
            hint="errors warnings messages")
        sh.status_bar([("file", "description", "The project or experiment file this session was opened from / "
                                               "saved to"),
                       ("data", "table_view", "Loaded data"),
                       ("model", "hub", "Kernel"),
                       ("_space", "radio_button_unchecked", "Last run / running"),
                       ("rec", "speed", "Recording (Trainer setup): click to change",
                        lambda: self.show_view("train")),
                       ("notices", "notifications", "Errors and warnings of this session (Ctrl+Shift+M)",
                        lambda: self.notices_dialog()),
                       ("gp", "memory", "GP+ in use (Help > About for details)")])
        try:
            from . import runenv

            sw = runenv.software()
            gp = f"GP+ {sw.get('gpplus') or '?'}" + (f" · {sw['gpplus_git_branch']}" if sw.get("gpplus_git_branch") else "")
        except Exception:  # noqa: BLE001
            gp = "GP+"
        sh.set_status("gp", gp)
        self.update_status()
        ui.timer(1.0, self.update_status)
        if self.prefs.show_start and not getattr(type(self), "_start_shown", False):
            type(self)._start_shown = True  # once per app start, not on every page reload
            client = ui.context.client

            async def show_start():
                try:
                    await client.connected(timeout=30)  # a dialog opened before the browser connects is lost
                    with client.layout:
                        self.start_page()
                except Exception as exc:  # noqa: BLE001  (the start page is a convenience)
                    print(f"start page: {exc!r}")
            ui.timer(0.5, show_start, once=True)

    def _record_history(self) -> None:
        """Keep an undo step when the builder settings changed (new data starts a new history)."""
        if self._suspend:
            return
        if id(self.s.df) != self._history_df:
            self._history_df = id(self.s.df)
            self.history = History()
        self.history.record(self.s.spec)

    def _after_history(self, what: str, ok: bool) -> None:
        if not ok:
            ui.notify(f"Nothing to {what.lower()}", type="info")
            return
        self._suspend = True
        try:
            self.s.changed()
            self.hyper_editor.refresh()
            self.loss_panel.refresh()
        finally:
            self._suspend = False
        self.log(f"{what}: builder settings")

    def undo(self) -> None:
        self._record_history()  # the latest edit counts as a step first
        self._after_history("Undo", self.history.undo(self.s.spec))

    def redo(self) -> None:
        self._after_history("Redo", self.history.redo(self.s.spec))

    def update_status(self) -> None:
        """Refresh the status bar texts (cheap: plain attributes and the bar's own labels)."""
        sh, s = self.shell, self.s
        f = getattr(s, "experiment_file", None) or s.project_file
        sh.set_status("file", (Path(f).name if f else "unsaved session") + (" •" if self.is_dirty() else ""))
        if s.df is not None:
            sh.set_status("data", f"{s.df.shape[0]} rows × {s.df.shape[1]} columns")
        else:
            sh.set_status("data", "no data")
        try:
            from .summary import kernel_text

            sh.set_status("model", kernel_text(s.spec))
        except Exception:  # noqa: BLE001
            sh.set_status("model", "-")
        sh.set_status("_space", getattr(getattr(self, "bar_status", None), "text", "") or "ready")
        try:  # remember the shown view for the next session
            sec = self.section_tabs.value
            s.view = self.view_tabs[sec].value if sec in self.view_tabs else s.view
        except Exception:  # noqa: BLE001
            pass
        sh.set_status("rec", f"Recording: {RECORDINGS.get(s.spec.train.recording, '?')}")
        n_err = sum(1 for _, kind, _ in NOTICES if kind == "error")
        sh.set_status("notices", f"{n_err} error{'s' if n_err != 1 else ''}" if n_err else "no errors")
