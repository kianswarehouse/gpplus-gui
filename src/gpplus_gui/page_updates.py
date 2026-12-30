"""The "!" on Restart when the code on disk is newer, and the upstream checks.

A mixin of :class:`gpplus_gui.app.MainPage`: the methods use ``self`` (the page) and the names of
``pagecommon``. Moved here from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class UpdatesMixin:
    # ------------------------------------------------------------------ "!" when the code on disk is newer
    def check_updates(self) -> None:
        """Local: the GUI's or GP+'s checkout moved or its files changed since this process started. Remote: the
        branch's upstream has newer commits (read-only check in the background, see start_upstream_checks)."""
        notes, remote = [], []
        for snap in updates.SNAPSHOTS:
            try:
                change = updates.check(snap)
            except Exception:  # noqa: BLE001  (never disturb the app over this)
                change = None
            if change:
                notes.append(updates.describe(change))
        for r in list(UPSTREAM.values()):
            if r:
                remote.append(f"Update available on {r['remote']} for {r['label']} "
                              f"({r['local'][:7]} here, {r['remote_commit'][:7]} there): run git pull, then Restart.")
        lines = notes + remote
        for line in lines:
            if line not in self._update_logged:
                self._update_logged.add(line)
                self.log(f"[update] {line}")
        self._update_note = "\n".join(lines)
        if not lines:
            self.update_badge.set_visibility(False)
            self.update_tip.text = self._restart_tip
            self.restart_btn.set_visibility(can_restart())
            return
        self.update_badge.props(f"color={'orange' if notes else 'light-blue-6'}")
        self.update_badge.text = "!" if notes else "↑"
        self.update_badge.set_visibility(True)
        self.restart_btn.set_visibility(True)
        extra = ("" if not notes else "\nRuns already use the new code on disk (each run starts a new Python); "
                 "restart to update the app itself.")
        self.update_tip.text = ("Newer code than this build:\n" + self._update_note + extra
                                + ("\nClick to restart." if can_restart() else
                                   "\nClose and start gpplus-gui again to load it."))

    def show_update_note(self) -> None:
        ui.notify(self._update_note or "This build is current.", multi_line=True, timeout=10000)

    def settings_runs(self, draft: dict) -> None:
        """Settings > Runs: the copy of every run (so the Runs menu can reopen each) and the run overlay."""
        ui.label("Runs").classes("font-medium")
        ui.checkbox("Keep a copy of every run in the project folder's runs/<model name>/ folder",
                    value=draft["archive_runs"], on_change=lambda e: draft.update(archive_runs=bool(e.value))) \
            .props("dense").classes("text-sm") \
            .tooltip("The script always writes <model>.gprun, so the next run with the same name replaces it. "
                     "With this on, each run is also copied as <model>_<date-time>.gprun, and every run in the "
                     "Runs menu can be reopened, overlaid or deleted.")
        with ui.row().classes("items-center gap-2"):
            number_field("Keep at most this many runs per model (0 = all)", value=draft["keep_runs"], min=0,
                         step=1, format="%d", integer=True,
                         on_commit=lambda v: draft.update(keep_runs=int(v or 0))) \
                .props("dense outlined").classes("w-80") \
                .tooltip("Oldest copies are deleted first, after each run. Only the copies in runs/ are deleted, "
                         "never the script's own files.")
        ui.checkbox("Include the computer's name in each run's Run info",
                    value=draft["include_hostname"], on_change=lambda e: draft.update(include_hostname=bool(e.value))) \
            .props("dense").classes("text-sm") \
            .tooltip("Run info records when a run happened, the software versions and the computer (CPU, cores, "
                     "RAM, GPU). Turn this off to leave the computer's name out, e.g. before sharing run files.")
        ui.checkbox("Check the branch's upstream (e.g. origin/main on GitHub) for updates",
                    value=draft["check_upstream"], on_change=lambda e: draft.update(check_upstream=bool(e.value))) \
            .props("dense").classes("text-sm") \
            .tooltip("Read only: git ls-remote asks the upstream for its newest commit; nothing is fetched, pulled or "
                     "changed. A blue ↑ on the Restart button means run git pull, then Restart. Branches without "
                     "an upstream (a local dev branch) are skipped. Local changes (new commits, edited files) always "
                     "show an orange !.")
        number_field("Check every (hours)", value=draft["check_upstream_hours"], min=0.25, max=168, step=1,
                     on_commit=lambda v: draft.update(check_upstream_hours=float(v))).props("dense outlined") \
            .classes("w-48")
        ui.checkbox("Allow run overlay: draw another run over the Training view's plots (Runs menu)",
                    value=draft["allow_overlay"], on_change=lambda e: draft.update(allow_overlay=bool(e.value))) \
            .props("dense").classes("text-sm")

    def settings_layout(self, layout: dict) -> None:
        """Settings > Layout: every layout choice, defaults = the usual look. Saved in ~/.gpplus_gui/ui.json."""
        with ui.row().classes("w-full items-center"):
            ui.label("Layout").classes("font-medium")
            ui.space()
            ui.button("Reset layout to defaults", icon="restart_alt",
                      on_click=lambda: self.apply_layout(None)).props("flat dense no-caps size=sm") \
                .tooltip("Every choice below and the remembered panel sizes (closes Settings and reloads the page)")
        ui.label("Applied when you press Save: the page reloads (your data, settings and results stay). "
                 "Panel sizes you drag are remembered by themselves.").classes("text-xs text-grey-7")

        def pick(key, label, tip=""):
            el = ui.select(CHOICES[key], label=label, value=layout[key],
                           on_change=lambda e: layout.update({key: e.value})) \
                .props("dense outlined options-dense").classes("w-full")
            if tip:
                el.tooltip(tip)

        with ui.grid(columns=2).classes("w-full gap-2"):
            pick("step_style", "Builder steps", "Vertical sections: the three sections stacked on the left; open "
                 "as many as you like; each one's Open editor shows its view on the right. Vertical stepper: one "
                 "section at a time, and the view on the right follows the step. One row: the sections side by "
                 "side at the top of the builder, steps below them.")
            pick("substep_style", "Sub-sections",
                 "The steps inside each section (Load, Variables, Preprocessing; Kernel, ...): dropdowns stacked "
                 "vertically that open and close on their own, or tabs in one row that show one step at a time.")
            pick("console_side", "Console position")
            pick("console_start", "Console when the app opens",
                 "The console can be folded to one line (click its title). This picks how it starts.")
            pick("chips", "Experiment bar: setup chips")
            pick("code_mode", "Code panel")
            ui.select({k: k for k in CODE_WIDTHS}, label="Code panel width", value=layout["code_width"],
                      on_change=lambda e: layout.update(code_width=e.value)).props("dense outlined options-dense")
            pick("density", "Density")
            ui.select({v: f"{v}%" for v in TEXT_SIZES}, label="Text size", value=layout["text_size"],
                      on_change=lambda e: layout.update(text_size=int(e.value))) \
                .props("dense outlined options-dense")
            number_field("Builder panel width (px)", value=layout["builder_width"], min=320, max=1200, step=20,
                         format="%d", integer=True, on_commit=lambda v: layout.update(builder_width=int(v))) \
                .props("dense outlined")
        with ui.row().classes("gap-4"):
            ui.checkbox("Night mode (also the sun / moon button in the header)", value=layout["dark"],
                        on_change=lambda e: layout.update(dark=bool(e.value))).props("dense")
            ui.checkbox("Show the experiment bar", value=layout["show_bar"],
                        on_change=lambda e: layout.update(show_bar=bool(e.value))).props("dense").classes("text-sm")
            ui.checkbox("Training view: \"Show and order\" panel open", value=layout["show_order_open"],
                        on_change=lambda e: layout.update(show_order_open=bool(e.value))) \
                .props("dense").classes("text-sm")
            ui.checkbox("Colour every fold when showing all folds", value=layout["color_all_folds"],
                        on_change=lambda e: layout.update(color_all_folds=bool(e.value))).props("dense") \
                .classes("text-sm").tooltip("Off: with every fold ticked (4 or more folds), all use the blue / red "
                                            "scheme; 2-3 folds are always coloured apart. On: a colour pair each "
                                            "(more than 10 folds: grey restarts, coloured picks).")
            ui.checkbox("Plot box outlines", value=layout["plot_outlines"],
                        on_change=lambda e: layout.update(plot_outlines=bool(e.value))) \
                .props("dense").classes("text-sm").tooltip("A light grey outline around each plot in the Training view")

    def apply_layout(self, layout: Optional[dict]) -> None:
        """Save the Layout choices (None: reset them and the panel sizes) and rebuild the page with them."""
        if layout is None:
            self.prefs.reset_layout()
        else:
            for k, v in layout.items():
                setattr(self.prefs, k, v)
        changed = layout is None or self.prefs.layout() != UiPrefs.load().layout()
        self.prefs.checked().save()
        self._prefs_dirty = False
        if not changed:
            return
        if self.runner.running:
            ui.notify("Layout saved: it applies when you reload the page after the run (F5).", type="info")
            return
        if SETTINGS.restore_session:
            SESSION.save(self.s)
        ui.navigate.reload()
