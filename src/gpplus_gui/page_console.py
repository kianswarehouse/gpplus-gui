"""The console, the code panel and the run / export actions.

A mixin of :class:`gpplus_gui.app.MainPage`: the methods use ``self`` (the page) and the names of
``pagecommon``. Moved here from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class ConsoleMixin:
    # ------------------------------------------------------------------ console
    def build_console(self) -> None:
        """The console under the views. Fold it to a one-line bar (showing the last line) to give the views the
        height; drag its top edge to resize. Both are remembered."""
        with ui.column().classes("w-full h-full gap-0 px-2 pb-1") as self.console_box:
            with ui.row().classes("gp-console-head items-center w-full no-wrap gap-2"):
                self.console_toggle = ui.button(icon="expand_more", on_click=self.toggle_console) \
                    .props("flat dense round size=sm").tooltip("Fold or unfold the console")
                with ui.row().classes("items-center no-wrap gap-1 cursor-pointer").on("click", self.toggle_console):
                    ui.icon("terminal", size="18px")
                    ui.label("Console").classes("font-medium text-sm")
                self.run_status = ui.label("").classes("text-xs text-grey-7 shrink-0")
                self.last_line = ui.label("").classes("gp-last-line text-grey-7 grow min-w-0")
                ui.label("Verbose").classes("text-xs text-grey-7 shrink-0")
                self.verbose_select = ui.select(VERBOSE_MENU, value=self.verbose_level(), on_change=self.set_verbose) \
                    .props("dense outlined options-dense").classes("w-48 text-xs shrink-0") \
                    .tooltip("How much GPplus prints in the scripts the GUI runs. All five levels are in Settings.")
                self.follow = ui.switch("Follow", value=True).props("dense").classes("text-xs shrink-0") \
                    .tooltip("Keep scrolling to the newest output")
                ui.button(icon="delete_sweep", on_click=lambda: self.console.clear()).props("flat dense round size=sm") \
                    .tooltip("Clear")
            self.console = ui.log(max_lines=5000).classes("w-full text-xs gp-soft").style("flex: 1 1 0; min-height: 0")
        self._last_line = ""
        self._sync_console_head()
        self.log(f"GP+ GUI ready. GPplus {adapter.gpplus_version()}. Project folder: {self.s.project_dir}")

    @property
    def console_open(self) -> bool:
        return self.prefs.console_open

    def toggle_console(self) -> None:
        self.set_console_open(not self.console_open)

    def set_console_open(self, on: bool) -> None:
        self.console_split.value = self.prefs.console_height if on else CONSOLE_BAR
        self._remember(console_open=on)
        self._sync_console_head()

    def on_console_drag(self, e) -> None:
        """Dragging the console's top edge: taller than its title bar opens it (and sets its height)."""
        v = int(e.value or CONSOLE_BAR)
        on = v > CONSOLE_BAR + 24
        if on:
            self._remember(console_height=v)
        if on != self.prefs.console_open:
            self._remember(console_open=on)
            self._sync_console_head()

    def _sync_console_head(self) -> None:
        on, right = self.prefs.console_open, self.prefs.console_side == "right"
        icon = ("chevron_right" if on else "chevron_left") if right else ("expand_more" if on else "expand_less")
        self.console_toggle.props(f"icon={icon}")
        self.last_line.text = "" if on or right else self._last_line[:400]
        if right and not on:  # folded at the right: a thin strip with only the unfold button
            self.console_box.classes(add="gp-console-thin")
        elif right:
            self.console_box.classes(remove="gp-console-thin")

    def pump_console(self) -> None:
        lines = self.runner.drain()
        for line in lines:
            self.console.push(line)
        if lines:
            self._show_last_line(lines[-1])
        if lines and self.follow.value:
            ui.run_javascript(f'getElement({self.console.id}).$refs.qRef.setScrollPosition("vertical", 1e9)')
        running = self.runner.running
        if running:
            self.run_status.text = "running..."
            self.poll_live()
        elif self.run_status.text == "running...":
            stopped = getattr(self, "stopped_by_user", False)
            self.run_status.text = "stopped" if stopped else f"finished (exit code {self.runner.return_code})"
            self.last_exit = "stopped" if stopped else self.runner.return_code
            self.end_live()
            self.after_run()
            if self.last_exit not in (None, 0, "stopped") and not self.console_open:
                self.set_console_open(True)  # the error is in the console
            self.refresh_bar_status()
        if hasattr(self, "run_button"):
            self.run_button.set_enabled(not running)
            self.stop_button.set_enabled(running)
        if self.bar_run.enabled == running:
            self.bar_run.set_enabled(not running)
            self.bar_stop.set_enabled(running)

    # ------------------------------------------------------------------ code panel
    def build_code_panel(self) -> None:
        with ui.column().classes("w-full h-full gap-1 p-2"):
            with ui.row().classes("items-center w-full"):
                ui.label("Generated script").classes("font-medium")
                self.code_badge = ui.badge("generated", color="positive")
                ui.space()
                ui.button("Reset to choices", icon="restart_alt", on_click=self.reset_code).props("flat dense no-caps")
                ui.button("Run", icon="play_arrow", on_click=self.run_script).props("flat dense no-caps color=positive")
                ui.toggle({k: k for k in CODE_WIDTHS}, value=self.prefs.code_width, on_change=self.set_code_width) \
                    .props("dense no-caps unelevated size=sm toggle-color=grey-8").tooltip("Panel width")
                ui.button(icon="close", on_click=lambda: self.code_drawer.hide()).props("flat dense round size=sm") \
                    .tooltip("Hide the script")
            ui.label("This is the script the Run button executes. Edit it freely; your edits are kept "
                     "until you press Reset.").classes("text-xs text-grey-7")
            self.code = ui.codemirror("", language="Python", on_change=self.on_code_edit).classes("w-full grow text-xs")

    def set_code_width(self, e) -> None:
        if e.value in CODE_WIDTHS:
            self.code_drawer.props(f"width={CODE_WIDTHS[e.value]}")
            self._remember(code_width=e.value)

    def on_code_edit(self, e) -> None:
        if self._suspend:
            return
        try:
            generated = self.s.generated_script()
        except Exception:  # noqa: BLE001
            generated = None
        if e.value != generated:
            self.s.code_override = e.value
            self.code_badge.text, self.code_badge.props["color"] = "edited by you", "warning"
            self.code_badge.update()

    def reset_code(self) -> None:
        self.s.code_override = None
        self.refresh_code()

    def refresh_code(self) -> None:
        if self.s.code_override is not None:
            return
        try:
            text = self.s.generated_script()
        except Exception as exc:  # noqa: BLE001
            text = f"# The script is not ready yet:\n# {exc}\n"
        self._suspend = True
        try:
            self.code.value = text
        finally:
            self._suspend = False
        self.code_badge.text, self.code_badge.props["color"] = "generated", "positive"
        self.code_badge.update()

    # ------------------------------------------------------------------ actions
    def on_state_change(self) -> None:
        if self.s.df is not None:
            self.data_info.text = (f"{len(self.s.df)} rows x {len(self.s.df.columns)} columns"
                                   + (f" from {Path(self.s.spec.data.path).name}" if self.s.spec.data.path else
                                      " (generated, kept in memory)" if self.s.spec.data.generator else
                                      " from Python arrays"))
            if self.s.spec.data.path and not self.path_input.value:
                self.path_input.value = self.s.spec.data.path
        self.mvmf_note.text = ("Categorical or source variables are in use, so the kernel is wrapped in GPplus's "
                               "MVMF kernel automatically." if self.s.spec.uses_mvmf else "")
        self.zdim_input.set_visibility(self.s.spec.uses_mvmf)
        self.kernel_simple_box.set_visibility(not self.s.spec.kernel.custom)
        self.ard_switch.set_visibility(not self.s.spec.kernel.custom)
        self.scale_switch.set_visibility(not self.s.spec.kernel.custom)
        self.kernel_step_equation.refresh()
        self.composer.maybe_refresh()
        self.cov_kernel = None
        self.variables_list.refresh()
        self.advice_box.refresh()
        self.data_view.refresh()
        self.prep_view.refresh()
        self.cov_view.refresh()
        self.model_view.refresh()
        self.hyper_starts = None
        if (hyper.relevant_kinds(self.s.spec) != getattr(self, "_hyper_kinds", None)
                or self.s.spec.kernel.likelihood != getattr(self, "_hyper_lik", None)
                or self.s.spec.uses_priors != getattr(self, "_hyper_priors_on", None)):
            self.hyper_editor.refresh()  # only when the model gained or lost a kind (or the noise's constraint
            # changed meaning with the likelihood, or the loss turned the priors on or off): keeps the focus while typing
            self.loss_panel.refresh()
        if self.section_tabs.value == "gp" and self.view_tabs["gp"].value == "hyper":
            self.hyper_view.refresh()
        self.refresh_code()
        self.refresh_bar()

    def run_script(self) -> None:
        if self.runner.running:
            ui.notify("A run is already in progress.", type="warning")
            return
        problems = self.s.problems()
        if problems and self.s.code_override is None:
            ui.notify(" ".join(problems), type="warning")
            return
        try:
            path = self.s.write_script()
            self.log(f"$ python {path}")
            import time

            self.run_started = time.time()
            env = self.start_live() if self.s.spec.train.record and self.s.code_override is None else {}
            env.update(SETTINGS.script_env())
            self.runner.start(path, cwd=self.s.out_dir, env=env)
            self.run_status.text = "running..."
            self.last_exit = None
            self.stopped_by_user = False
            self.refresh_bar_status()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not start the script", exc)
