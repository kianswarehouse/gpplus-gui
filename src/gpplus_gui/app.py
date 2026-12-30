"""The GP+ GUI window.

Layout
------
* Left: the builder, three linked sections, each with its own steps:
  1. Data (load, variables, preprocessing), 2. GP setup (kernel, mean and likelihood,
  initializations and priors), 3. Trainer setup (optimizer, train and export).
* Right top: the views of the same three sections (data, preprocessing | covariance, model
  structure, inits and priors | training). Picking a section or step on one side shows it on the other.
* Right bottom: the console, showing GUI messages and the output of the running script.
* Code drawer (toggle in the header): the single Python script your choices produce.
  You can edit it and run your edited version.
"""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403  (imports, singletons, constants, helpers)
from .page_shell import ShellMixin
from .page_tools import ToolsMixin
from .page_updates import UpdatesMixin
from .page_builder import BuilderMixin
from .page_hyper import HyperStepMixin
from .page_trainer import TrainerStepMixin
from .page_views import ViewsMixin
from .page_console import ConsoleMixin
from .page_training import TrainingMixin
from .page_files import FilesMixin


class MainPage(ShellMixin, ToolsMixin, UpdatesMixin, BuilderMixin, HyperStepMixin, TrainerStepMixin,
               ViewsMixin, ConsoleMixin, TrainingMixin, FilesMixin):
    """Builds the page and wires every control to the shared AppState."""

    def __init__(self, state: AppState, runner: ScriptRunner):
        self.s = state
        self.runner = runner
        self.cov_kernel = None
        self.cov_points: Optional[np.ndarray] = None
        self.preview_var: Optional[str] = None
        self.prep_hidden: set[str] = set()
        self._last_folds: Optional[folds.FoldSpec] = None  # brought back when you switch to folds again
        self.view_sets = dataviews.default_sets()  # Data tab: which rows and plots each set shows
        self._views_df = None  # the data frame the view sets were made for
        self.var_order: Optional[list[str]] = None  # display order of variables (None: outputs first), by dragging
        self._drag_key: Optional[str] = None
        self.run: Optional[GPRun] = None  # the .gprun shown in the Training tab (a MultiRun for several folds)
        self.fold_choice: list[int] = []  # folds shown together in the Training tab
        self.run_started: Optional[float] = None
        self.gen = state.gen
        self.live: Optional[livetrace.LiveRun] = None  # what the running script's restarts wrote so far
        self.live_charts: dict = {}
        self.live_zoom: dict = {}  # live plot key -> the zoom the user set (chartzoom.ranges_from)
        self.live_polled = 0.0
        self.charts: dict[str, dict] = {}  # every chart of the run on show, by key
        self.boxes: dict[str, str] = {}  # summary box label -> value
        self.layout = trainlayout.Layout.load()
        self._layout_drag = None  # (kind, key) being dragged in the Training tab
        self._lp_rows, self._lp_arrows, self._lp_checks, self._lc_items = {}, {}, {}, {}
        self._suspend = False
        self.composer = KernelComposer(lambda: self.s.spec, self.on_kernel_change)
        self.cov_min_eig: Optional[float] = None
        self.cov_max = 1.0
        self.section_tabs = None  # right side: the three sections (built after the left side)
        self._linking = False  # guards the left <-> right section sync against loops
        self.sections_mode = False  # builder as open / close sections (Settings > Layout); set in build_builder
        self.stepper, self.section_exp = None, {}
        self.step_tabs: dict = {}  # section -> its ui.tabs of steps (left)
        self.view_tabs: dict = {}  # section -> its ui.tabs of views (right)
        self.hyper_starts: Optional[dict] = None  # restart starting values per kind, for the plots
        self.hyper_note = ""
        self.last_exit: Optional[int] = None  # exit code of the last run (None: none yet, or one is running)
        self.overlay_rec: Optional[dict] = None  # a run of the Runs menu drawn over the Training view's plots
        self.overlay_charts: dict = {}
        self.overlay_fold: Optional[int] = None

    @property
    def fold_runs(self) -> list[Path]:
        """Run files of the last multi-fold run (kept on the shared state, so they survive a reload).
        Only ``_fold<k>`` files: a session saved before this check may also list the plain run file."""
        return [p for p in self.s.fold_runs if _fold_of(p) is not None]

    @fold_runs.setter
    def fold_runs(self, value: list[Path]) -> None:
        self.s.fold_runs = list(value)

    # ------------------------------------------------------------------ helpers
    def log(self, msg: str) -> None:
        self.console.push(msg)
        self._show_last_line(msg)

    def _show_last_line(self, msg: str) -> None:
        """The folded console shows its newest line."""
        msg = str(msg).strip().splitlines()[-1] if str(msg).strip() else ""
        if msg:
            self._last_line = msg
            if not self.prefs.console_open and self.prefs.console_side != "right":
                self.last_line.text = msg[:400]

    def fail(self, what: str, exc: Exception) -> None:
        NOTICES.append((time.strftime("%H:%M:%S"), "error", f"{what}: {exc}"))
        ui.notify(f"{what}: {exc}", type="negative", multi_line=True,
                  actions=[{"label": "Report", "color": "white",
                            ":handler": "() => emitEvent('gp_report_error')"}])
        self.log(f"[error] {what}: {exc}")
        self.log(traceback.format_exc().strip().splitlines()[-1])
        traceback.print_exc()  # full traceback in the terminal that started the GUI

    # ---- unsaved changes: the builder settings against the last save / open
    def mark_saved(self) -> None:
        from .history import snapshot

        self.s.saved_snapshot = snapshot(self.s.spec)

    def is_dirty(self) -> bool:
        from .history import snapshot

        saved = getattr(self.s, "saved_snapshot", None)
        return saved is not None and snapshot(self.s.spec) != saved

    def confirm_discard(self, action, what: str = "continue") -> None:
        """Run ``action`` now, or after asking when the builder has unsaved changes."""
        if not self.is_dirty():
            out = action()
            if hasattr(out, "__await__"):
                import asyncio

                asyncio.ensure_future(out)
            return
        with ui.dialog() as d, ui.card():
            ui.label("The builder has unsaved changes").classes("font-medium")
            ui.label(f"Save them first, or discard them and {what}?").classes("text-sm text-grey-8")

            def go(save: bool):
                d.close()
                if save:
                    self.save_experiment_dialog()
                    return
                self.mark_saved()
                out = action()
                if hasattr(out, "__await__"):
                    import asyncio

                    asyncio.ensure_future(out)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=d.close).props("flat")
                ui.button("Discard", on_click=lambda: go(False)).props("flat color=negative")
                ui.button("Save as experiment...", icon="save", on_click=lambda: go(True)).props("unelevated")
        d.open()

    def touch(self) -> None:
        """Call after any spec change: refresh everything that depends on it."""
        if not self._suspend:
            self.s.changed()

    # ------------------------------------------------------------------ build
    def build(self) -> None:
        ui.add_head_html(STYLE)
        ui.add_head_html(chartzoom.PAGE_JS + PLOT_GRID_JS)
        self.prefs = UiPrefs.load()
        self._prefs_dirty = False
        p = self.prefs
        ui.add_head_html(DARK_CSS)
        ui.add_head_html(shell.STATUS_CSS)
        ui.add_head_html(figexport.FIG_JS)
        self.dark = ui.dark_mode(bool(p.dark))
        self.shell = shell.Shell()
        if p.density == "compact":
            ui.add_head_html(COMPACT_CSS)
        if p.text_size != 100:
            ui.add_head_html(text_size_css(p.text_size))
        if not p.show_bar:
            ui.add_head_html("<style>:root{--gp-bar:0px}</style>")
        p.console_open = p.console_starts_open()
        with ui.header().classes("items-center no-wrap gap-2 py-0 px-3 bg-slate-800 gp-header"):
            ui.button(icon="view_sidebar", on_click=lambda: self.toggle_explorer()) \
                .props("flat round dense color=white").tooltip("Experiment explorer (Ctrl+B)")
            ui.label("GP+ GUI").classes("text-base font-semibold whitespace-nowrap")
            ui.badge("beta", color="orange").props("rounded").classes("mr-1") \
                .tooltip("Beta: expect rough edges; please use (?) > Report / ask")
            self.mode = ui.toggle({"builder": "Builder", "study": "Studies (in progress)",
                                   "bench": "Benchmarks (in progress)"},
                                  value="builder",
                                  on_change=self.on_mode).props("dense no-caps toggle-color=white toggle-text-color=dark "
                                                                "color=slate-700 text-color=white")
            ui.space()
            with ui.row().classes("items-center no-wrap gap-1") as self.project_actions:
                ui.input(placeholder="Model name").bind_value(self.s.spec, "name") \
                    .props("dense dark standout hide-bottom-space").classes("w-36") \
                    .tooltip("Model name: the script, run files and exports are named after it") \
                    .on("blur", lambda: self.touch())
                ui.button("New", icon="note_add", on_click=self.confirm_new_session) \
                    .props("flat dense no-caps color=white") \
                    .tooltip("Start over with no data and default settings (the last session is restored "
                             "automatically when the app starts)")
                ui.button("Open", icon="folder_open",
                          on_click=lambda: self.confirm_discard(self.open_project_dialog, "open a project")) \
                    .props("flat dense no-caps color=white") \
                    .tooltip("Open a .gpplus.json project: the project folder's projects, recent ones, or Browse...")
                with ui.dropdown_button("Save", icon="save", split=True, auto_close=True, on_click=self.save_project) \
                        .props("flat dense no-caps color=white") as save_btn:
                    ui.item("Save", on_click=self.save_project)
                    ui.item("Save as...", on_click=self.save_project_as)
                    ui.separator()
                    ui.item("Save experiment (setup + data + trained model)...", on_click=self.save_experiment_dialog)
                save_btn.tooltip("Save the project (.gpplus.json) to its file; the arrow: Save as... (pick a folder "
                                 "and a name), or save everything as an experiment (.gpexp)")
                ui.button("Experiments", icon="science", on_click=self.experiments_dialog) \
                    .props("flat dense no-caps color=white") \
                    .tooltip("Experiments: files holding the whole setup, the data and the trained model, so you can "
                             "switch between problems and models and see their results without retraining")
            self.code_btn = ui.button("Code", icon="code", on_click=lambda: self.code_drawer.toggle()) \
                .props("flat dense no-caps color=white").tooltip("Show or hide the generated script")
            self.verbosity_badge = ui.badge(VERBOSITY[SETTINGS.verbosity][0], color="slate-600") \
                .tooltip("GPplus verbosity (Settings)")
            restart_tip = "Restart the app to load code changes (your data and settings come back)"
            with ui.button(icon="restart_alt" if can_restart() else "update",
                           on_click=self.confirm_restart if can_restart() else self.show_update_note) \
                    .props("flat round color=white") as self.restart_btn:
                self.update_badge = ui.badge("!", color="orange").props("floating rounded")
                self.update_tip = ui.tooltip(restart_tip).classes("whitespace-pre-line").style("max-width: 34rem")
            self.update_badge.set_visibility(False)
            self.restart_btn.set_visibility(can_restart())  # without the supervisor: shown only when code changed
            self._restart_tip = restart_tip
            self.dark_btn = ui.button(icon="light_mode" if self.prefs.dark else "dark_mode", on_click=self.toggle_dark) \
                .props("flat round color=white").tooltip("Night mode on / off")
            ui.button(icon="help_outline", on_click=lambda: support.open_dialog()).props("flat round color=white") \
                .tooltip("Help & Support: how to use each page, and a form to report a bug or ask a question")
            ui.button(icon="settings", on_click=self.settings_dialog).props("flat round color=white") \
                .tooltip("Settings: GPplus verbosity, benchmark repository")

        self.build_shell()
        # Wide windows show the script beside the builder; below 1600 px it slides over the views instead of
        # squeezing everything (click outside it to close).
        with ui.right_drawer(value=False).props(f"width={CODE_WIDTHS[self.prefs.code_width]} bordered "
                                                f"breakpoint={self.prefs.code_breakpoint()}") \
                .classes("p-0") as self.code_drawer:
            self.build_code_panel()

        self.early_notice()
        with ui.column().classes("w-full gap-0") as self.builder_area:
            self.build_experiment_bar()
            # Sizes in pixels (remembered): the builder keeps its width and the console its height on any screen.
            with ui.splitter(value=self.prefs.builder_width, limits=(320, 1100),
                             on_change=lambda e: self._remember(builder_width=int(e.value))) \
                    .props("unit=px").classes("w-full") \
                    .style("height: calc(100vh - var(--gp-top) - var(--gp-bar) - var(--gp-foot, 0px))") as split:
                with split.before:
                    with ui.scroll_area().classes("w-full h-full"):
                        self.build_builder()
                with split.after:
                    right = self.prefs.console_side == "right"  # Settings > Layout: console below or beside
                    with ui.splitter(horizontal=not right, reverse=True, limits=(CONSOLE_BAR, 2000),
                                     value=self.prefs.console_height if self.prefs.console_open else CONSOLE_BAR,
                                     on_change=self.on_console_drag) \
                            .props("unit=px").classes("w-full h-full") as self.console_split:
                        with self.console_split.before:
                            self.build_viz()
                        with self.console_split.after:
                            self.build_console()
                    if right:
                        self.console_box.classes("gp-console-right")
        with ui.column().classes("w-full gap-0") as self.bench_area:
            self.bench = BenchmarkPage(BENCH, self.settings_dialog, lambda: self.mode.set_value("study"))
            self.bench.build()
        self.bench_area.set_visibility(False)
        with ui.column().classes("w-full gap-0") as self.study_area:
            self.study_page = StudyPage(STUDY, lambda: self.s.spec)
            self.study_page.build()
        self.study_area.set_visibility(False)

        self.s.on_change(self.on_state_change)
        ui.timer(0.25, self.pump_console)
        ui.timer(3.0, self.autosave)
        ui.timer(1.0, self.refresh_bar_status)
        self._update_note, self._update_logged = "", set()
        ui.timer(30.0, self.check_updates)
        ui.timer(2.0, self.check_updates, once=True)
        start_upstream_checks()
        if self.s.df is not None:
            self.s.changed()
        else:
            self.refresh_bar()
        self.restore_run()

    # ------------------------------------------------------------------ experiment bar
    def build_experiment_bar(self) -> None:
        """Always on show above the builder: what is set up (click a part to go to its step), whether it can
        run, Run / Stop, the Results view and the last runs, to change one thing, run again and compare."""
        with ui.row().classes("gp-bar w-full items-center no-wrap gap-2 px-3") as bar:
            self.chip_data = self._bar_chip("table_view", "blue-8", lambda: self.show_view("data"))
            self.chip_model = self._bar_chip("hub", "deep-purple-6", lambda: self.show_view("cov"))
            self.chip_train = self._bar_chip("model_training", "teal-8", lambda: self.goto_step("trainer", "optim"))
            ui.space()
            with ui.row().classes("items-center no-wrap gap-1 min-w-0"):
                self.bar_icon = ui.icon("radio_button_unchecked", size="18px", color="grey-6")
                self.bar_status = ui.label("").classes("gp-status text-grey-9")
                self.bar_status_tip = ui.tooltip("")
            with ui.button("Runs", icon="history").props("flat dense no-caps color=grey-9") \
                    .classes("gp-wide-label") as self.runs_btn:
                with ui.menu().props("anchor='bottom right' self='top right'") as self.runs_menu:
                    self.runs_list()
            self.runs_btn.tooltip("This session's runs and their test scores: compare them, click one to show it")
            ui.button("Results", icon="insights", on_click=lambda: self.show_view("train")) \
                .props("flat dense no-caps color=teal-8").classes("gp-wide-label") \
                .tooltip("The Training view: live plots and the last run")
            self.bar_run = ui.button("Run", icon="play_arrow", color="positive", on_click=self.run_script) \
                .props("dense unelevated no-caps").classes("px-3") \
                .tooltip("Write the script and run it (same as Trainer setup > Train and export)")
            self.bar_stop = ui.button(icon="stop", color="negative", on_click=self.stop_script) \
                .props("dense unelevated").tooltip("Stop the running script")
            self.bar_stop.disable()
        bar.set_visibility(self.prefs.show_bar)

    def _bar_chip(self, icon: str, color: str, on_click) -> tuple:
        with ui.row().classes("gp-chip items-center no-wrap gap-1").on("click", on_click) as chip:
            ui.icon(icon, size="16px", color=color)
            text = ui.label("").classes("gp-chip-text")
            tip = ui.tooltip("")
        text.set_visibility(self.prefs.chips == "full")
        chip.set_visibility(self.prefs.chips != "hidden")
        return text, tip

    def goto_step(self, sec: str, step: str) -> None:
        """Open one builder step (and its view on the right)."""
        self.step_tabs[sec].set_value(step)
        self._open_section(sec)
        if self.sections_mode:
            self.open_editor(sec, step)  # a chip asks for this step: show its view too
        else:
            self.on_step(sec, step, "left")

    def refresh_bar(self) -> None:
        """The three summary chips (called on every spec change)."""
        spec, df = self.s.spec, self.s.df
        source = (Path(spec.data.path).name if spec.data.path else "generated data" if spec.data.generator
                  else "arrays from Python") if df is not None else ""
        data = summary.data_text(spec, len(df) if df is not None else None)
        for (text, tip), value, what in (
                (self.chip_data, data, f"Data{': ' + source if source else ''}. Click to open."),
                (self.chip_model, summary.model_text(spec) if df is not None else "Kernel",
                 "GP setup: the kernel (and the mean when not constant). Click to open."),
                (self.chip_train, summary.trainer_text(spec),
                 "Trainer setup: optimizer, restarts, hardware. Click to open.")):
            text.text = value
            tip.text = f"{value}\n{what}"
        self.refresh_bar_status()

    def refresh_bar_status(self) -> None:
        """Ready / what to fix / running (with the time so far) / how the last run went."""
        import time

        if not hasattr(self, "bar_status"):
            return
        problems = (["Load or generate data (1. Data > Load)."] if self.s.df is None else
                    [p for p in self.s.problems() if self.s.code_override is None])
        tip = ""
        if self.runner.running:
            secs = time.time() - self.run_started if self.run_started else 0
            icon, color, text = "hourglass_top", "teal-8", f"Running · {_secs(secs)}"
            tip = "The script is running; its output is in the console. Stop ends it."
        elif getattr(self, "last_exit", None) == "stopped":
            icon, color, text = "stop_circle", "grey-7", "Stopped (nothing saved from that run)"
            tip = "You stopped the run. Run starts it again."
        elif getattr(self, "last_exit", None) not in (None, 0):
            icon, color, text = "error", "negative", f"Last run failed (exit code {self.last_exit})"
            tip = "See the console for the error."
        elif problems:
            icon, color = "warning", "amber-9"
            text = problems[0] if len(problems) == 1 else f"{len(problems)} things to fix before running"
            tip = "\n".join(problems)
        else:
            icon, color, text = "check_circle", "positive", "Ready to run"
            recs = summary.existing(self.s.recent_runs)
            if recs:
                last = recs[0]
                prev = recs[1] if len(recs) > 1 else None
                if last.get("rrmse") is not None:
                    mean = " (output mean)" if self.s.spec.is_multi_output else ""
                    text = f"Last run: RRMSE {last['rrmse']:.4g}{mean}"
                    if prev is not None:
                        delta = summary.change_text(last["rrmse"], prev.get("rrmse"))
                        text += f" ({delta} vs previous)" if delta else ""
                    tip = (f"{last['time']}: {last.get('model') or 'edited script'}, {last.get('trainer', '')}"
                           + (f", mean of {last['folds']} folds" if last.get("folds", 1) > 1 else "")
                           + ". Runs lists every run of this session.")
        if self.bar_icon.name != icon:
            self.bar_icon.set_name(icon)
        if self.bar_icon.text_color != color:
            self.bar_icon.set_text_color(color)
        if self.bar_status.text != text:
            self.bar_status.text = text
        self.bar_status_tip.text = tip or text

    @ui.refreshable
    def runs_list(self) -> None:
        """This session's runs, newest first: scores, change vs the run before, and per run: show, overlay, delete."""
        recs = summary.existing(self.s.recent_runs)
        with ui.column().classes("p-3 gap-1"):
            ui.label("Runs in this session").classes("text-sm font-medium")
            if not recs:
                ui.label("No runs yet. Press Run: each run's test scores are listed here, newest first, with the "
                         "change against the run before it.").classes("text-xs text-grey-7 w-80")
                return

            def fmt(v):
                return "-" if v is None else f"{v:.4g}"

            heads = ["Time", "Kernel", "Trainer", "Folds", "Test RRMSE", "vs previous", "Test NIS", ""]
            overlay_on = SETTINGS.allow_overlay
            with ui.grid(columns=len(heads)).classes("gap-x-3 gap-y-0 items-center text-xs") \
                    .style("grid-template-columns: repeat(7, auto) auto"):
                for h in heads:
                    ui.label(h).classes("font-medium text-grey-8 py-1")
                for i, r in enumerate(recs):
                    prev = recs[i + 1] if i + 1 < len(recs) else None
                    gone = summary.overwritten(r)
                    shown = self.s.run_path is not None and str(self.s.run_path) in r.get("paths", [r["path"]])
                    cls = "py-1" + (" text-grey-5" if gone else "") + (" font-medium text-teal-9" if shown else "")
                    ui.label(r.get("time", "") + (" (file replaced)" if gone else "")).classes(cls)
                    ui.label(r.get("model") or "edited script").classes(cls)
                    ui.label(r.get("trainer", "")).classes(cls)
                    ui.label(str(r.get("folds", 1))).classes(cls)
                    ui.label(fmt(r.get("rrmse"))).classes(cls)
                    ui.label(summary.change_text(r.get("rrmse"), prev.get("rrmse")) if prev else "").classes(cls)
                    ui.label(fmt(r.get("nis"))).classes(cls)
                    with ui.row().classes("gap-0 no-wrap"):
                        ui.button(icon="visibility", on_click=lambda r=r: self.open_record(r["path"], r.get("mtime"))) \
                            .props("flat dense round size=sm color=teal-8").tooltip("Show in the Training view") \
                            .set_enabled(not gone)
                        if overlay_on:
                            on = self.overlay_rec is not None and self.overlay_rec.get("path") == r["path"] \
                                and self.overlay_rec.get("mtime") == r.get("mtime")
                            ui.button(icon="layers", on_click=lambda r=r, on=on: self.set_overlay(None if on else r)) \
                                .props(f"flat dense round size=sm color={'grey-10' if on else 'grey-7'}") \
                                .tooltip("Stop drawing it over the plots" if on else
                                         "Draw it over the Training view's plots (black, dashed or hollow)") \
                                .set_enabled(not gone)
                        ui.button(icon="info_outline", on_click=lambda r=r: self.run_info_dialog(r)) \
                            .props("flat dense round size=sm color=grey-7") \
                            .tooltip("Run info: when, which software, which computer").set_enabled(not gone)
                        ui.button(icon="delete_outline", on_click=lambda r=r: self.confirm_delete_run(r)) \
                            .props("flat dense round size=sm color=grey-7").tooltip("Delete this run")
            ui.label("RRMSE and NIS are the means over the folds of a multi-fold run. ▼ is better (lower). "
                     + ("Each run is kept as its own file in runs/<model name>/ (Settings > Runs)."
                        if SETTINGS.archive_runs else
                        "Copies of runs are off (Settings > Runs): runs under one model name share one file, so "
                        "only the newest of them can be shown.")).classes("text-xs text-grey-7 max-w-[44rem]")

    def _record(self, path: str, mtime=None) -> Optional[dict]:
        return next((r for r in self.s.recent_runs if r.get("path") == path and r.get("mtime") == mtime), None)

    def open_record(self, path: str, mtime=None) -> None:
        self.runs_menu.close()
        rec = self._record(path, mtime)
        if rec is None:
            return
        if summary.overwritten(rec):
            ui.notify("A later run with the same model name replaced this run's file, so it cannot be shown. "
                      "Turn on Settings > Runs > Keep a copy of every run to keep them all.", type="warning",
                      multi_line=True)
            return
        try:
            folds_ = [Path(p) for p in rec.get("paths", []) if Path(p).exists()]
            self.fold_runs = folds_ if len(folds_) > 1 else []
            self.fold_choice = [_fold_of(folds_[0])] if self.fold_runs else []
            self.show_run(Path(path))
            self.runs_list.refresh()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not open that run", exc)

    def confirm_delete_run(self, rec: dict) -> None:
        files = [Path(p) for p in rec.get("paths", [rec["path"]]) if Path(p).exists()]
        with ui.dialog() as dialog, ui.card().classes("min-w-[28rem]"):
            ui.label("Delete this run?").classes("text-base font-medium")
            ui.label(f"{rec.get('time', '')} · {rec.get('model') or 'edited script'} · RRMSE "
                     f"{rec.get('rrmse') if rec.get('rrmse') is not None else '-'}").classes("text-sm text-grey-8")
            if files:
                ui.label("These files are deleted (they cannot be brought back):").classes("text-xs text-grey-8")
                with ui.column().classes("gap-0 max-h-40 overflow-auto"):
                    for p in files:
                        ui.label(str(p)).classes("text-xs font-mono")
            if summary.overwritten(rec) or not files:
                ui.label("Its file is gone or belongs to a later run now, so only the entry is removed.") \
                    .classes("text-xs text-grey-7")
                files = []
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Delete", icon="delete", color="negative",
                          on_click=lambda: (dialog.close(), self.delete_run(rec, files)))
        dialog.open()

    def delete_run(self, rec: dict, files: list[Path]) -> None:
        try:
            shown = {str(p) for p in ([self.s.run_path] if self.s.run_path else []) + list(self.fold_runs)}
            gone = runarchive.delete(files)
            self.s.recent_runs = [r for r in self.s.recent_runs if r is not rec]
            if self.overlay_rec is rec:
                self.set_overlay(None)
            if shown & {str(p) for p in gone}:  # the run on show was deleted
                self.run, self.fold_runs, self.s.run_path, self.charts, self.boxes = None, [], None, {}, {}
                self.training_view.refresh()
            self.log(f"Deleted run {rec.get('time', '')}: {len(gone)} file(s)")
            ui.notify(f"Deleted {len(gone)} file(s)")
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not delete the run", exc)
        self.runs_list.refresh()
        self.refresh_bar_status()

    def set_overlay(self, rec: Optional[dict]) -> None:
        """Draw another run over the Training view's plots (None: stop)."""
        self.overlay_rec, self.overlay_charts = rec, {}
        if rec is not None:
            try:
                paths = [Path(p) for p in rec.get("paths", [rec["path"]]) if Path(p).exists()]
                want = self.fold_choice[0] if self.fold_choice else None
                path = next((p for p in paths if want is not None and _fold_of(p) == want), paths[0])
                self.overlay_charts = trainlayout.all_charts(GPRun(path), deployment=self.layout.deployment_view)
                self.overlay_fold = _fold_of(path)
            except Exception as exc:  # noqa: BLE001
                self.overlay_rec = None
                self.fail("Could not read that run for the overlay", exc)
        self.runs_list.refresh()
        if self.run is not None:
            self._show_current()
            self.training_view.refresh()
            self.show_view("train")

    def remember_run(self, paths: list[Path], notify: bool = True) -> None:
        """Add a finished run to the Runs menu and say how it compares with the run before it."""
        try:
            started = self.run_started if notify else Path(paths[0]).stat().st_mtime
            rec = summary.run_record([GPRun(p) for p in paths], self.s.spec if self.s.code_override is None else None,
                                     started)
        except Exception as exc:  # noqa: BLE001  (the list is a convenience; never fail the run for it)
            self.log(f"Could not add the run to the Runs list: {exc}")
            return
        prev = next(iter(summary.existing(self.s.recent_runs)), None)
        self.s.recent_runs = summary.add_record(self.s.recent_runs, rec)
        self.runs_list.refresh()
        self.refresh_bar_status()
        if notify and rec.get("rrmse") is not None:
            delta = summary.change_text(rec["rrmse"], prev.get("rrmse")) if prev else ""
            msg = f"Test RRMSE {rec['rrmse']:.4g}" + (f" ({delta} vs the previous run)" if delta else "")
            if rec.get("nis") is not None:
                msg += f", NIS {rec['nis']:.4g}"
            ui.notify(msg, type="positive", position="top-right", timeout=6000)

    def archive_run(self, fresh: list[Path]) -> list[Path]:
        """Settings > Runs: copy the run into runs/<model>/ under its own time stamp, and keep at most N."""
        if not SETTINGS.archive_runs:
            return fresh
        try:
            copies = runarchive.archive(fresh, self.s.out_dir, self.s.spec.name)
            gone = runarchive.prune(self.s.out_dir, self.s.spec.name, SETTINGS.keep_runs)
            if gone:
                self.log(f"Kept the last {SETTINGS.keep_runs} runs of {self.s.spec.name}: deleted {len(gone)} "
                         "older run file(s) from runs/")
            return copies
        except Exception as exc:  # noqa: BLE001  (the copy is a convenience; never lose the run for it)
            self.log(f"Could not copy the run into runs/: {exc}")
            return fresh

    # ------------------------------------------------------------------ autosave
    def autosave(self) -> None:
        if self._prefs_dirty:
            self.prefs.save()
            self._prefs_dirty = False
        if SETTINGS.restore_session and not self.runner.running:
            SESSION.save(self.s)

    def _remember(self, **changes) -> None:
        """Window layout (panel sizes, folded panels): saved with the next autosave, not on every drag step."""
        for k, v in changes.items():
            if getattr(self.prefs, k) != v:
                setattr(self.prefs, k, v)
                self._prefs_dirty = True

    def restore_run(self) -> None:
        """Show the run file of the last session (or of this session, after a page reload)."""
        if RESTORE_NOTES:
            for note in RESTORE_NOTES:
                self.log(note)
            RESTORE_NOTES.clear()
        path = self.s.run_path
        if path is None and self.s.view in VIEW_SECTION and self.s.view != "train":
            try:
                self.show_view(self.s.view)  # the view the last session showed
            except Exception:  # noqa: BLE001
                pass
        if path is None or self.run is not None:
            return
        try:
            if Path(path).exists():
                self.show_run(Path(path))
                if not self.s.recent_runs:  # the Runs menu starts with the run the last session showed
                    self.remember_run(self.fold_runs or [Path(path)], notify=False)
        except Exception as exc:  # noqa: BLE001
            self.log(f"Could not show the last run {path}: {exc}")

    def new_session(self) -> None:
        """Forget the saved session and start empty."""
        SESSION.clear()
        s = self.s
        s.df, s.spec, s.code_override = None, ModelSpec(), None
        s.run_path, s.fold_runs, s.recent_runs = None, [], []
        s.gen.__dict__.update(synthetic.GenSpec().__dict__)
        s.saved_snapshot = None  # the empty session counts as saved
        ui.navigate.reload()

    def confirm_restart(self) -> None:
        busy = [name for name, r in (("a training run", RUNNER), ("a benchmark", BENCH), ("a study", STUDY)) if r.running]
        if not busy:
            restart_app()
            return
        with ui.dialog() as dialog, ui.card():
            ui.label("Restart the app?").classes("text-base font-medium")
            ui.label(f"{' and '.join(busy).capitalize()} is still going and will be stopped. "
                     "Your data and builder settings come back after the restart.").classes("text-sm text-grey-8")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Restart", icon="restart_alt", on_click=lambda: (dialog.close(), restart_app()))
        dialog.open()

    def confirm_new_session(self) -> None:
        with ui.dialog() as dialog, ui.card():
            ui.label("Start a new session?").classes("text-base font-medium")
            ui.label("This clears the loaded data, the builder settings and the Training tab. Files already "
                     "in the project folder are not touched.").classes("text-sm text-grey-8")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Start new", icon="note_add", on_click=lambda: (dialog.close(), self.new_session()))
        dialog.open()

    # ------------------------------------------------------------------ verbosity
    def verbose_level(self) -> str:
        return SETTINGS.verbosity if SETTINGS.verbosity in VERBOSE_MENU else "warnings"

    def set_verbose(self, e) -> None:
        """The console's Verbose menu: same setting as in Settings, saved, used by the next run."""
        if not e.value or e.value == SETTINGS.verbosity:
            return
        SETTINGS.verbosity = e.value
        SETTINGS.save()
        self.sync_verbosity()
        self.log(f"GPplus verbosity: {VERBOSITY[e.value][0]} (from the next run on).")

    def sync_verbosity(self) -> None:
        self.verbosity_badge.text = VERBOSITY[SETTINGS.verbosity][0]
        if SETTINGS.verbosity in VERBOSE_MENU and self.verbose_select.value != SETTINGS.verbosity:
            self.verbose_select.value = SETTINGS.verbosity
        if hasattr(self, "bench"):
            self.bench.plan_panel.refresh()



def _root() -> None:
    ui.page_title("GP+ GUI (beta)")
    MainPage(STATE, RUNNER).build()


def _tolerate_closed_websockets() -> None:
    """Let the server shut down when a browser's websocket is already closed.

    NiceGUI runs uvicorn with the wsproto websocket backend. When a page has just dropped its
    connection (a Restart, a closed tab), uvicorn's shutdown still tries to send it a close frame;
    wsproto refuses with LocalProtocolError, the error escapes ``ui.run`` and the app exits with a
    traceback instead of finishing its shutdown (and its restart). Close such a connection quietly.
    """
    try:
        from uvicorn.protocols.websockets.wsproto_impl import WSProtocol
        from wsproto.utilities import LocalProtocolError
    except ImportError:  # another backend or uvicorn layout: nothing to patch
        return
    if getattr(WSProtocol.shutdown, "_gpplus_safe", False):
        return
    original = WSProtocol.shutdown

    def shutdown(self) -> None:
        try:
            original(self)
        except LocalProtocolError:  # the peer is gone already: just drop the transport
            self.transport.close()

    shutdown._gpplus_safe = True
    WSProtocol.shutdown = shutdown


def run_app(native: bool = True, port: Optional[int] = None, show: bool = True) -> None:
    """Start the GUI (blocks until the window is closed)."""
    _tolerate_closed_websockets()
    if native:
        try:
            import webview  # noqa: F401
        except ImportError:
            print("pywebview is not installed, opening in the browser instead (pip install pywebview).")
            native = False
    kwargs = dict(root=_root, title="GP+ GUI (beta)", reload=False, native=native, show=show,
                  favicon="📈", dark=False)
    if native:
        kwargs["window_size"] = (1500, 950)
    if port:
        kwargs["port"] = port
    if SETTINGS.warmup_at_start:
        try:
            warm = warmup.start(env=SETTINGS.script_env())  # background, low priority; nothing is shown or timed
            app.on_shutdown(lambda: warmup.stop(warm))
        except Exception:  # noqa: BLE001  (the warm-up is optional; never block the app)
            pass
    app.on_shutdown(RUNNER.stop)
    app.on_shutdown(BENCH.stop)
    app.on_shutdown(STUDY.stop)
    app.on_shutdown(lambda: SESSION.save(STATE) if SETTINGS.restore_session else None)  # before the temp folder goes
    app.on_shutdown(STATE.cleanup_temp)
    try:  # live traces and temp data left by an app that was closed mid-run or crashed
        livetrace.remove_stale()  # live folders untouched for a day
        livetrace.remove_stale(7 * 24 * 3600, prefixes=("gpplus_gui_",))  # temp data untouched for a week
    except Exception:  # noqa: BLE001  (tidying up must never stop the app)
        pass
    ui.run(**kwargs)
