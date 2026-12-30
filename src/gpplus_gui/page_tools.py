"""Side panel, dialogs and tools: explorer, inspector, predictions, start page, notifications, settings.

A mixin of :class:`gpplus_gui.app.MainPage`: the methods use ``self`` (the page) and the names of
``pagecommon``. Moved here from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class ToolsMixin:
    # ------------------------------------------------------------------ experiment explorer (left side panel)
    def build_explorer(self) -> None:
        with ui.left_drawer(value=False, fixed=True, bordered=True).props("overlay width=360").style("align-items: stretch") \
                .classes("p-2 gap-1") as self.explorer:
            with ui.row().classes("w-full items-center no-wrap gap-1"):
                ui.icon("science", size="20px").classes("text-primary")
                ui.label("Experiments").classes("text-sm font-medium grow")
                ui.button(icon="save", on_click=self.save_experiment_dialog).props("flat dense round size=sm") \
                    .tooltip("Save the current setup, data and trained model as an experiment")
                ui.button(icon="refresh", on_click=lambda: self.explorer_list.refresh()) \
                    .props("flat dense round size=sm").tooltip("Refresh")
                ui.button(icon="open_in_full", on_click=self.experiments_dialog).props("flat dense round size=sm") \
                    .tooltip("The experiments manager (rename, import, filter)")
                ui.button(icon="close", on_click=self.toggle_explorer).props("flat dense round size=sm")
            self._explorer_pick: set[str] = set()
            self.explorer_list()

    def toggle_explorer(self) -> None:
        self.explorer.toggle()
        if self.explorer.value:
            self.explorer_list.refresh()

    @ui.refreshable
    def explorer_list(self) -> None:
        store = experiment.ExperimentStore(self.experiments_dir)
        rows = store.rows()
        ui.label(str(store.folder)).classes("text-xs text-grey-6 break-all")
        if not rows:
            ui.label("No experiments yet. Train a model, then save it here (the disk icon) or with Save > Save "
                     "experiment.").classes("text-xs text-grey-7 p-1")
            return
        current = getattr(self.s, "experiment_file", None)
        pick = self._explorer_pick
        with ui.row().classes("w-full items-center gap-1"):
            ui.button("Compare ticked", icon="table_chart", on_click=self.compare_picked) \
                .props("flat dense no-caps size=sm").set_enabled(len(pick) >= 1)
            ui.label(f"{len(pick)} ticked" if pick else "tick experiments to compare them").classes("text-xs text-grey-7")
        for r in rows:
            here = current is not None and Path(r["path"]).resolve() == Path(current).resolve()
            m = r.get("metrics") or {}
            score = f"RRMSE {m['rrmse']:.4g}" if isinstance(m.get("rrmse"), (int, float)) else \
                ("trained" if r.get("trained") else "not trained")
            with ui.row().classes("w-full items-center no-wrap gap-1 px-1 py-1 rounded gp-chip cursor-pointer"
                                  + (" ring-2 ring-primary" if here else "")).style("max-width: none") \
                    .on("dblclick", lambda p=r["path"]: self.open_experiment(p)) as row:
                ui.checkbox(value=r["path"] in pick,
                            on_change=lambda e, p=r["path"]: (pick.add(p) if e.value else pick.discard(p),
                                                              self.explorer_list.refresh())) \
                    .props("dense size=xs").on("dblclick.stop", lambda: None)
                with ui.column().classes("gap-0 grow min-w-0"):
                    ui.label(r["name"]).classes("text-sm font-medium truncate w-full")
                    ui.label(f"{r.get('model', '')} · {score}").classes("text-xs text-grey-7 truncate w-full")
                with ui.button(icon="more_vert").props("flat dense round size=sm"):
                    with ui.menu():
                        ui.menu_item("Open", on_click=lambda p=r["path"]: self.open_experiment(p))
                        ui.menu_item("Draw over the shown run", on_click=lambda p=r["path"]: self.overlay_experiment(p)) \
                            .set_enabled(bool(r.get("trained")))
                        ui.menu_item("Duplicate", on_click=lambda p=r["path"]: (store.duplicate(p),
                                                                                 self.explorer_list.refresh()))
                        ui.menu_item("Delete (to .trash)", on_click=lambda p=r["path"]: (
                            store.delete(p), pick.discard(p), self.explorer_list.refresh()))
            row.tooltip(f"{r['name']}: {r.get('data', '')}. Double-click to open." + (f" Notes: {r['notes']}"
                                                                                      if r.get("notes") else ""))

    def overlay_experiment(self, path) -> None:
        """Draw an experiment's run over the Training view's plots (the Runs menu's overlay)."""
        try:
            from .spec import ModelSpec

            info = experiment.read_info(path)
            shown = (info.get("runs") or {}).get("shown")
            folder = experiment.unpack(path)
            runs = [GPRun(folder / f) for f in ((info.get("runs") or {}).get("folds") or [shown]) if f]
            rec = summary.run_record(runs, ModelSpec.from_dict(dict(info["spec"])), Path(path).stat().st_mtime)
            rec["time"] = Path(path).name[: -len(experiment.SUFFIX)]  # the legend names the experiment
            self.set_overlay(rec)
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not draw that experiment", exc)

    def compare_picked(self) -> None:
        from . import tabledesign, tabledialog

        picked = [p for p in experiment.ExperimentStore(self.experiments_dir).list() if str(p) in self._explorer_pick]
        tabledialog.open_designer({f"{len(picked)} ticked experiments": lambda: tabledesign.experiment_rows(picked)},
                                  self.s.out_dir, self.s.spec.name, log=self.log,
                                  initial=tabledesign.TableDesign(columns=self.table_columns(), row_title="Experiment"))

    WHATS_NEW = [
        "Experiments: one file with the setup, data and trained model; open it to see the results without retraining",
        "Command palette (Ctrl+K), keyboard shortcuts (Ctrl+/), status bar, experiment explorer (Ctrl+B)",
        "Recording: light by default (cheaper logging); full keeps the test curves",
        "Predict on a new data file; export any plot with paper / slide presets; table designer with LaTeX",
        "The GP as matrices (Covariance view), undo / redo, custom test metrics, guided comparison studies",
    ]
    EXAMPLES = [("wing", "Wing weight (10 inputs)", 60), ("borehole", "Borehole (8 inputs)", 60),
                ("sine_1d", "Sine, 1 input (see the fit)", 15)]

    def start_page(self) -> None:
        """Start page: recent experiments and projects, examples to try, and what is new."""
        from . import __version__

        recent_exp = filepicker.RECENT.get("experiment")[:6]
        recent_prj = filepicker.RECENT.get("project")[:6]
        with ui.dialog() as dialog, ui.card().style("width: min(58rem, 95vw); max-width: 95vw; max-height: 90vh"):
            with ui.row().classes("w-full items-center"):
                ui.label("GP+ GUI").classes("text-h5 font-semibold")
                ui.badge(f"{__version__} beta", color="orange").props("rounded")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            ui.label("Build, train and understand Gaussian process models with GP+.").classes("text-sm text-grey-7")
            with ui.row().classes("w-full no-wrap gap-6 items-start"):
                with ui.column().classes("gap-1").style("flex: 1 1 0; min-width: 0"):
                    ui.label("Start").classes("text-subtitle2 font-medium")
                    for icon, text, fn in (("note_add", "New model (load a data file)", self.confirm_new_session),
                                           ("folder_open", "Open a project...", self.open_project_dialog),
                                           ("science", "Experiments...", self.experiments_dialog),
                                           ("menu_book", "Help & guide (F1)", lambda: support.open_dialog())):
                        ui.button(text, icon=icon, on_click=lambda fn=fn: (dialog.close(), fn())) \
                            .props("flat dense no-caps align=left").classes("w-full")
                    ui.label("Examples (generated test problems)").classes("text-subtitle2 font-medium mt-2")
                    for problem, label, n in self.EXAMPLES:
                        if problem in synthetic.PROBLEMS:
                            ui.button(label, icon="auto_awesome",
                                      on_click=lambda p=problem, n=n: (dialog.close(), self.confirm_discard(
                                          lambda: self.load_example(p, n), "load the example"))) \
                                .props("flat dense no-caps align=left").classes("w-full")
                with ui.column().classes("gap-1").style("flex: 1 1 0; min-width: 0"):
                    ui.label("Recent experiments").classes("text-subtitle2 font-medium")
                    if not recent_exp:
                        ui.label("None yet").classes("text-xs text-grey-6")
                    for p in recent_exp:
                        ui.button(p.name, icon="science", on_click=lambda p=p: (dialog.close(), self.open_experiment(p))) \
                            .props("flat dense no-caps align=left").classes("w-full").tooltip(str(p))
                    ui.label("Recent projects").classes("text-subtitle2 font-medium mt-2")
                    if not recent_prj:
                        ui.label("None yet").classes("text-xs text-grey-6")
                    for p in recent_prj:
                        ui.button(p.name, icon="description",
                                  on_click=lambda p=p: (dialog.close(), self.confirm_discard(
                                      lambda: self.open_project_path(str(p)), "open the project"))) \
                            .props("flat dense no-caps align=left").classes("w-full").tooltip(str(p))
                with ui.column().classes("gap-1").style("flex: 1 1 0; min-width: 0"):
                    ui.label("What's new").classes("text-subtitle2 font-medium")
                    for line in self.WHATS_NEW:
                        ui.label("• " + line).classes("text-xs")
                    ui.label("Tip: Ctrl+K finds any command.").classes("text-xs text-grey-7 mt-2")
            ui.checkbox("Show this page when the app opens", value=self.prefs.show_start,
                        on_change=lambda e: self.prefs.update(show_start=bool(e.value))).props("dense") \
                .classes("text-sm")
        dialog.open()

    def load_example(self, problem: str, n_train: int) -> None:
        g = self.gen
        g.problem, g.n_train, g.n_test, g.n_folds = problem, n_train, 200, 1
        self.generate_data()

    def open_project_path(self, path: str) -> None:
        try:
            self._suspend = True
            self.s.open_project(path)
            self.mark_saved()
        except Exception as exc:  # noqa: BLE001
            self._suspend = False
            self.fail("Could not open the project", exc)
            return
        self._suspend = False
        filepicker.RECENT.add("project", path)
        self.s.changed()
        self.log(f"Opened project {path}")
        ui.navigate.reload()

    def predict_dialog(self) -> None:
        """Predict with the shown run on a new file: pick, check, preview, export CSV (predictnew.py)."""
        from . import predictnew

        run = self.run if self.run is not None else (GPRun(self.s.run_path) if self.s.run_path else None)
        if run is None or isinstance(run, multirun.MultiRun):
            ui.notify("Show one trained run first (train, open a run or an experiment; for several folds, pick one "
                      "fold).", type="warning")
            return
        if self.s.df is None:
            ui.notify("Load the run's data in the Builder first.", type="warning")
            return
        state = {"pred": None}
        with ui.dialog() as dialog, ui.card().style("width: min(80rem, 96vw); max-width: 96vw; max-height: 92vh"):
            with ui.row().classes("w-full items-center"):
                ui.icon("online_prediction", size="22px").classes("text-primary")
                ui.label(f"Predict with {Path(run.path).name}").classes("text-base font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            need = self.s.spec.continuous + self.s.spec.categorical + self.s.spec.sources
            ui.label(f"The file needs the input columns {', '.join(need)} (any order; other columns are ignored). If "
                     f"it also has {self.s.spec.output!r}, the test scores are shown too. The same preprocessing as "
                     "for training is applied; predictions are in original units.").classes("text-xs text-grey-7")
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                path = ui.input("New data file (CSV / Excel)").props("dense").classes("grow")
                ui.button(icon="folder_open", on_click=filepicker.browse_into(path, "open", "data")) \
                    .props("flat dense round").tooltip("Pick the file")
                ui.button("Predict", icon="play_arrow", on_click=lambda: go()).props("unelevated dense no-caps")
            msg = ui.label().classes("text-sm")
            box = ui.column().classes("w-full gap-1")

            def go():
                try:
                    from .data import load_table

                    new = load_table(path.value.strip().strip('"'))
                    pred = predictnew.predict_file(new, run, self.s.spec, self.s.design(), self.s.prepared())
                except Exception as exc:  # noqa: BLE001
                    msg.text, state["pred"] = f"Could not predict: {exc}", None
                    msg.classes(replace="text-sm text-negative")
                    box.clear()
                    return
                state["pred"] = pred
                sc = pred.scores
                msg.text = (f"{len(pred.table)} predictions" + (f" ({pred.n_dropped} rows with missing inputs left "
                                                                f"out)" if pred.n_dropped else "")
                            + (f". With the file's {self.s.spec.output}: RRMSE {sc['rrmse']:.4g}, 95% coverage "
                               f"{sc['coverage95']:.0%}" if sc.get("rrmse") is not None else ""))
                msg.classes(replace="text-sm text-positive")
                box.clear()
                with box:
                    df = pred.table.head(500)
                    cols = [{"name": c, "label": c, "field": c, "sortable": True, "align": "right"} for c in df.columns]
                    rows = [{c: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
                             for c, v in zip(df.columns, r)} | {"_i": i} for i, r in enumerate(df.itertuples(index=False))]
                    ui.table(columns=cols, rows=rows, row_key="_i", pagination={"rowsPerPage": 25}) \
                        .props("dense flat").classes("w-full text-xs")
                    with ui.row().classes("items-center gap-2"):
                        ui.button("Export CSV", icon="file_download", on_click=export).props("flat dense no-caps")
                        if len(pred.table) > 500:
                            ui.label(f"Showing the first 500 of {len(pred.table)} rows; the CSV has them all.") \
                                .classes("text-xs text-grey-7")

            def export():
                pred = state["pred"]
                if pred is None:
                    return
                folder = Path(self.s.out_dir) / "predictions"
                folder.mkdir(parents=True, exist_ok=True)
                stem = Path(path.value.strip().strip('"')).stem
                target = folder / f"{self.s.spec.name}_on_{stem}.csv"
                pred.table.to_csv(target, index=False)
                self.log(f"Saved predictions {target}")
                ui.notify(f"Saved {target}", type="positive")
        dialog.open()

    def notices_dialog(self) -> None:
        with ui.dialog() as d, ui.card().style("width: min(44rem, 94vw); max-width: 94vw; max-height: 80vh"):
            with ui.row().classes("w-full items-center"):
                ui.label("Notifications").classes("text-base font-medium")
                ui.space()
                ui.button("Clear", on_click=lambda: (NOTICES.clear(), d.close())).props("flat dense no-caps")
                ui.button("Report a problem", icon="feedback", on_click=lambda: (d.close(), support.open_dialog("report"))) \
                    .props("flat dense no-caps")
                ui.button(icon="close", on_click=d.close).props("flat dense round")
            if not NOTICES:
                ui.label("Nothing went wrong in this session.").classes("text-sm text-grey-7")
            with ui.column().classes("w-full gap-1").style("overflow: auto"):
                for t, kind, text in reversed(NOTICES[-200:]):
                    with ui.row().classes("w-full no-wrap items-start gap-2"):
                        ui.icon("error" if kind == "error" else "warning", size="18px",
                                color="negative" if kind == "error" else "warning")
                        ui.label(t).classes("text-xs text-grey-7 whitespace-nowrap")
                        ui.label(text).classes("text-sm break-all")
            ui.label("The console (bottom) has the full log; the terminal that started the app has tracebacks.") \
                .classes("text-xs text-grey-6")
        d.open()

    def data_inspector(self) -> None:
        """The loaded table: sortable, filterable, with each column's type and range (a variable explorer)."""
        df = self.s.df
        if df is None:
            ui.notify("Load data first (1. Data > Load).", type="warning")
            return
        roles = {v.name: v.role for v in self.s.spec.variables}
        with ui.dialog() as dialog, ui.card().style("width: min(90rem, 96vw); max-width: 96vw; max-height: 92vh"):
            with ui.row().classes("w-full items-center"):
                ui.icon("table_view", size="22px").classes("text-primary")
                ui.label(f"Data inspector: {df.shape[0]} rows × {df.shape[1]} columns").classes("text-base font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            info = []
            for c in df.columns:
                col = df[c]
                num = col.dtype.kind in "fiub"
                info.append({"column": str(c), "role": ROLE_LABELS.get(roles.get(str(c), ""), roles.get(str(c), "-")),
                             "type": str(col.dtype), "missing": int(col.isna().sum()), "unique": int(col.nunique()),
                             "min": f"{col.min():.4g}" if num and col.notna().any() else "",
                             "max": f"{col.max():.4g}" if num and col.notna().any() else "",
                             "mean": f"{col.mean():.4g}" if num and col.notna().any() else ""})
            with ui.tabs().props("dense no-caps align=left").classes("w-full") as tabs:
                t_rows = ui.tab("Rows")
                t_cols = ui.tab("Columns")
            with ui.tab_panels(tabs, value=t_rows).classes("w-full"):
                with ui.tab_panel(t_rows).classes("p-0"):
                    cols = [{"name": "#", "label": "#", "field": "#", "sortable": True, "align": "right"}] + \
                        [{"name": str(c), "label": str(c), "field": str(c), "sortable": True,
                          "align": "right" if df[c].dtype.kind in "fiub" else "left"} for c in df.columns]
                    rows = [{"#": i, **{str(c): (round(float(v), 6) if isinstance(v, float) else v)
                                        for c, v in zip(df.columns, r)}}
                            for i, r in enumerate(df.itertuples(index=False))]
                    t = ui.table(columns=cols, rows=rows, row_key="#", pagination={"rowsPerPage": 50}) \
                        .props("dense flat virtual-scroll").classes("w-full text-xs").style("max-height: 62vh")
                    ui.input(placeholder="Filter rows (any column contains...)").props("dense clearable") \
                        .classes("w-72").bind_value(t, "filter")
                with ui.tab_panel(t_cols).classes("p-0"):
                    keys = ["column", "role", "type", "missing", "unique", "min", "max", "mean"]
                    ui.table(columns=[{"name": k, "label": k.capitalize(), "field": k, "sortable": True,
                                       "align": "left" if k in ("column", "role", "type") else "right"} for k in keys],
                             rows=info, row_key="column").props("dense flat").classes("w-full text-xs")
        dialog.open()

    def on_mode(self, e) -> None:
        bench = e.value != "builder"
        self.builder_area.set_visibility(not bench)
        self.bench_area.set_visibility(e.value == "bench")
        self.study_area.set_visibility(e.value == "study")
        self.code_btn.set_visibility(not bench)
        self.project_actions.set_visibility(e.value != "bench")  # the paper's jobs use no builder project
        if bench and self.code_drawer.value:
            self.code_drawer.hide()

    def toggle_dark(self) -> None:
        """Night mode on / off; remembered. Plots keep a light panel so their colours and exports stay as they are."""
        on = not self.prefs.dark
        self.prefs.update(dark=on)
        self.dark.set_value(on)
        self.dark_btn.props(f"icon={'light_mode' if on else 'dark_mode'}")

    def early_notice(self) -> None:
        """A dismissible early-development notice; dismissing it hides it until the next GUI version."""
        from . import __version__

        if self.prefs.dismissed_notice == __version__ or getattr(self, "shell", None) is not None:
            return  # the status bar carries the notice (and its Report / ask button) when the shell is on
        with ui.row().classes("w-full items-center no-wrap gap-2 px-3 py-1 gp-notice") \
                .style("background:#eef4ff;border-bottom:1px solid #c7d7f5") as bar:
            ui.icon("science", color="primary")
            ui.label("GP+ GUI beta: it is in early development, so some features may have issues or be missing, and Studies "
                     "and Benchmarks are still works in progress. Your feedback helps - report a problem or ask for "
                     "a feature from (?) > Report / ask.") \
                .classes("text-xs text-grey-9 grow")
            ui.button("Report / ask", icon="feedback", on_click=lambda: support.open_dialog("report")) \
                .props("flat dense no-caps size=sm color=primary")

            def dismiss():
                self.prefs.update(dismissed_notice=__version__)
                bar.delete()

            ui.button(icon="close", on_click=dismiss).props("flat round dense size=sm") \
                .tooltip("Hide this until the next version")

    def export_settings(self) -> None:
        from . import settingsio

        target = Path(self.s.project_dir) / f"gpplus_gui_settings_{time.strftime('%Y%m%d')}.zip"
        settingsio.export_zip(target)
        self.log(f"Exported settings to {target}")
        ui.notify(f"Saved {target}", type="positive")

    async def import_settings(self) -> None:
        from . import settingsio

        src = await filepicker.pick("open", "settings_zip", folder=filepicker.start_folder(None, self.s.project_dir))
        if not src:
            return
        try:
            backup = settingsio.import_zip(src)
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not import the settings", exc)
            return
        ui.notify(f"Imported. The old settings are in {backup}. Restart the app to use all of them.", type="positive",
                  multi_line=True)

    def reset_settings(self) -> None:
        from . import settingsio

        with ui.dialog() as d, ui.card():
            ui.label("Reset settings to the defaults?").classes("font-medium")
            ui.label("Settings, layout and the Training view's layout go back to the defaults. Your table designs, "
                     "figure presets and recent files stay. The current files are moved to a backup folder.") \
                .classes("text-sm text-grey-8").style("max-width: 28rem")

            def go():
                backup = settingsio.reset()
                d.close()
                ui.notify(f"Reset. Backup in {backup}. Restart the app to use the defaults everywhere.",
                          multi_line=True)
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=d.close).props("flat")
                ui.button("Reset", on_click=go).props("color=negative")
        d.open()

    def settings_dialog(self) -> None:
        """App-wide settings: GPplus verbosity for every script the GUI starts, and the benchmark setup."""
        draft = {"verbosity": SETTINGS.verbosity, "bench_repo": SETTINGS.bench_repo,
                 "bench_python": SETTINGS.bench_python, "refresh_s": SETTINGS.refresh_s,
                 "timeout_hours": SETTINGS.timeout_hours, "restore_session": SETTINGS.restore_session,
                 "warmup_at_start": SETTINGS.warmup_at_start, "archive_runs": SETTINGS.archive_runs,
                 "keep_runs": SETTINGS.keep_runs, "allow_overlay": SETTINGS.allow_overlay,
                 "include_hostname": SETTINGS.include_hostname, "check_upstream": SETTINGS.check_upstream,
                 "check_upstream_hours": SETTINGS.check_upstream_hours, "support_repo": SETTINGS.support_repo,
                 "custom_metrics": SETTINGS.custom_metrics}
        layout = self.prefs.layout()  # Settings > Layout, edited as a draft too
        with ui.dialog() as dialog, ui.card().classes("w-[44rem] gap-3 gp-settings") \
                .style("max-height: 90vh; overflow: auto"):
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                ui.label("Settings").classes("text-lg font-semibold")
                ui.space()
                ui.input(placeholder="Search settings").props("dense clearable outlined").classes("w-56") \
                    .on("update:model-value", lambda e: ui.run_javascript(
                        "gpFilterSettings(" + json.dumps(str(e.args or "")) + ")"), throttle=0.2)
                with ui.button(icon="more_vert").props("flat dense round"):
                    with ui.menu():
                        ui.menu_item("Export settings...", on_click=lambda: self.export_settings())
                        ui.menu_item("Import settings...", on_click=lambda: self.import_settings())
                        ui.menu_item("Reset to defaults...", on_click=lambda: self.reset_settings())
            ui.label("GPplus verbosity").classes("font-medium")
            ui.label("How much GPplus prints in every script the GUI runs: builder runs and benchmark jobs, the "
                     "main process and each restart's worker. Saved for next time.").classes("text-xs text-grey-7")
            desc = ui.label(VERBOSITY[draft["verbosity"]][1]).classes("text-xs text-grey-8")

            def pick(e):
                draft["verbosity"] = e.value
                desc.text = VERBOSITY[e.value][1]

            ui.toggle({k: v[0] for k, v in VERBOSITY.items()}, value=draft["verbosity"], on_change=pick) \
                .props("no-caps unelevated spread").classes("w-full")
            ui.label("Live training events are written regardless of this level, so the Training and Benchmarks "
                     "views work even when GPplus is silent. Needs a GPplus with gpplus.set_verbosity "
                     "(older versions ignore it).").classes("text-xs text-grey-6")
            ui.separator()
            ui.label("Session").classes("font-medium")
            ui.checkbox(f"Restore the last session when the app starts (saved in {SESSION.dir})",
                        value=draft["restore_session"], on_change=lambda e: draft.update(restore_session=bool(e.value))) \
                .props("dense").classes("text-sm") \
                .tooltip("Data, builder settings, the script and the last training run are saved as you go, "
                         "so closing the app loses nothing. Run files in the temp folder are copied there too.")
            ui.checkbox("Warm up GPplus when the app starts, and before the first benchmark job",
                        value=draft["warmup_at_start"], on_change=lambda e: draft.update(warmup_at_start=bool(e.value))) \
                .props("dense").classes("text-sm") \
                .tooltip("A tiny GP fit in a background process, so torch and GPplus are already loaded from "
                         "disk when you train. The very first run after the computer starts is otherwise slower "
                         "than the ones after it. Benchmark jobs wait for it; it is not part of any job's time.")
            ui.separator()
            ui.label("Custom test metrics").classes("font-medium")
            ui.label("One per line: Label = module:function, optionally followed by lower or higher (which is "
                     "better). The function gets (y_true, mean, std) of the test rows in original units (numpy "
                     "arrays) and returns a number. Each becomes a column of the results table and the table designer "
                     "(group Custom). The module must be importable (e.g. a .py file in the project folder).") \
                .classes("text-xs text-grey-7")
            ui.textarea(value=draft["custom_metrics"], placeholder="MAPE = my_metrics:mape lower",
                        on_change=lambda e: draft.update(custom_metrics=e.value or "")) \
                .props("dense outlined autogrow").classes("w-full font-mono text-xs")
            ui.separator()
            ui.label("Help & Support").classes("font-medium")
            ui.input("GitHub repository for tickets (owner/name)", value=draft["support_repo"],
                     placeholder=f"{support.DEFAULT_REPO} (default)",
                     on_change=lambda e: draft.update(support_repo=(e.value or "").strip())) \
                .props("dense").classes("w-full") \
                .tooltip("Where the (?) > Report / ask form opens its issues. Users need access to file issues "
                         "there: a private repository only accepts issues from its collaborators.")
            ui.separator()
            ui.label("Benchmarks").classes("font-medium")
            repo_state = ui.label("").classes("text-xs")

            def check(_=None):
                ok = is_bench_repo(draft["bench_repo"]) if draft["bench_repo"] else False
                repo_state.text = ("Found experiments_regression/run_all.py." if ok else
                                   "Not a GP-vs-TabPFN-vs-GPyTorch checkout (no experiments_regression/run_all.py).")
                repo_state.classes(replace="text-xs " + ("text-positive" if ok else "text-negative"))

            def set_repo(e):
                draft["bench_repo"] = (e.value or "").strip()
                check()

            def detect():
                found = find_bench_repo()
                if found:
                    repo_input.value = str(found)
                else:
                    ui.notify("No GP-vs-TabPFN-vs-GPyTorch folder found near the GUI, the working folder or ~/Repos.")

            with ui.row().classes("w-full items-center no-wrap gap-2"):
                repo_input = ui.input("Experiments repository folder", value=draft["bench_repo"], on_change=set_repo) \
                    .props("dense outlined").classes("grow")
                ui.button(icon="folder_open", on_click=filepicker.browse_into(repo_input, "folder", "folder")) \
                    .props("flat dense round").tooltip("Choose the folder")
                ui.button("Find", icon="search", on_click=detect).props("flat dense")
            check()
            ui.input("Python for benchmark jobs (blank: the GUI's own Python)", value=draft["bench_python"],
                     on_change=lambda e: draft.update(bench_python=(e.value or "").strip())) \
                .props("dense outlined").classes("w-full") \
                .tooltip("The experiments README asks for its own environment, with that repository's GP+ "
                         "installed. Point this at that environment's python.exe.")
            with ui.row().classes("w-full gap-3"):
                number_field("Timeout per job (hours)", value=draft["timeout_hours"], min=0.01, step=1,
                             on_commit=lambda v: draft.update(timeout_hours=float(v))) \
                    .props("dense outlined").classes("w-48")
                number_field("Live view refresh (s)", value=draft["refresh_s"], min=0.25, max=10, step=0.25,
                             on_commit=lambda v: draft.update(refresh_s=float(v))) \
                    .props("dense outlined").classes("w-48")
            ui.separator()
            self.settings_runs(draft)
            ui.separator()
            self.settings_layout(layout)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")

                def save():
                    for k, v in draft.items():
                        setattr(SETTINGS, k, v)
                    SETTINGS.save()
                    for problem in metrics.register_user_metrics(SETTINGS.custom_metrics):
                        self.log(f"[custom metric] {problem}")
                        ui.notify(problem, type="warning")
                    self.sync_verbosity()
                    self.log(f"Settings saved: GPplus verbosity {SETTINGS.verbosity}.")
                    dialog.close()
                    self.runs_list.refresh()
                    self.apply_layout(layout)

                ui.button("Save", icon="save", on_click=save).props("unelevated")
        dialog.open()
