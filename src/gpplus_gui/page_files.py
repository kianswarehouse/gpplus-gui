"""Projects and experiments: save, open, the manager.

A mixin of :class:`gpplus_gui.app.MainPage`: the methods use ``self`` (the page) and the names of
``pagecommon``. Moved here from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class FilesMixin:
    # ------------------------------------------------------------------ experiments (.gpexp)
    @property
    def experiments_dir(self) -> Path:
        return Path(self.s.project_dir) / "experiments"

    def save_experiment_dialog(self) -> None:
        """Name (and notes) for an experiment file of the current setup, data and shown run(s)."""
        store = experiment.ExperimentStore(self.experiments_dir)
        cur = getattr(self.s, "experiment_file", None)
        default = cur.name[: -len(experiment.SUFFIX)] if cur else self.s.spec.name
        trained = self.s.run_path is not None and Path(self.s.run_path).exists()
        with ui.dialog() as dialog, ui.card().classes("w-[34rem] max-w-[95vw]"):
            ui.label("Save experiment").classes("text-base font-medium")
            ui.label("One file with the data setup, the GP model, the trainer settings, a copy of the data and "
                     + ("the trained model shown in the Training view (with every fold's run after a multi-fold run)."
                        if trained else "no trained model yet (train first to include it; it can be saved again).")
                     ).classes("text-sm text-grey-8")
            name = ui.input("Name", value=default).classes("w-full")
            notes = ui.textarea("Notes (optional)").props("autogrow").classes("w-full")
            where = ui.label().classes("text-xs text-grey-7 break-all")

            def show_where():
                try:
                    target = store.path_for(name.value)
                    where.text = f"{target}" + ("  (exists: it will be replaced)" if target.exists() else "")
                except ValueError as exc:
                    where.text = str(exc)
            name.on_value_change(lambda _: show_where())
            show_where()

            def save():
                try:
                    target = store.path_for(name.value)
                    path = experiment.save_experiment(target, self.s, notes=notes.value or "", name=name.value)
                    self.s.experiment_file = path.resolve()
                    self.mark_saved()
                    filepicker.RECENT.add("experiment", path)
                    self.log(f"Saved experiment {path}")
                    ui.notify(f"Saved {path.name}", type="positive")
                    dialog.close()
                except Exception as exc:  # noqa: BLE001
                    self.fail("Could not save the experiment", exc)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Save", icon="save", on_click=save)
        dialog.open()

    def open_experiment(self, path, force: bool = False) -> None:
        if not force and self.is_dirty():
            self.confirm_discard(lambda: self.open_experiment(path, force=True), "open the experiment")
            return
        try:
            self._suspend = True
            notes = experiment.open_experiment(path, self.s)
            self.mark_saved()
        except Exception as exc:  # noqa: BLE001
            self._suspend = False
            self.fail("Could not open the experiment", exc)
            return
        self._suspend = False
        filepicker.RECENT.add("experiment", path)
        RESTORE_NOTES.extend(f"Experiment {Path(path).name}: {n}" for n in notes)
        RESTORE_NOTES.append(f"Opened experiment {path}")
        self.run = None
        self.s.changed()
        ui.navigate.reload()

    def experiments_dialog(self) -> None:
        """The experiments manager: the project folder's experiments, with open / rename / duplicate / delete."""
        store = experiment.ExperimentStore(self.experiments_dir)
        with ui.dialog() as dialog, \
                ui.card().style("width: min(72rem, 94vw); max-width: 94vw; max-height: 90vh"):
            with ui.row().classes("w-full items-center"):
                ui.icon("science", size="22px").classes("text-primary")
                ui.label("Experiments").classes("text-base font-medium")
                ui.space()
                ui.button("Save current...", icon="save",
                          on_click=lambda: (dialog.close(), self.save_experiment_dialog())).props("flat dense no-caps")
                ui.button("Compare in a table...", icon="table_chart",
                          on_click=lambda: (dialog.close(), self.open_table_designer("experiments"))) \
                    .props("flat dense no-caps").tooltip("Every trained experiment as a row of a metrics table: pick "
                                                         "the columns and their order, export CSV, Markdown or LaTeX")
                ui.button("Import...", icon="file_download", on_click=lambda: do_import()).props("flat dense no-caps") \
                    .tooltip("Copy an experiment file (.gpexp) from elsewhere into this folder")
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            ui.label(f"Folder: {store.folder}  ·  An experiment holds the setup, a copy of the data and the trained "
                     "model, so opening one shows its results without retraining. Delete moves the file to the "
                     "folder's .trash.").classes("text-xs text-grey-7 break-all")
            filter_in = ui.input(placeholder="Filter by name, model or notes").props("dense clearable") \
                .classes("w-80")
            body = ui.column().classes("w-full gap-1").style("overflow: auto; max-height: 64vh")
            current = getattr(self.s, "experiment_file", None)

            def metric_text(m: dict) -> str:
                keys = [("rrmse", "RRMSE"), ("nis", "NIS"), ("coverage", "cov."), ("r2", "R²")]
                bits = [f"{lab} {m[k]:.4g}" for k, lab in keys if isinstance(m.get(k), (int, float))]
                return " · ".join(bits) or "-"

            def refresh():
                body.clear()
                rows = store.rows()
                q = (filter_in.value or "").lower()
                if q:
                    rows = [r for r in rows if q in " ".join(str(r.get(k, "")) for k in
                                                             ("name", "model", "notes", "data")).lower()]
                with body:
                    if not rows:
                        ui.label("No experiments here yet. Build and train a model, then Save current... (or "
                                 "Save > Save experiment).").classes("text-sm text-grey-7 p-2")
                        return
                    grid = ui.grid().classes("w-full items-center gap-x-3 gap-y-1 text-xs") \
                        .style("grid-template-columns: minmax(10rem, 2fr) minmax(8rem, 1.5fr) minmax(7rem, 1fr) "
                               "minmax(10rem, 2fr) 8rem auto")
                    with grid:
                        for lab in ("Name", "Model", "Data", "Test scores", "Saved", ""):
                            ui.label(lab).classes("text-grey-7 font-medium")
                        for r in rows:
                            here = current is not None and Path(r["path"]).resolve() == Path(current).resolve()
                            with ui.column().classes("gap-0 min-w-0"):
                                ui.label(r["name"] + ("  (open)" if here else "")) \
                                    .classes("text-sm font-medium truncate w-full").tooltip(r["path"])
                                if r.get("notes"):
                                    ui.label(r["notes"]).classes("text-grey-7 truncate w-full").tooltip(r["notes"])
                            if r.get("error"):
                                ui.label(r["error"]).classes("text-negative").style("grid-column: span 4")
                            else:
                                ui.label(r.get("model", "")).classes("truncate").tooltip(r.get("trainer", ""))
                                ui.label(r.get("data", ""))
                                score = ui.label((metric_text(r.get("metrics") or {})
                                          + (" (output mean)" if r.get("per_output") else "")
                                          + (f" ({r['n_folds']} folds)" if r.get("n_folds") else ""))
                                         if r.get("trained") else "not trained") \
                                    .classes("" if r.get("trained") else "text-grey-6")
                                if r.get("per_output"):
                                    score.tooltip("\n".join(f"{n}: {metric_text(m)}" for n, m in
                                                            r["per_output"].items()))
                                ui.label(r["modified"])
                            p = r["path"]
                            with ui.row().classes("no-wrap gap-0 items-center"):
                                ui.button("Open", icon="folder_open", on_click=lambda p=p: (dialog.close(),
                                                                                           self.open_experiment(p))) \
                                    .props("flat dense no-caps").set_enabled(not r.get("error"))
                                ui.button(icon="edit", on_click=lambda p=p: rename(p)).props("flat dense round") \
                                    .tooltip("Rename")
                                ui.button(icon="content_copy", on_click=lambda p=p: dup(p)) \
                                    .props("flat dense round").tooltip("Duplicate")
                                ui.button(icon="delete", on_click=lambda p=p: delete(p)).props("flat dense round") \
                                    .tooltip("Delete (moves it to the folder's .trash)")

            def rename(p):
                with ui.dialog() as d2, ui.card():
                    name = ui.input("New name", value=Path(p).name[: -len(experiment.SUFFIX)]).classes("w-80")

                    def go():
                        try:
                            new = store.rename(p, name.value)
                            if current is not None and Path(p).resolve() == Path(current).resolve():
                                self.s.experiment_file = new.resolve()
                            d2.close()
                            refresh()
                        except Exception as exc:  # noqa: BLE001
                            ui.notify(str(exc), type="negative")
                    with ui.row().classes("w-full justify-end"):
                        ui.button("Cancel", on_click=d2.close).props("flat")
                        ui.button("Rename", on_click=go)
                d2.open()

            def dup(p):
                try:
                    store.duplicate(p)
                    refresh()
                except Exception as exc:  # noqa: BLE001
                    ui.notify(str(exc), type="negative")

            def delete(p):
                with ui.dialog() as d2, ui.card():
                    ui.label(f"Delete {Path(p).name}?").classes("font-medium")
                    ui.label("It is moved to the experiments folder's .trash subfolder, so you can get it back "
                             "from there.").classes("text-sm text-grey-8")
                    def go():
                        try:
                            where = store.delete(p)
                            self.log(f"Moved {Path(p).name} to {where}")
                            d2.close()
                            refresh()
                        except Exception as exc:  # noqa: BLE001
                            ui.notify(str(exc), type="negative")
                    with ui.row().classes("w-full justify-end"):
                        ui.button("Cancel", on_click=d2.close).props("flat")
                        ui.button("Delete", icon="delete", on_click=go).props("color=negative")
                d2.open()

            async def do_import():
                src = await filepicker.pick("open", "experiment", folder=filepicker.start_folder(None, store.folder))
                if not src:
                    return
                try:
                    new = store.import_(src)
                    ui.notify(f"Imported as {new.name}", type="positive")
                    refresh()
                except Exception as exc:  # noqa: BLE001
                    ui.notify(f"Could not import: {exc}", type="negative")

            filter_in.on_value_change(lambda _: refresh())
            refresh()
        dialog.open()

    async def open_project_dialog(self) -> None:
        pf = self.s.project_file
        result = await filepicker.pick("open", "project", folder=filepicker.start_folder(
            pf.parent if pf else None, self.s.project_dir))
        if result:
            self.open_project_path(str(result).strip().strip('"'))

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
