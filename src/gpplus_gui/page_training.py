"""The Training view: live plots, results, tables, overlay.

A mixin of :class:`gpplus_gui.app.MainPage`: the methods use ``self`` (the page) and the names of
``pagecommon``. Moved here from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class TrainingMixin:
    # ------------------------------------------------------------------ live training view
    def start_live(self) -> dict:
        """A fresh folder the restarts write their history to while they train."""
        self.end_live()
        folder = livetrace.new_live_dir()
        self.live = livetrace.LiveRun(folder)
        self.live_charts, self.live_zoom = {}, {}
        self.training_view.refresh()
        self.show_view("train")
        return {livetrace.ENV: str(folder)}

    def poll_live(self) -> None:
        import time

        if self.live is None or time.time() - self.live_polled < 1.0:
            return
        self.live_polled = time.time()
        try:
            if not self.live.poll():
                return
            self.live_status.text = self.live.status()
            keys = self.live_keys()
            if set(keys) - set(self.layout_keys_seen()):
                self.layout.merge([], keys)
            want = self.layout.visible("plots", keys)
            if list(self.live_charts) != want:
                self.live_plots.refresh()
            for key, el in self.live_charts.items():
                opt = trainlayout.chart(self.live, key)
                if opt is not None:
                    opt = plotstyle.apply(opt, self.plot_style(key))
                    if len(opt.get("series", [])) == len(el.options.get("series", [])):
                        opt = chartzoom.without_zoom_state(opt)  # merged into the chart: its zoom stays
                    else:  # new series: ECharts redraws the chart from scratch, so put the user's zoom back
                        chartzoom.with_zoom_range(opt, self.live_zoom.get(key))
                    el.options.clear()
                    el.options.update(opt)
                    el.update()
        except Exception as exc:  # noqa: BLE001  (watching must never stop the run)
            self.log(f"Live view: {exc}")

    async def _remember_zoom(self, key: str, el) -> None:
        """Keep a live chart's zoom, to put back when a new restart's lines make ECharts redraw it from scratch."""
        try:
            rows = await ui.run_javascript(chartzoom.read_zoom_js(el.id), timeout=2.0)
        except Exception:  # noqa: BLE001  (page gone or slow: keep the last zoom)
            return
        self.live_zoom[key] = chartzoom.ranges_from(rows)

    def live_keys(self) -> list[str]:
        """Plots the live view can draw: loss, test scores vs iteration (not in deployment view), trajectories."""
        test = [] if self.layout.deployment_view or "test_curve_offsets" not in self.live \
            else ["rrmse_vs_iter", "nis_vs_iter"]
        kf = ["kflow"] if "kflow_curve_offsets" in self.live and caps.KERNEL_FLOWS else []  # training data only: deployment view too
        return ["loss"] + kf + test + [trainlayout.HYPER + h for h in self.live.hyper_labels]

    def layout_keys_seen(self) -> list[str]:
        return [k for k, _ in self.layout.plots]

    def end_live(self) -> None:
        import shutil

        if self.live is not None:
            shutil.rmtree(self.live.folder, ignore_errors=True)
        self.live, self.live_charts = None, {}

    @ui.refreshable
    def live_plots(self) -> None:
        self.live_charts = {}
        if self.live is None:
            return
        keys = self.live_keys()
        with ui.element("div").classes("gp-plot-grid" + (" gp-outlines" if self.prefs.plot_outlines else "")):
            for key in self.layout.visible("plots", keys):
                opt = trainlayout.chart(self.live, key) if self.live.n_restarts else None
                if opt is not None:
                    span = self.layout.span(key)
                    with ui.element("div").classes("gp-plot-cell").style(f"grid-column: span {span}") as cell:
                        st = self.plot_style(key)
                        el = ui.echart(chartzoom.with_zoom_range(plotstyle.apply(opt, st), self.live_zoom.get(key))) \
                            .classes("w-full gp-chart").style(f"height: {plotstyle.height_px(st, span)}px")
                        self._resize_handles(cell, key, self.live_plots.refresh)
                        el.on("chart:datazoom", lambda _, key=key, el=el: self._remember_zoom(key, el), [],
                              throttle=0.3)
                        self.live_charts[key] = el

    def live_section(self) -> None:
        with ui.row().classes("w-full items-center gap-2"):
            ui.spinner(size="sm")
            ui.label("Training now. Restarts send their history every half second; recording time is "
                     "measured separately and not counted as training time.").classes("text-xs text-grey-7")
        self.live_status = ui.label("waiting for the first restart...").classes("text-sm")
        self.live_plots()

    # ------------------------------------------------------------------ training results
    def after_run(self) -> None:
        """Show the run file the script just wrote (if it wrote one)."""
        if self.s.temp_data and self.s.temp_dir is not None:
            self.ask_keep_temp()
        fresh = script_runs(self.s.out_dir, self.s.spec.name, since=self.run_started)
        if not fresh:
            return
        try:
            if self.s.code_override is None:  # the GUI spec describes these models exactly
                for p in fresh:
                    spec = self.s.spec.to_dict()
                    if _fold_of(p):
                        spec["preprocess"]["train_fold"] = _fold_of(p)
                    add_json(p, "spec.json", spec)
            fresh = self.archive_run(fresh)  # its own copy, so later runs with this name do not replace it
            self.fold_runs = fresh if len(fresh) > 1 else []
            self.fold_choice = [_fold_of(fresh[0])] if self.fold_runs else []
            self.show_run(fresh[0])
            self.remember_run(fresh)
            if SETTINGS.restore_session:
                SESSION.save(self.s)
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not read the training history", exc)

    def show_run(self, path) -> None:
        self.run = GPRun(path)
        if self.run.is_multi_output:  # several outputs: the view shows one at a time (the selector above the plots)
            j = getattr(self, "output_choice", 0)
            self.run = self.run.output_view(j if j < len(self.run.outputs) else 0)
        self.s.run_path = Path(path)
        self.fold_choice = multirun.shown_folds(self.fold_choice, self.fold_runs, path)  # ticks match the view
        self._show_current()
        self.log(f"Loaded {path.name}: {self.run!r}")
        self.training_view.refresh()
        self.show_view("train")

    def show_output(self, j: int) -> None:
        """Switch the Training view to output ``j`` of a multi-output run."""
        self.output_choice = int(j)
        self.run = self.run._parent.output_view(self.output_choice)
        self._show_current()
        self.training_view.refresh()

    def _output_selector(self, run) -> None:
        if not isinstance(run, OutputView):
            return
        per = run.manifest.get("test", {}).get("metrics_per_output") or []
        opts = {}
        for j, name in enumerate(run._parent.outputs):
            m = per[j] if j < len(per) else {}
            opts[j] = name + (f"  (RRMSE {m['rrmse']:.3g})" if isinstance(m.get("rrmse"), (int, float)) else "")
        ui.select(opts, value=run.output_index, label="Output shown",
                  on_change=lambda e: self.show_output(e.value)).props("dense options-dense").classes("w-56") \
            .tooltip("A multi-output model: the plots and test scores below are for this output. The loss and the "
                     "hyperparameters are shared by all outputs (one model).")

    def _show_current(self) -> None:
        self.charts = self._with_overlay(trainlayout.all_charts(self.run, deployment=self.layout.deployment_view,
                                                                settings=self.layout.plot_settings))
        self.boxes = dict(self.run.summary_rows(self.layout.box_aggs) if isinstance(self.run, multirun.MultiRun)
                          else trainviz.summary_rows(self.run))
        self.layout.merge(list(self.boxes), list(self.charts))
        self.layout.save()

    def _with_overlay(self, charts: dict) -> dict:
        if self.overlay_rec is None or not self.overlay_charts or not SETTINGS.allow_overlay:
            return charts
        this = "this run" + (f" (folds {', '.join(map(str, self.fold_choice))}: fold colours)"
                             if len(self.fold_choice) > 1 else "")
        return overlay.apply(charts, self.overlay_charts, overlay.label(self.overlay_rec) + (
            f", fold {self.overlay_fold}" if self.overlay_fold else ""), this=this)

    def show_folds(self, chosen: list[int]) -> None:
        """Show any combination of the last run's folds together (one fold: its own full view)."""
        by_fold = {_fold_of(p): p for p in self.fold_runs}
        chosen = [f for f in sorted(set(chosen)) if f in by_fold]
        if not chosen:  # nothing ticked: the table stays, the views below go until a fold is ticked
            self.fold_choice, self.run, self.charts, self.boxes = [], None, {}, {}
            self.training_view.refresh()
            return
        try:
            self.fold_choice = chosen
            self.run = multirun.combine([by_fold[f] for f in chosen], chosen, self.fold_pairs(chosen))
            if isinstance(self.run, GPRun):
                self.s.run_path = self.run.path
            self._show_current()
            self.training_view.refresh()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not show those folds", exc)

    def fold_pairs(self, chosen: list[int]) -> list[tuple[str, str]]:
        """Each ticked fold's (main, highlight) colours: Settings > Layout and the fold swatches decide."""
        all_folds = [f for f in (_fold_of(p) for p in self.fold_runs) if f is not None]
        return multirun.fold_pairs(chosen, all_folds, self.layout.fold_colors, self.prefs.color_all_folds)

    def fold_color_dialog(self, fold: int) -> None:
        """Pick a fold's main colour (its other restarts) and highlight colour (its chosen restart)."""
        chosen = list(self.fold_choice)
        if fold not in chosen:
            return
        main, hi = self.fold_pairs(chosen)[chosen.index(fold)]
        draft = {"main": main, "hi": hi}
        with ui.dialog() as dialog, ui.card().classes("w-96 gap-2"):
            ui.label(f"Colours of fold {fold}").classes("font-medium")
            for key, label in (("main", "Main: the fold's other restarts"), ("hi", "Highlight: the fold's chosen restart")):
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    chip = ui.element("div").style(f"width:28px;height:28px;border-radius:4px;flex:none;"
                                                   f"border:1px solid #ccc;background:{draft[key]}")

                    def changed(e, key=key, chip=chip):
                        draft[key] = e.value
                        chip.style(f"background:{e.value}")

                    ui.color_input(label, value=draft[key], on_change=changed).classes("grow")
            with ui.row().classes("w-full justify-end gap-2"):
                def reset():
                    self.layout.fold_colors.pop(str(fold), None)
                    self.layout.save()
                    dialog.close()
                    self.show_folds(self.fold_choice)

                def save():
                    self.layout.fold_colors[str(fold)] = [draft["main"], draft["hi"]]
                    self.layout.save()
                    dialog.close()
                    self.show_folds(self.fold_choice)

                ui.button("Default", on_click=reset).props("flat no-caps")
                ui.button("Save", icon="save", on_click=save).props("unelevated no-caps")
        dialog.open()

    def _fold_swatch(self, fold: int) -> None:
        """The ticked fold's colours (a main-colour square crossed by its highlight); click to change them."""
        if fold not in self.fold_choice:
            return
        main, hi = self.fold_pairs(self.fold_choice)[self.fold_choice.index(fold)]
        ui.element("div").style(
            f"width:16px;height:12px;border-radius:2px;cursor:pointer;background:linear-gradient(to bottom, {main} 0 40%,"
            f" {hi} 40% 60%, {main} 60% 100%)").on("click", lambda f=fold: self.fold_color_dialog(f)) \
            .tooltip(f"Fold {fold}: main colour (other restarts) with its highlight (chosen restart). Click to change.")

    def open_run(self, value: str) -> None:
        """Open a run file. A fold's file (``<name>_fold<k>.gprun``) brings its sibling folds along, as after a
        run in the GUI: the fold table and the fold ticks (runs made by scripts outside the GUI, e.g. studies)."""
        try:
            path = Path(value.strip().strip('"')).expanduser()
            k = _fold_of(path)
            if k is not None:
                sibs = script_runs(path.parent, path.name[: -len(f"_fold{k}{RUN_SUFFIX}")])
                self.fold_runs = sibs if len(sibs) > 1 else []
                self.fold_choice = [k] if self.fold_runs else []
            self.show_run(path)
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not open the run file", exc)

    # The panel's rows and the shown boxes / plots are kept as elements and moved or hidden in place
    # (no refresh), so ticking, the arrows and dragging leave the page where it is scrolled to.
    def _layout_keys(self, kind: str) -> list[str]:
        return list(self.boxes) if kind == "boxes" else list(self.charts)

    def toggle_item(self, kind: str, key: str, shown: bool) -> None:
        self.layout.toggle(kind, key, shown)
        check = self._lp_checks.get((kind, key))
        if check is not None and check.value != bool(shown):
            check.value = bool(shown)  # the plot's ✕ unticks its row
        self._apply_layout(kind)

    def move_item(self, kind: str, key: str, step: int) -> None:
        self.layout.move(kind, key, step, self._layout_keys(kind))
        self._apply_layout(kind)

    def _apply_layout(self, kind: str) -> None:
        """Put the panel rows and the boxes / plots in the layout's order and show the ticked ones."""
        items = self.layout.ordered(kind, self._layout_keys(kind))
        in_group: dict[str, int] = {}  # boxes sit in group rows: their index counts within the group
        for i, (key, on) in enumerate(items):
            row = self._lp_rows.get((kind, key))
            if row is not None:
                row.move(target_index=i)
                row.style("border-color: transparent")
                up, down = self._lp_arrows[(kind, key)]
                up.set_enabled(i > 0)
                down.set_enabled(i < len(items) - 1)
            item = self._lc_items.get((kind, key))
            if item is not None:
                if kind == "boxes":
                    g = trainviz.box_group(key)
                    item.move(target_index=in_group.get(g, 0))
                    in_group[g] = in_group.get(g, 0) + 1
                else:
                    item.move(target_index=i)
                item.set_visibility(on)
                item.style("outline-color: transparent")

    def _remember_box_group(self, open_: bool) -> None:
        now = [x for x in self.prefs.open_steps.split(",") if x and x != "boxes.cost"] + (["boxes.cost"] if open_ else [])
        self.prefs.update(open_steps=",".join(now))

    def _drag_start(self, kind: str, key: str) -> None:
        self._layout_drag = (kind, key)

    def _drag_drop(self, kind: str, target: str) -> None:
        src, self._layout_drag = self._layout_drag, None
        if src is not None and src[0] == kind:
            self.layout.move_to(kind, src[1], target)
        self._apply_layout(kind)  # also clears the drop highlight

    def _draggable(self, el, kind: str, key: str, highlight: str) -> None:
        """HTML drag and drop onto another item of the same kind (``highlight``: the CSS property lit)."""
        el.props('draggable="true"')
        el.on("dragstart", lambda _, k=kind, n=key: self._drag_start(k, n))
        el.on("dragover.prevent", lambda _: None)
        el.on("dragenter", lambda _, e=el: e.style(f"{highlight}: #4f6fd9"))
        el.on("dragleave", lambda _, e=el: e.style(f"{highlight}: transparent"))
        el.on("drop.prevent", lambda _, k=kind, n=key: self._drag_drop(k, n))
        el.on("dragend", lambda _, k=kind: self._apply_layout(k))

    def set_deployment_view(self, on: bool) -> None:
        self.layout.deployment_view = bool(on)
        self.layout.save()
        if self.overlay_rec is not None:
            self.set_overlay(self.overlay_rec)  # its plots follow the deployment view too
        if self.run is not None:
            self.charts = self._with_overlay(trainlayout.all_charts(self.run, deployment=self.layout.deployment_view,
                                                                settings=self.layout.plot_settings))
            self.layout.merge(list(self.boxes), list(self.charts))
        self.layout_panel.refresh()
        self.training_content.refresh()

    def reset_layout(self) -> None:
        self.layout.reset(list(self.boxes), list(self.charts))
        self.layout_panel.refresh()
        self.training_content.refresh()

    @ui.refreshable
    def layout_panel(self) -> None:
        """Tick what to show; drag a row (or use the arrows) to reorder. Kept between runs and sessions."""
        self._lp_rows, self._lp_arrows, self._lp_checks = {}, {}, {}
        ui.switch("Deployment view", value=self.layout.deployment_view,
                  on_change=lambda e: self.set_deployment_view(e.value)).props("dense").classes("text-xs") \
            .tooltip("Show only what you would see in deployment, where there is no test data while "
                     "training: the test RRMSE / NIS vs iteration and vs training loss plots are hidden. "
                     "The saved file keeps them.")
        self._columns_picker()
        if isinstance(self.run, multirun.MultiRun):
            with ui.expansion("Summary boxes of several folds: mean / median ± std", icon="functions") \
                    .props("dense").classes("w-full text-xs"):
                self._agg_grid("boxes")
        for kind, title, keys, label in (("boxes", "Summary boxes", list(self.boxes), lambda k: k),
                                         ("plots", "Plots", list(self.charts), trainlayout.plot_label)):
            ui.checkbox(title, value=self.layout.sections.get(kind, True),
                        on_change=lambda e, kind=kind: self.set_section(kind, e.value)) \
                .props("dense size=xs").classes("text-xs font-medium text-grey-9 mt-1") \
                .tooltip(f"Show or hide all {title.lower()} (the ticks below are kept)")
            items = self.layout.ordered(kind, keys)
            with ui.column().classes("w-full gap-0"):
                for n, (key, on) in enumerate(items):
                    row = ui.row().classes("w-full items-center no-wrap gap-0 rounded cursor-move") \
                        .style("border: 1px dashed transparent")
                    self._draggable(row, kind, key, "border-color")
                    with row:
                        ui.icon("drag_indicator", size="14px", color="grey-5")
                        check = ui.checkbox(label(key), value=on,
                                            on_change=lambda e, kind=kind, key=key: self.toggle_item(kind, key, e.value)) \
                            .props("dense size=xs").classes("text-xs grow")
                        if kind == "plots":
                            self._width_menu(key)
                        up = ui.button(icon="arrow_upward",
                                       on_click=lambda kind=kind, key=key: self.move_item(kind, key, -1)) \
                            .props("flat dense round size=xs color=grey-7")
                        down = ui.button(icon="arrow_downward",
                                         on_click=lambda kind=kind, key=key: self.move_item(kind, key, 1)) \
                            .props("flat dense round size=xs color=grey-7")
                        up.set_enabled(n > 0)
                        down.set_enabled(n < len(items) - 1)
                    row.tooltip("Drag up or down to reorder")
                    self._lp_rows[(kind, key)], self._lp_arrows[(kind, key)] = row, (up, down)
                    self._lp_checks[(kind, key)] = check
        with ui.row().classes("gap-1 mt-1"):
            ui.button("Reset", icon="restart_alt", on_click=self.reset_layout).props("flat dense size=sm") \
                .tooltip("Back to the default order, ticks and plot sizes")
            ui.button("Reset plot sizes", icon="aspect_ratio", on_click=lambda: self.reset_plot_sizes()) \
                .props("flat dense size=sm").tooltip("Every plot back to its default width and height "
                                                     "(the sizes picked in its ⤢ menu or dragged at its edges)")

    @ui.refreshable
    def training_content(self) -> None:
        self._lc_items = {}
        run = self.run
        if run is None:
            return
        # Summary boxes in three groups (trainviz.box_group): test scores, training, and the recording's cost
        # (folded by default). Order inside a group follows the layout; dragging works within a group.
        ordered = self.layout.ordered("boxes", list(self.boxes))
        with ui.column().classes("w-full gap-1") as boxes_row:
            for group in trainviz.BOX_GROUPS:
                items = [(lab, on) for lab, on in ordered if trainviz.box_group(lab) == group]
                if not items:
                    continue
                cost = group == "Cost of recording"
                holder = ui.expansion(group, value=bool(self.prefs.open_steps and "boxes.cost" in
                                                        self.prefs.open_steps.split(","))) \
                    .props("dense").classes("w-full text-xs text-grey-7") if cost else ui.column().classes("w-full gap-0")
                if cost:
                    holder.on_value_change(lambda e: self._remember_box_group(e.value))
                with holder:
                    if not cost:
                        ui.label(group).classes("text-xs font-medium text-grey-7")
                    with ui.row().classes("w-full gap-2"):
                        for label, on in items:
                            card = ui.card().tight().classes("px-3 py-1 cursor-move") \
                                .style("outline: 2px dashed transparent")
                            self._draggable(card, "boxes", label, "outline-color")
                            with card:
                                ui.label(label).classes("text-xs text-grey-7")
                                ui.label(self.boxes[label]).classes("text-sm font-medium")
                            card.set_visibility(on)
                            self._lc_items[("boxes", label)] = card
        with ui.element("div").classes("gp-plot-grid" + (" gp-outlines" if self.prefs.plot_outlines else "")) as plots_grid:
            for key, on in self.layout.ordered("plots", list(self.charts)):
                span = self.layout.span(key)
                cell = ui.element("div").classes("gp-plot-cell relative w-full cursor-move rounded") \
                    .style(f"outline: 2px dashed transparent; grid-column: span {span}")
                self._draggable(cell, "plots", key, "outline-color")
                with cell:
                    st = self.plot_style(key)
                    chart_el = ui.echart(plotstyle.apply(self.charts[key], st)).classes("w-full gp-chart") \
                        .style(f"height: {plotstyle.height_px(st, span)}px")
                    self._resize_handles(cell, key, self.training_content.refresh)
                    with ui.row().classes("absolute top-0 right-0 gap-0 no-wrap opacity-30 hover:opacity-100") \
                            .style("z-index: 1"):
                        self._plot_gear(key)
                        ui.button(icon="file_download",
                                  on_click=lambda c=chart_el, key=key: figexport.export_dialog(
                                      c, f"{self.s.spec.name}_{trainlayout.plot_label(key)}", self.s.out_dir, self.log)) \
                            .props("flat round dense size=xs color=grey-7") \
                            .tooltip("Export this figure: paper / slide presets, size, DPI, font size, PNG or SVG")
                        self._width_menu(key, compact=True)
                        ui.button(icon="close", on_click=lambda key=key: self.toggle_item("plots", key, False)) \
                            .props("flat round dense size=xs color=grey-7") \
                            .tooltip("Hide this plot (tick it again in Show and order)")
                cell.set_visibility(on)
                self._lc_items[("plots", key)] = cell
        boxes_row.set_visibility(self.layout.sections.get("boxes", True))
        plots_grid.set_visibility(self.layout.sections.get("plots", True))
        self._section_els = {"boxes": boxes_row, "plots": plots_grid}

    def _resize_handles(self, cell, key: str, refresh) -> None:
        """Drag handles on a plot's right edge (width) and bottom edge (height); see PLOT_GRID_JS."""
        cell._props["data-plot-key"] = key  # the plot beside it gives or takes the columns it gains or loses
        ui.element("div").classes("gp-rs gp-rs-x").props('data-axis="x"') \
            .tooltip("Drag to change the width (the plot beside it changes too). Double-click: default width")
        ui.element("div").classes("gp-rs gp-rs-y").props('data-axis="y"') \
            .tooltip("Drag to change the height. Double-click: default height")
        cell.on("gp-resize", lambda e, key=key: self.on_plot_resize(key, e.args, refresh), ["detail"])

    def on_plot_resize(self, key: str, args, refresh) -> None:
        """A plot's edge was dragged (or double-clicked): save its new width or height and redraw the plots."""
        d = args.get("detail", args) if isinstance(args, dict) else {}
        if not isinstance(d, dict):
            return
        try:
            if d.get("axis") == "x":
                if d.get("reset"):
                    self.layout.set_width(key, "auto")
                else:
                    self.layout.set_span(key, int(d["span"]))
                    if d.get("next_key") and d.get("next_span"):
                        self.layout.set_span(str(d["next_key"]), int(d["next_span"]))
            elif d.get("axis") == "y":
                self.layout.set_height(key, None if d.get("reset") else int(d["height"]))
            else:
                return
        except (KeyError, TypeError, ValueError):
            return
        refresh()

    def reset_plot_sizes(self, key: Optional[str] = None) -> None:
        """Default width and height for one plot (``key``) or every plot."""
        self.layout.reset_sizes(None if key is None else [key])
        self.training_view.refresh()

    def set_section(self, kind: str, shown: bool) -> None:
        """Show or hide a whole section of the Training view (summary boxes or plots); item ticks are kept."""
        self.layout.set_section(kind, shown)
        el = getattr(self, "_section_els", {}).get(kind)
        if el is not None:
            el.set_visibility(bool(shown))

    def _columns_picker(self) -> None:
        """Columns of the Training view's plot grid (1 to 4); a plot with its own width keeps it."""
        with ui.row().classes("items-center gap-1 no-wrap"):
            ui.icon("view_column", size="16px", color="grey-7")
            ui.toggle({n: str(n) for n in trainlayout.COLUMN_CHOICES}, value=self.layout.columns,
                      on_change=lambda e: self.set_columns(e.value)) \
                .props("dense unelevated no-caps size=sm toggle-color=teal-8").classes("text-xs") \
                .tooltip("Plots per row. A plot with its own width (its ⤢ menu) keeps it; Auto follows this.")

    def set_columns(self, n) -> None:
        if n is None or int(n) == self.layout.columns:
            return
        self.layout.set_columns(int(n))
        self.training_view.refresh()

    def _width_menu(self, key: str, compact: bool = False) -> None:
        """A plot's width: Auto (Columns), Full, 3/4, 2/3, 1/2, 1/3 or 1/4 of the row."""
        current = self.layout.widths.get(key, "auto")
        label = trainlayout.width_label(current)
        with ui.button(icon="open_in_full" if compact else None,
                       text="" if compact else (label if current != "auto" else "Auto")) \
                .props("flat dense no-caps size=xs color=grey-7").classes("text-xs" if not compact else "") as btn:
            with ui.menu():
                for w, (lbl, _) in trainlayout.WIDTHS.items():
                    ui.menu_item(("✓ " if w == current else "   ") + (lbl if w != "auto"
                                                                         else f"Auto ({self.layout.columns} per row)"),
                                 on_click=lambda w=w: self.set_plot_width(key, w))
                if current not in trainlayout.WIDTHS:
                    ui.menu_item(f"✓ {label} (dragged)")
                ui.separator()
                ui.menu_item("Reset size (width and height)", on_click=lambda: self.reset_plot_sizes(key))
        btn.tooltip(f"Width: {label}" + (f" (follows Columns = {self.layout.columns})" if current == "auto" else "")
                    + ". Or drag the plot's right or bottom edge")

    def _plot_gear(self, key: str) -> None:
        """A plot's own settings (trainlayout.PLOT_SETTINGS), applied at once and saved."""
        cur = trainlayout.settings_for(key, self.layout.plot_settings.get(key))
        with ui.button(icon="settings").props("flat round dense size=xs color=grey-7") as btn:
            with ui.menu().props("max-height=80vh"):
                with ui.column().classes("p-2 gap-1"):
                    if key in trainlayout.PLOT_SETTINGS:
                        ui.label("Plot settings").classes("text-xs font-medium")
                    for name, label, choices, _ in trainlayout.PLOT_SETTINGS.get(key, []):
                        if choices is bool:
                            ui.checkbox(label, value=cur[name],
                                        on_change=lambda e, n=name: self.set_plot_setting(key, n, bool(e.value))) \
                                .props("dense").classes("text-xs")
                        else:
                            ui.select(choices, label=label, value=cur[name],
                                      on_change=lambda e, n=name: self.set_plot_setting(key, n, e.value)) \
                                .props("dense options-dense").classes("w-64 text-xs")
                    ui.label("Style of this plot (Default = the master style)").classes("text-xs font-medium mt-1")
                    self._style_fields(self.layout.plot_styles.get(key, {}),
                                       lambda n, v: self.set_plot_style(key, n, v), allow_default=True)
                    ui.button("Reset this plot's style", icon="restart_alt",
                              on_click=lambda: self.reset_plot_style(key)).props("flat dense no-caps size=sm")
        btn.tooltip("Plot settings and style")

    def plot_style(self, key: str) -> dict:
        return plotstyle.effective(self.layout.style_defaults, self.layout.plot_styles.get(key))

    def _style_fields(self, values: dict, setter, allow_default: bool) -> None:
        """Selects for each style field (allow_default: a "Default" choice that uses the master style)."""
        for name, (label, choices, default) in plotstyle.FIELDS.items():
            cur = values.get(name, "" if allow_default else default)
            if choices is None:  # colours
                with ui.row().classes("items-center no-wrap gap-1"):
                    ui.color_input(label, value=cur or "",
                                   on_change=lambda e, n=name: setter(n, e.value or "")).classes("w-56 text-xs")
                    ui.button(icon="backspace", on_click=lambda n=name: setter(n, "")) \
                        .props("flat dense round size=xs").tooltip("Default colour")
                continue
            opts = ({"": "Default"} if allow_default else {}) | {k: v for k, v in choices.items()}
            if name == "height" and isinstance(cur, int) and not isinstance(cur, bool):
                opts[cur] = f"{cur} px (dragged)"
            ui.select(opts, label=label, value=cur if cur in opts else ("" if allow_default else default),
                      on_change=lambda e, n=name: setter(n, e.value)).props("dense options-dense").classes("w-56 text-xs")

    def set_plot_style(self, key: str, name: str, value) -> None:
        st = dict(self.layout.plot_styles.get(key, {}))
        st[name] = value
        st = {k: v for k, v in plotstyle.clean(st, allow_default=True).items() if v != ""}
        if st:
            self.layout.plot_styles[key] = st
        else:
            self.layout.plot_styles.pop(key, None)
        self.layout.save()
        self.training_content.refresh()

    def reset_plot_style(self, key: str) -> None:
        self.layout.plot_styles.pop(key, None)
        self.layout.save()
        self.training_content.refresh()

    def set_master_style(self, name: str, value) -> None:
        st = dict(self.layout.style_defaults)
        st[name] = value
        self.layout.style_defaults = {k: v for k, v in plotstyle.clean(st).items() if v != plotstyle.defaults()[k]}
        self.layout.save()
        self.training_content.refresh()

    def reset_master_style(self) -> None:
        self.layout.style_defaults = {}
        self.layout.save()
        self.training_view.refresh()

    def _master_style_menu(self) -> None:
        with ui.button("Plot style", icon="palette").props("flat dense no-caps size=sm color=grey-8"):
            with ui.menu().props("max-height=80vh"):
                with ui.column().classes("p-2 gap-1"):
                    ui.label("Plot style defaults (every plot; a plot's gear can override)") \
                        .classes("text-xs font-medium w-64")
                    self._style_fields(plotstyle.effective(self.layout.style_defaults, None), self.set_master_style,
                                       allow_default=False)
                    ui.button("Reset to the built-in style", icon="restart_alt", on_click=self.reset_master_style) \
                        .props("flat dense no-caps size=sm")

    def set_plot_setting(self, key: str, name: str, value) -> None:
        self.layout.set_plot_setting(key, name, value)
        if self.run is not None:
            self._show_current()
        self.training_content.refresh()

    def set_plot_width(self, key: str, width: str) -> None:
        self.layout.set_width(key, width)
        self.training_view.refresh()

    @ui.refreshable
    def training_view(self) -> None:
        with ui.row().classes("w-full items-center gap-2"):
            default = str((self.run.path if self.run is not None else
                           self.s.out_dir / f"{self.s.spec.name}{RUN_SUFFIX}"))
            path = ui.input("Run file (.gprun)", value=default).props("dense").classes("grow")
            ui.button("Browse...", icon="search",
                      on_click=filepicker.browse_into(path, "open", "run", start=lambda: self.s.out_dir,
                                                      after=lambda: self.open_run(path.value))) \
                .props("flat dense no-caps").tooltip("Pick a run file: the output folder's runs, recent ones, or "
                                                     "the Windows file dialog")
            ui.button("Open", icon="folder_open", on_click=lambda: self.open_run(path.value)).props("flat dense")
        H.how_to("training")
        if self.live is not None:
            self.live_section()
            return
        if self.fold_runs:
            self.fold_table()
        run = self.run
        if run is None and self.fold_runs:
            ui.label("No fold ticked: tick one or more folds above to see their training.") \
                .classes("text-sm text-grey-7")
            return
        if run is None:
            ui.label("Run the script with \"Save training history\" on (Trainer setup > Train and export), or open a .gprun file. "
                     "You will see how every restart's loss and hyperparameters moved during training, how "
                     "much the restarts disagree, and how the selected model does on the test rows.") \
                .classes("text-sm text-grey-7")
            return
        with ui.row().classes("w-full items-center no-wrap gap-2"):
            ui.label(f"{run.path.name}  ·  {run.manifest.get('created', '')}  ·  GPplus "
                     f"{run.manifest.get('gpplus_version', '?')}").classes("text-xs text-grey-7 min-w-0")
            ui.space()
            self._output_selector(run)
            self._columns_picker()
            self._master_style_menu()
            ui.button("Predict", icon="online_prediction", on_click=self.predict_dialog) \
                .props("flat dense no-caps size=sm color=grey-8") \
                .tooltip("Predict with this trained model on a new CSV / Excel file (same input columns); export the "
                         "predictions with their 95% intervals")
            ui.button("Table", icon="table_chart", on_click=lambda: self.open_table_designer()) \
                .props("flat dense no-caps size=sm color=grey-8") \
                .tooltip("Table designer: this run, its folds or your experiments as a table; pick the metric "
                         "columns and their order; export CSV, Markdown or LaTeX")
            order_btn = ui.button("Show and order", icon="tune").props("flat dense no-caps size=sm color=grey-8") \
                .tooltip("Pick which summary boxes and plots to show, and their order (kept between runs)")
        self.run_info_panel(run)
        if trainviz.light_recording(run) and not self.layout.deployment_view:
            with ui.row().classes("w-full items-center no-wrap gap-2 px-2 py-1 rounded gp-soft text-xs"):
                ui.icon("speed", size="18px").classes("text-grey-7")
                ui.label("Light recording: every 5th iteration and no test RRMSE / NIS along the restarts (those two "
                         "plots show a note). Full recording keeps them but logging can take longer than training.") \
                    .classes("grow")
                ui.button("Use full recording for the next run", icon="playlist_add_check",
                          on_click=lambda: (self.set_recording("full"), ui.notify("Recording: Full (next run)"))) \
                    .props("flat dense no-caps size=sm").set_visibility(self.s.spec.train.recording != "full")
        if self.overlay_rec is not None and SETTINGS.allow_overlay:
            with ui.row().classes("w-full items-center no-wrap gap-2 px-2 py-1 rounded") \
                    .classes("gp-soft2").style(f"border: 1px solid {overlay.COLOR}"):
                ui.icon("layers", size="18px").style(f"color: {overlay.COLOR}")
                fold = f", fold {self.overlay_fold}" if self.overlay_fold else ""
                ui.label(f"Drawn over the plots (black, dashed or hollow): {overlay.label(self.overlay_rec)}{fold}, "
                         f"test RRMSE {self.overlay_rec.get('rrmse') or 0:.4g}").classes("text-xs")
                ui.space()
                ui.button("Stop overlay", icon="close", on_click=lambda: self.set_overlay(None)) \
                    .props("flat dense no-caps size=sm")
        test = run.manifest.get("test", {})
        if test.get("n") and isinstance(run, OutputView):
            ui.label(f"Multi-output model ({len(run.outputs)} outputs): the test scores and plots are output "
                     f"'{run.output_name}' of the selected restart (pick another above). Loss, hyperparameters "
                     "and restarts are shared by all outputs; per-restart test charts are not made for "
                     "multi-output runs yet.").classes("text-xs text-grey-7")
        elif test.get("n") and not test.get("per_restart"):
            ui.label("Deployment mode: only the selected restart was scored on the test data, so the "
                     "per-restart test charts are hidden.").classes("text-xs text-grey-7")
        with ui.row().classes("w-full no-wrap items-start gap-3"):
            with ui.card().classes("w-64 shrink-0 gap-0 p-2").props("flat bordered") as order_panel:
                with ui.row().classes("w-full items-center no-wrap"):
                    ui.icon("tune", size="18px", color="grey-8")
                    ui.label("Show and order").classes("text-sm font-medium grow")
                    ui.button(icon="close", on_click=lambda: self.set_order_panel(False)) \
                        .props("flat dense round size=xs color=grey-7").tooltip("Hide this panel")
                self.layout_panel()
            with ui.column().classes("grow min-w-0 gap-2"):
                self.training_content()
        self._order_panel, self._order_btn = order_panel, order_btn
        order_btn.on("click", lambda: self.set_order_panel(not self.prefs.show_order_open))
        self.set_order_panel(self.prefs.show_order_open)
        ui.label("Load this file in Python with  from gpplus_gui.runfile import load_run;  run = load_run(path)") \
            .classes("text-xs text-grey-7")

    def run_info_panel(self, run, expanded: bool = False) -> None:
        """When the run happened, with which software, on which computer: folded under a one-line summary."""
        env = getattr(run, "environment", None)
        if not env:
            ui.label("No run info in this file.").classes("text-xs text-grey-6")
            return
        s, c, g, t = (env.get(k) or {} for k in ("software", "computer", "gpu", "threads"))
        bits = [env.get("started") or "", f"{env['duration_s']:.1f} s" if env.get("duration_s") is not None else "",
                c.get("hostname") or "", c.get("cpu") or "",
                f"{c['cpu_physical_cores']} cores / {c['cpu_logical_cores']} threads" if c.get("cpu_logical_cores") else "",
                f"{c['ram_total_gb']} GB RAM" if c.get("ram_total_gb") else "",
                ("GPU " + ", ".join(d.get("name", "?") for d in g.get("devices", [])) + (" (used)" if g.get("used")
                                                                                       else " (not used)"))
                if g.get("devices") else "",
                f"GP+ {s.get('gpplus')}" + (f" @ {s['gpplus_git_commit']}" if s.get("gpplus_git_commit") else ""),
                f"gpytorch {s['gpytorch']}" if s.get("gpytorch") else "", f"torch {s['torch']}" if s.get("torch") else ""]
        line = "  ·  ".join(b for b in bits if b)
        with ui.expansion(value=expanded).props("dense").classes("w-full text-xs") as box:
            with box.add_slot("header"):
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    ui.icon("computer", size="18px", color="grey-8")
                    ui.label("Run info").classes("text-sm font-medium shrink-0")
                    ui.label(line).classes("text-xs text-grey-7 min-w-0").style(
                        "white-space: nowrap; overflow: hidden; text-overflow: ellipsis")
            if env.get("partial"):
                ui.label("Saved before run files kept the full record: only the time and versions are known.") \
                    .classes("text-xs text-grey-7")
            with ui.row().classes("gap-2"):
                ui.button("Copy", icon="content_copy",
                          on_click=lambda: (ui.clipboard.write(runenv.text(env)), ui.notify("Run info copied"))) \
                    .props("flat dense no-caps size=sm")
                if hasattr(run, "script_text") and run.script_text():
                    ui.button("Script of this run", icon="description",
                              on_click=lambda: self.show_run_script(run)).props("flat dense no-caps size=sm") \
                        .tooltip("The exact script that made this run (kept in the run file)")
            rows = [{"key": f"{i}", "group": gr, "name": k, "value": v} for i, (gr, k, v) in enumerate(runenv.rows(env))]
            cols = [{"name": n, "label": n.capitalize(), "field": n, "align": "left"} for n in ("group", "name", "value")]
            ui.table(columns=cols, rows=rows, row_key="key").props("dense flat hide-bottom virtual-scroll") \
                .classes("w-full text-xs").style("max-height: 360px").props(":pagination=\"{rowsPerPage: 0}\"")

    def show_run_script(self, run) -> None:
        with ui.dialog() as dialog, ui.card().classes("w-[60rem] max-w-[95vw]"):
            with ui.row().classes("w-full items-center"):
                ui.label(f"Script of {run.path.name}").classes("font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            ui.code(run.script_text() or "", language="python").classes("w-full text-xs") \
                .style("max-height: 70vh; overflow: auto")
        dialog.open()

    def run_info_dialog(self, rec: dict) -> None:
        try:
            run = GPRun(rec["path"])
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not read that run", exc)
            return
        with ui.dialog() as dialog, ui.card().classes("w-[52rem] max-w-[95vw]"):
            with ui.row().classes("w-full items-center"):
                ui.label(f"Run {rec.get('time', '')} · {rec.get('model') or 'edited script'}").classes("font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            self.run_info_panel(run, expanded=True)
        dialog.open()

    def set_order_panel(self, on: bool) -> None:
        """The Training view's "Show and order" panel: folded away by default so the plots get the width."""
        self._remember(show_order_open=bool(on))
        if getattr(self, "_order_panel", None) is not None:
            self._order_panel.set_visibility(bool(on))
            self._order_btn.props(f"color={'teal-8' if on else 'grey-8'}")

    def table_aggs(self) -> dict:
        return metrics.clean_aggs(metrics.DEFAULT_TABLE_AGGS if self.layout.table_aggs is None else self.layout.table_aggs)

    def box_aggs(self) -> dict:
        return metrics.clean_aggs(metrics.DEFAULT_BOX_AGGS if self.layout.box_aggs is None else self.layout.box_aggs)

    def set_agg(self, where: str, key: str, flag: str, on: bool) -> None:
        """Tick a mean / median (± std) of one metric, in the table ("table") or the summary boxes ("boxes")."""
        cur = self.table_aggs() if where == "table" else self.box_aggs()
        f = dict(cur.get(key, {}))
        f[flag] = bool(on)
        if flag in ("mean", "median") and not on:
            f[f"{flag}_std"] = False
        cur[key] = f
        setattr(self.layout, "table_aggs" if where == "table" else "box_aggs", metrics.clean_aggs(cur))
        self.layout.save()
        if where == "boxes" and isinstance(self.run, multirun.MultiRun):
            self._show_current()
        self.training_view.refresh()

    def _agg_grid(self, where: str) -> None:
        """Per metric: mean [± std], median [± std] over the folds."""
        aggs = self.table_aggs() if where == "table" else self.box_aggs()
        with ui.grid(columns=5).classes("gap-x-2 gap-y-0 items-center text-xs") \
                .style("grid-template-columns: auto repeat(4, auto)"):
            for h in ("Metric", "Mean", "± std", "Median", "± std"):
                ui.label(h).classes("font-medium text-grey-8")
            for m in metrics.METRICS:
                if m.fmt == "text" and m.key not in ("iterations", "restarts", "n_train", "n_test"):
                    continue  # words, not numbers
                f = aggs.get(m.key, {})
                ui.label(m.label)
                for flag in metrics.AGG_KEYS:
                    ui.checkbox(value=bool(f.get(flag)),
                                on_change=lambda e, k=m.key, fl=flag: self.set_agg(where, k, fl, e.value)) \
                        .props("dense size=xs")

    def table_columns(self) -> list[str]:
        cols = [k for k in (self.layout.table_columns or metrics.DEFAULT_COLUMNS) if k in metrics.BY_KEY]
        return cols or list(metrics.DEFAULT_COLUMNS)

    def set_table_column(self, key: str, on: bool) -> None:
        cols = self.table_columns()
        cols = [k for k in cols if k != key] + ([key] if on else [])  # a newly ticked column goes last
        self.layout.table_columns = cols
        self.layout.save()
        self.training_view.refresh()

    def reset_table_columns(self) -> None:
        self.layout.table_columns = None
        self.layout.save()
        self.training_view.refresh()

    def _table_menu(self) -> None:
        """Pick the table's columns (ticking adds one at the end), and export the table."""
        cols = set(self.table_columns())
        with ui.button("Columns", icon="view_week").props("flat dense no-caps size=sm color=grey-8"):
            with ui.menu().props("max-height=70vh"):
                with ui.column().classes("p-2 gap-0"):
                    for group in dict.fromkeys(m.group for m in metrics.METRICS):
                        ui.label(group).classes("text-xs font-medium text-grey-8 mt-1")
                        for m in [m for m in metrics.METRICS if m.group == group]:
                            ui.checkbox(m.label, value=m.key in cols,
                                        on_change=lambda e, k=m.key: self.set_table_column(k, e.value)) \
                                .props("dense size=xs").classes("text-xs").tooltip(m.help or m.label)
                    ui.button("Default columns", icon="restart_alt", on_click=self.reset_table_columns) \
                        .props("flat dense no-caps size=sm").classes("mt-1")
        with ui.button("Mean / median", icon="functions").props("flat dense no-caps size=sm color=grey-8"):
            with ui.menu().props("max-height=70vh"):
                with ui.column().classes("p-2 gap-1"):
                    ui.label("Rows under the table: mean / median over the folds, each with or without ± std "
                             "(for the shown columns)").classes("text-xs text-grey-7 w-80")
                    self._agg_grid("table")
                    ui.label("Your own metrics: Settings > Custom test metrics").classes("text-xs text-grey-7 mt-1")
        with ui.button("Export", icon="ios_share").props("flat dense no-caps size=sm color=grey-8"):
            with ui.menu():
                ui.menu_item("Download CSV", on_click=lambda: self.export_table("csv"))
                ui.menu_item("Copy as Markdown", on_click=lambda: self.export_table("md"))
                ui.menu_item("Copy as LaTeX", on_click=lambda: self.export_table("tex"))
                ui.menu_item("Table designer (columns, order, LaTeX options)...",
                             on_click=lambda: self.open_table_designer("folds"))

    def export_table(self, kind: str) -> None:
        rows = metrics.values(metrics.fold_rows(self.fold_runs), self.table_columns())
        cols = self.table_columns()
        if kind == "csv":
            text = metrics.to_csv(rows, cols)
            path = self.s.out_dir / f"{self.s.spec.name}_folds_table.csv"
            try:
                path.write_text(text, encoding="utf-8")
                self.log(f"Saved {path}")
                ui.notify(f"Saved {path}", type="positive")
                if app.native.main_window is None:
                    ui.download.content(text, path.name)
            except OSError as exc:
                self.fail("Could not save the table", exc)
            return
        text = metrics.to_markdown(rows, cols) if kind == "md" else metrics.to_latex(rows, cols)
        ui.clipboard.write(text)
        ui.notify("Table copied as " + ("Markdown" if kind == "md" else "LaTeX"))

    def open_table_designer(self, prefer: str | None = None) -> None:
        """The table designer with the rows this session can offer: folds, the shown run, the experiments."""
        from . import tabledesign, tabledialog

        sources = {}
        if self.fold_runs:
            sources["Folds of the shown run"] = lambda: metrics.fold_rows(self.fold_runs)
        if self.s.run_path and Path(self.s.run_path).exists():
            sources["The shown run"] = lambda: metrics.model_rows([self.s.run_path], [self.s.spec.name])
        store = experiment.ExperimentStore(self.experiments_dir)
        sources["Experiments in the project folder (one row each)"] = \
            lambda: tabledesign.experiment_rows(store.list())
        if prefer == "experiments":
            sources = dict(sorted(sources.items(), key=lambda kv: not kv[0].startswith("Experiments")))
        initial = tabledesign.TableDesign(columns=self.table_columns(), aggs=self.table_aggs(),
                                          row_title="Fold" if self.fold_runs and prefer != "experiments" else "Model")
        tabledialog.open_designer(sources, self.s.out_dir, self.s.spec.name, log=self.log, initial=initial)

    def fold_table(self) -> None:
        """Every fold of the last run as a row, the chosen metrics as columns (metrics.py); a picker for the folds
        shown below. The rows come from metrics.fold_rows: a later mode can list different models instead."""
        source = metrics.fold_rows(self.fold_runs)
        if not source:
            return
        cols = self.table_columns()
        vals = metrics.values(source, cols)
        base = metrics.values(source, ["rrmse", "nis", "time", "per_restart"])
        rr = np.array([r["rrmse"] for r in base if r["rrmse"] is not None])
        ni = np.array([r["nis"] for r in base if r["nis"] is not None])
        with ui.card().classes("w-full p-2"):
            with ui.row().classes("items-center gap-4 w-full"):
                with ui.row().classes("items-center gap-1"):
                    ui.label(f"{len(source)} folds").classes("font-medium")
                    ui.icon("help_outline", size="16px", color="grey-6").tooltip(
                        "Tick any folds to see their restarts together, each fold in its own colours; click a row "
                        "to see one fold. Train time is the wall clock of the whole training (restarts may run in "
                        "parallel); the average per restart is each restart's own time, a fairer cost per "
                        "optimization. Columns picks what the table shows; Export saves or copies it.")
                if rr.size:
                    ui.label(f"RRMSE mean {rr.mean():.4f}, median {np.median(rr):.4f}, std {rr.std():.4f}")
                if ni.size:
                    ui.label(f"NIS mean {ni.mean():.4f}, median {np.median(ni):.4f}")
                tt = [r["time"] for r in base if r["time"] is not None]
                pr = [r["per_restart"] for r in base if r["per_restart"] is not None]
                if tt:
                    ui.label(f"Training {_secs(sum(tt))} in all" + (f", {_secs(float(np.mean(pr)))} per restart on average"
                                                                     if pr else ""))
                ui.space()
                self._table_menu()
            table_cols = [{"name": "row", "label": "Fold", "field": "row", "align": "left"}] + [
                {"name": k, "label": metrics.BY_KEY[k].label, "field": k, "align": "left"} for k in cols]
            table_rows = [{"row": v["row"], "fold": fold, **{k: metrics.fmt(v.get(k), metrics.BY_KEY[k].fmt)
                                                              for k in cols}}
                          for v, (_, _, fold) in zip(vals, source)]
            table_rows += [{**r, "fold": None} for r in metrics.aggregate_rows(vals, cols, self.table_aggs())]
            table = ui.table(columns=table_cols, rows=table_rows, row_key="row").props("dense flat") \
                .classes("w-full text-xs")
            table.on("rowClick", lambda e: self.show_folds([e.args[1]["fold"]]) if e.args[1].get("fold") else None)
            folds_all = [fold for _, _, fold in source]
            chosen = set(self.fold_choice)
            with ui.row().classes("items-center gap-1 mt-1"):
                ui.label("Show folds:").classes("text-xs text-grey-8")
                ui.checkbox("All", value=chosen >= set(folds_all),
                            on_change=lambda e: self.show_folds(folds_all if e.value else [])) \
                    .props("dense size=xs").classes("text-xs")
                for f in folds_all:
                    with ui.row().classes("items-center no-wrap gap-1 px-1 rounded") \
                            .style("border: 1px solid #e0e0e0; min-height: 24px"):  # one fold = one chip
                        ui.checkbox(str(f), value=f in chosen,
                                    on_change=lambda e, f=f: self.show_folds(
                                        sorted(set(self.fold_choice) | {f}) if e.value
                                        else [x for x in self.fold_choice if x != f])) \
                            .props("dense size=xs").classes("text-xs")
                        self._fold_swatch(f)
                ui.button("Clear", on_click=lambda: self.show_folds([])).props("flat dense size=sm") \
                    .tooltip("Untick every fold")

    def stop_script(self) -> None:
        self.stopped_by_user = True  # the bar then says "Stopped", not "failed"
        self.runner.stop()
        self.log("[stopped by user]")

    def export(self, kind: str) -> None:
        from . import codegen

        try:
            self.s.project_dir.mkdir(parents=True, exist_ok=True)
            if kind == "py":
                path = self.s.write_script()
            else:
                path = self.s.project_dir / f"{self.s.spec.name}.ipynb"
                path.write_text(codegen.generate_notebook(self.s.spec, data_path=self.s.data_path_for_script()),
                                encoding="utf-8")
            self.log(f"Saved {path}")
            ui.notify(f"Saved {path}", type="positive")
            if app.native.main_window is None:
                ui.download.file(path)
        except Exception as exc:  # noqa: BLE001
            self.fail("Export failed", exc)

    async def save_project(self) -> None:
        """Save to the project's file; a project never saved (or whose file is gone) asks where (Save as)."""
        pf = self.s.project_file
        if pf is None or not Path(pf).parent.is_dir():
            await self.save_project_as()
            return
        self._write_project(Path(pf))

    async def save_project_as(self) -> None:
        """Pick a folder and a file name, save there, and make it the project's file."""
        pf = self.s.project_file
        start = filepicker.start_folder(pf.parent if pf else None, self.s.project_dir)
        name = pf.name if pf else f"{self.s.spec.name}.gpplus.json"
        path = await filepicker.pick("save", "project", folder=start, filename=name)
        if path is not None:
            self._write_project(path)

    def _write_project(self, path: Path) -> None:
        try:
            self.s.data_path_for_script()  # arrays from Python get saved so the project can reopen
            if not self.s.spec.data.path:
                self.s.spec.data.path = str(path.parent / f"{self.s.spec.name}_data.csv")
            dp = self.s.spec.data.path
            if dp and experiment.is_unpacked(dp) and self.s.df is not None:
                # opened from an experiment: the data lives in the unpacked copy, which a project must not point at
                copy = path.parent / f"{Path(path).name.split('.')[0]}_data.csv"
                self.s.df.to_csv(copy, index=False)
                self.s.spec.data.path, self.s.spec.data.sheet, self.s.spec.data.header_row = str(copy), None, 0
                self.log(f"Copied the experiment's data to {copy} for the project")
            path = self.s.spec.save(path)
            self.s.project_file = path.resolve()
            filepicker.RECENT.add("project", path)
            self.mark_saved()
            self.log(f"Saved project {path}")
            ui.notify(f"Saved {path}", type="positive")
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not save the project", exc)
