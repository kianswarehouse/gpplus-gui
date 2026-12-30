"""The builder's right side: data, preprocessing, covariance, model and hyper views.

A mixin of :class:`gpplus_gui.app.MainPage`: the methods use ``self`` (the page) and the names of
``pagecommon``. Moved here from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class ViewsMixin:
    # ------------------------------------------------------------------ viz
    def build_viz(self) -> None:
        views = {"data": self.data_view, "prep": self.prep_view, "cov": self.cov_panel, "model": self.model_view,
                 "hyper": self.hyper_view, "train": self.training_view}
        with ui.column().classes("w-full h-full gap-0"):
            with ui.tabs(value="data", on_change=lambda e: self.on_section(e.value, "right")) \
                    .classes("w-full gp-sections").props("dense inline-label no-caps align=left") as self.section_tabs:
                for sec, d in SECTIONS.items():
                    ui.tab(sec, label=d["title"], icon=d["icon"]).classes(f"text-{d['color']}")
            with ui.tab_panels(self.section_tabs, value="data").classes("w-full grow").props("keep-alive") \
                    .style("overflow: hidden"):
                for sec, d in SECTIONS.items():
                    with ui.tab_panel(sec).classes("p-0 h-full"):
                        with ui.column().classes("w-full h-full gap-0"):
                            first = next(iter(d["views"]))
                            with ui.tabs(value=first, on_change=lambda e, sec=sec: self.on_step(sec, e.value, "right")) \
                                    .props(f"dense no-caps inline-label align=left active-color={d['color']} "
                                           f"indicator-color={d['color']}") \
                                    .classes("w-full gp-views text-grey-8 gp-soft") as tabs:
                                for key, (label, icon) in d["views"].items():
                                    ui.tab(key, label=label, icon=icon)
                            if len(d["views"]) == 1:
                                tabs.set_visibility(False)
                            self.view_tabs[sec] = tabs
                            with ui.tab_panels(tabs, value=first).classes("w-full grow") \
                                    .style("overflow: auto").props("keep-alive"):
                                for key in d["views"]:
                                    with ui.tab_panel(key).classes("p-2"):
                                        views[key]()

    def cov_panel(self) -> None:
        self.composer.build()
        with ui.row().classes("w-full items-start gap-4 mt-2"):
            with ui.column().classes("gap-1").style("flex: 1 1 300px; min-width: 300px"):
                self.composer.equation_panel()
            with ui.column().style("flex: 0 0 auto"):
                self.cov_view()
        # the matrix diagram gets the full width below (it is wide); cov_view fills it (_draw_matrix_area)
        self.matrix_holder = ui.column().classes("w-full gap-0").style("min-width: 0")
        self._draw_matrix_area()

    @ui.refreshable
    def data_view(self) -> None:
        df = self.s.df
        if df is None:
            ui.label("Load data to see each variable here.").classes("text-grey-7")
            return
        ui.label(f"{len(df)} rows x {len(df.columns)} columns. Click a variable's plot to switch it off or on.") \
            .classes("text-sm text-grey-8")
        self.raw_matrix()
        self.view_sets_panel()
        head = df.head(50)
        rows = [{c: (None if v is None or (isinstance(v, float) and v != v) else
                     (float(f"{v:.6g}") if isinstance(v, float) else v)) for c, v in r.items()}
                for r in head.astype(object).to_dict("records")]
        ui.table(rows=[{**r, "id": i} for i, r in enumerate(rows)],
                 columns=[{"name": c, "label": c, "field": c} for c in df.columns],
                 title="First 50 rows").props("dense flat bordered").classes("w-full mt-2")

    @ui.refreshable
    def view_sets_panel(self) -> None:
        """Groups of checkboxes (view sets): which rows (both, train, test, folds) and which plots to show."""
        df, spec = self.s.df, self.s.spec
        if df is None:
            return
        self._sync_views()
        subs = dataviews.subsets(df, spec)
        by_key = {s.key: s for s in subs}
        ui.label("View sets: tick a set to show it. In each set, tick the rows to compare (each one becomes a "
                 "colour on every plot) and the plots to show; drag a plot's checkbox to reorder. Train and test come from the train/test label "
                 "column (or the test set + folds made in the Preprocessing view), or from the random split there.").classes("text-xs text-grey-8 mt-1")
        with ui.row().classes("items-center gap-3"):
            for i, vs in enumerate(self.view_sets):
                ui.checkbox(f"Set {i + 1}", value=vs.enabled,
                            on_change=lambda e, v=vs: self._set_view(v, "enabled", e.value)).props("dense")
            ui.button("Add set", icon="add", on_click=self._add_view_set).props("flat dense no-caps size=sm")
        for i, vs in enumerate(self.view_sets):
            if vs.enabled:
                self._view_set(i, vs, subs, by_key)

    def _sync_views(self) -> None:
        if self._views_df is not self.s.df:  # new data: start again from the defaults
            self._views_df, self.view_sets, self.var_order = self.s.df, dataviews.default_sets(), None

    def _order(self, keys: list[str]) -> list[str]:
        return dataviews.ordered(keys, self.var_order, self.s.spec)

    def _drag_chip(self, key: str, label: str, value: bool, on_change) -> None:
        """A checkbox that can be dragged onto another one to reorder the variables (in both tabs)."""
        chip = ui.row().classes("items-center gap-0 no-wrap rounded pr-1 cursor-move").props('draggable="true"') \
            .style("border: 1px dashed transparent")
        chip.on("dragstart", lambda _, k=key: setattr(self, "_drag_key", k))
        chip.on("dragover.prevent", lambda _: None)
        chip.on("dragenter", lambda _, c=chip: c.style("border-color: #4f6fd9"))
        chip.on("dragleave", lambda _, c=chip: c.style("border-color: transparent"))
        chip.on("drop", lambda _, k=key: self._drop_on(k))
        with chip:
            ui.icon("drag_indicator", size="16px", color="grey-5")
            ui.checkbox(label, value=value, on_change=on_change).props("dense")
        chip.tooltip("Drag onto another variable to change the order")

    def _drop_on(self, target: str) -> None:
        src, self._drag_key = self._drag_key, None
        if src is None or src == target:
            self.view_sets_panel.refresh()
            return
        self.var_order = dataviews.move(self.var_order, self.s.spec, src, target)
        self.view_sets_panel.refresh()
        self.prep_view.refresh()

    def _reset_order(self) -> None:
        self.var_order = None
        self.view_sets_panel.refresh()
        self.prep_view.refresh()

    def _set_view(self, vs, attr: str, value) -> None:
        setattr(vs, attr, value)
        self.view_sets_panel.refresh()

    def _add_view_set(self) -> None:
        self.view_sets.append(dataviews.ViewSet(enabled=True))
        self.view_sets_panel.refresh()

    def _toggle_subset(self, vs, key: str, on: bool) -> None:
        (vs.subsets.add if on else vs.subsets.discard)(key)
        self.view_sets_panel.refresh()

    def _toggle_plot(self, vs, key: str, on: bool) -> None:
        dataviews.toggle_plot(vs, self.s.spec, key, on)
        self.view_sets_panel.refresh()

    def _all_plots(self, vs, on: bool) -> None:
        vs.plots = {k for k, _, _ in dataviews.plot_options(self.s.spec)} if on else set()
        self.view_sets_panel.refresh()

    def _view_set(self, i: int, vs, subs, by_key) -> None:
        df, spec = self.s.df, self.s.spec
        chosen = [s for s in subs if s.key in vs.subsets]
        options = dataviews.plot_options(spec)
        keys = self._order([k for k, _, _ in options])
        labels = {k: label for k, label, _ in options}
        shown = self._order(dataviews.shown_plots(vs, spec))
        with ui.card().props("flat bordered").classes("w-full p-2 mt-2 gap-1"):
            with ui.row().classes("items-center gap-x-3 gap-y-0 w-full"):
                ui.label(f"Set {i + 1}").classes("text-sm font-medium mr-1")
                ui.label("Rows:").classes("text-xs text-grey-8")
                for s in subs:
                    with ui.row().classes("items-center gap-0 no-wrap"):
                        ui.html(f'<span style="display:inline-block;width:10px;height:10px;border-radius:2px;'
                                f'background:{s.colour}"></span>', sanitize=False)
                        ui.checkbox(f"{s.label} ({int(s.mask.sum())})", value=s.key in vs.subsets,
                                    on_change=lambda e, v=vs, k=s.key: self._toggle_subset(v, k, e.value)).props("dense")
                ui.space()
                ui.switch("Share of rows (%)", value=vs.share,
                          on_change=lambda e, v=vs: self._set_view(v, "share", e.value)) \
                    .props("dense").classes("text-xs") \
                    .tooltip("On: each subset's bars add up to 100%, so subsets of different sizes compare fairly. "
                             "Off: row counts.")
            with ui.expansion(f"Plots ({len(shown)} of {len(options)})", value=len(options) <= 12) \
                    .props("dense").classes("w-full text-xs"):
                with ui.row().classes("items-center gap-x-3 gap-y-0"):
                    ui.button("All", on_click=lambda v=vs: self._all_plots(v, True)).props("flat dense no-caps size=sm")
                    ui.button("None", on_click=lambda v=vs: self._all_plots(v, False)).props("flat dense no-caps size=sm")
                    for key in keys:
                        self._drag_chip(key, labels[key], key in shown,
                                        lambda e, v=vs, k=key: self._toggle_plot(v, k, e.value))
                    if self.var_order is not None:
                        ui.button("Reset order", on_click=self._reset_order).props("flat dense no-caps size=sm") \
                            .tooltip("Outputs first, then the data's column order")
            if not chosen and any(k != dataviews.SPLIT_PLOT for k in shown):
                ui.label("Tick at least one set of rows to see the variables.").classes("text-xs text-grey-7")
            roles = {v.name: v.role for v in spec.variables}
            with ui.grid().classes("w-full gap-2").style("grid-template-columns: repeat(auto-fill, minmax(240px, 1fr))"):
                for key in shown[:MAX_CARDS]:
                    if key == dataviews.SPLIT_PLOT:
                        self._split_card(df, spec)
                    elif chosen:
                        self._variable_card(key, roles.get(key, "ignore"), df[key], chosen, vs.share)
            if len(shown) > MAX_CARDS:
                ui.label(f"Showing the first {MAX_CARDS} plots.").classes("text-xs text-grey-7")

    def _variable_card(self, name: str, role: str, col, chosen, share: bool) -> None:
        unused = role == "ignore"
        with ui.card().classes("p-2" + (" gp-soft2" if unused else "")).props("flat bordered"):
            with ui.row().classes("items-center justify-between w-full no-wrap gap-1"):
                ui.label(name).classes("text-sm font-medium truncate"
                                       + (" text-grey-6 line-through" if unused else ""))
                with ui.row().classes("items-center no-wrap gap-0"):
                    self._role_dropdown(name, role)
                    if not unused:
                        ui.button(icon="close", on_click=lambda n=name: self.set_role(n, "ignore")) \
                            .props("flat round dense size=xs color=grey-7") \
                            .classes("ml-1 opacity-30 hover:opacity-100").tooltip("Set to Not used")
            with ui.column().classes("w-full gap-0" + (" opacity-30 grayscale" if unused else "")):
                self._variable_chart(role, col, chosen, share)

    def _role_dropdown(self, name: str, role: str) -> None:
        """The plot card's type badge: a compact dropdown with the same choices as the Variables list."""
        with ui.button(ROLE_LABELS[role], color=ROLE_COLORS[role]) \
                .props("dense unelevated no-caps size=sm icon-right=arrow_drop_down padding='0 2px 0 6px'").classes("text-xs") \
                .tooltip("Change this variable's type"):
            with ui.menu().props("dense"):
                for key, label in ROLE_LABELS.items():
                    ui.menu_item(label, on_click=lambda n=name, k=key: self.set_role(n, k)) \
                        .props("dense").classes("text-sm" + (" text-weight-bold" if key == role else ""))

    def _variable_chart(self, role: str, col, chosen, share: bool) -> None:
        numeric = col.dtype.kind in "fiu" and role not in ("categorical", "source")
        if numeric:
            cats, heights = dataviews.compare_numeric(col.to_numpy(), chosen, share=share)
            cats = [f"{c:.3g}" for c in cats]
        else:
            cats, heights = dataviews.compare_categorical(col.to_numpy(), chosen, share=share)
        _compare_chart(cats, [(s.label, heights.get(s.key, []), s.colour) for s in chosen], share, levels=not numeric)

    def _split_card(self, df, spec) -> None:
        labels, counts = dataviews.split_counts(df, spec)
        colours = split_colours(labels)
        total = max(sum(counts), 1)
        with ui.card().classes("p-2").props("flat bordered"):
            with ui.row().classes("items-center justify-between w-full no-wrap"):
                ui.label(spec.split_column).classes("text-sm font-medium truncate")
                ui.badge("Train/test split", color=ROLE_COLORS["split"]).classes("text-xs")
            ui.echart({
                "grid": {"left": 40, "right": 10, "top": 12, "bottom": 24},
                "tooltip": {"trigger": "axis"},
                "xAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 9}},
                "yAxis": {"type": "value", "axisLabel": {"fontSize": 9}},
                "series": [{"type": "bar", "barCategoryGap": "20%",
                            "data": [{"value": c, "itemStyle": {"color": colours[k]}} for k, c in zip(labels, counts)],
                            "label": {"show": True, "position": "top", "fontSize": 9,
                                      "formatter": "{c}"}}],
                "animation": False,
            }).classes("w-full h-28")
            ui.label("Rows per label: " + ", ".join(f"{k} {100 * c / total:.0f}%" for k, c in zip(labels, counts))) \
                .classes("text-xs text-grey-7")

    def raw_matrix(self) -> None:
        spec, df = self.s.spec, self.s.df
        inputs = [v for v in spec.variables if v.role in ("continuous", "categorical", "source")]
        outputs = [v for v in spec.variables if v.role == "output"]
        if not inputs and not outputs:
            return
        x_cols = [Column(v.name, df[v.name].to_numpy(), v.role) for v in inputs]
        y_cols = [Column(v.name, df[v.name].to_numpy(), "output") for v in outputs]
        split = df[spec.split_column].astype(str).to_numpy() if spec.split_column else None
        with ui.card().props("flat bordered").classes("p-2 mb-2"):
            ui.label("The data the GP will see: each row is a sample. Darker = larger value "
                     "(purple / teal shades = category levels). Hover a cell for its value."
                     + (" The split bar shows how the rows divide into the test set and each training fold." if split is not None else "")).classes("text-xs text-grey-8")
            ui.html(matrix_svg(x_cols, y_cols, split=split), sanitize=False).style("max-width: 100%; overflow-x: auto")

    def scaled_matrix(self, design, prep) -> None:
        kinds = ["continuous"] * len(design.feature_names)
        for group in design.cat_cols:
            for j in group:
                kinds[j] = "categorical"
        for j in design.source_cols:
            kinds[j] = "source"
        x_cols = [Column(name, prep.X_train[:, j], kinds[j]) for j, name in enumerate(design.feature_names)]
        y_cols = [Column(self.s.spec.output, prep.y_train, "output")]
        with ui.card().props("flat bordered").classes("p-2 mb-2"):
            ui.label("Training data after the split, scaling and one-hot encoding: this is exactly the "
                     "X_train and y_train passed to GPR.").classes("text-xs text-grey-8")
            ui.html(matrix_svg(x_cols, y_cols, x_label="X_train", y_label="y_train", x_unit="columns"), sanitize=False) \
                .style("max-width: 100%; overflow-x: auto")

    # ---- train / test split (top of the Preprocessing view)
    def split_panel(self) -> None:
        """Random split, or a fixed test set + nested training folds, or the data's own label column."""
        s, pp = self.s, self.s.spec.preprocess
        n = len(s.df)
        file_col = s.file_split_column
        with ui.card().props("flat bordered").classes("p-2 mb-2 w-full gap-1"):
            with ui.row().classes("items-center gap-2 w-full"):
                ui.icon("call_split", color="brown-6", size="20px")
                ui.label("Train / test split").classes("text-sm font-medium")
                if file_col is None:
                    ui.space()
                    ui.toggle({"random": "Random split", "folds": "Test set + folds"},
                              value="folds" if s.fold_spec is not None else "random",
                              on_change=lambda e: self.set_split_mode(e.value)) \
                        .props("dense no-caps size=sm toggle-color=brown-6")
            if file_col is not None:
                ui.label(f"Comes from the data's '{file_col}' column. To make a test set and folds here instead, "
                         f"set '{file_col}' to 'Not used' under Data > Variables.").classes("text-xs text-brown-8")
            elif s.fold_spec is not None:
                self._fold_fields(s.fold_spec, n)
            else:
                with ui.row().classes("items-center gap-3 w-full"):
                    number_field("Test fraction", bind=(pp, "test_fraction"), min=0, max=0.8, step=0.05, format="%.2f",
                                 on_commit=lambda _: self.touch()).props("dense").classes("w-28")
                    number_field("Seed", bind=(pp, "seed"), min=0, step=1, format="%d", integer=True,
                                 on_commit=lambda _: self.touch()).props("dense").classes("w-24")
                    ui.switch("Shuffle", value=pp.shuffle,
                              on_change=lambda e: (setattr(pp, "shuffle", e.value), self.touch()))
                ui.label("Or pick 'Test set + folds' for one fixed test set and several training sets, "
                         "as in the benchmark experiments.").classes("text-xs text-grey-7")
            if pp.n_folds > 1:
                with ui.row().classes("items-center gap-3 w-full"):
                    number_field("Preview / train fold", bind=(pp, "train_fold"), min=1, step=1, format="%d",
                                 integer=True, clamp=lambda v: min(v, max(1, pp.n_folds)),
                                 on_commit=lambda _: self.touch()).props("dense").classes("w-36")
                    ui.switch("Run every fold (one model each)", value=pp.run_all_folds,
                              on_change=lambda e: (setattr(pp, "run_all_folds", e.value), self.touch()))
                    ui.label(f"{pp.n_folds} folds in the data").classes("text-xs text-grey-7")

    def _fold_fields(self, fs: "folds.FoldSpec", n: int) -> None:
        draft = folds.FoldSpec(**fs.to_dict())
        commit = lambda _: self.apply_folds(draft)  # noqa: E731
        with ui.row().classes("items-center gap-3 w-full"):
            number_field("Test rows", bind=(draft, "n_test"), min=0, max=n - 1, step=10, format="%d", integer=True,
                         on_commit=commit).props("dense").classes("w-28") \
                .tooltip("The fixed test set: the first rows of one seeded shuffle. It does not change with the folds.")
            number_field("Folds", bind=(draft, "n_folds"), min=1, max=1000, step=1, format="%d", integer=True,
                         on_commit=commit).props("dense").classes("w-24") \
                .tooltip("Independent training sets that share the test set. Nested: fold k is the same "
                         "whether you ask for 5 or 20 folds, and no row is used twice.")
            number_field("Training rows per fold", bind=(draft, "n_train"), min=1, step=10, format="%d",
                         integer=True, on_commit=commit).props("dense").classes("w-40")
            number_field("Seed", bind=(draft, "seed"), min=0, step=1, format="%d", integer=True,
                         on_commit=commit).props("dense").classes("w-20")
        with ui.row().classes("items-center gap-2 w-full"):
            ui.label(fs.summary(n) + f" (of {n:,}).").classes("text-xs text-grey-8")
            ui.space()
            ui.button("Suggest sizes", icon="auto_fix_high",
                      on_click=lambda: self.apply_folds(folds.suggest(n, fs.n_folds, fs.seed, fs.column))) \
                .props("flat dense no-caps size=sm") \
                .tooltip(f"Test: 20% of the rows (at most {folds.DEFAULT_TEST_CAP:,}). Each fold: the rest shared "
                         f"evenly (at most {folds.DEFAULT_TRAIN_CAP:,} rows).")
            ui.button("Save table with folds", icon="save", on_click=self.save_folds_table) \
                .props("flat dense no-caps size=sm") \
                .tooltip("Writes a CSV copy of the data with the label column to the project folder. "
                         "Not needed for training or the exported script: they rebuild the same labels.")
        ui.label(f"The '{fs.column}' column is added in memory only; your data file is not changed.") \
            .classes("text-xs text-grey-7")

    def set_split_mode(self, mode: str) -> None:
        try:
            if mode == "folds":
                fs = self._last_folds or folds.suggest(len(self.s.df), seed=self.s.spec.preprocess.seed)
                self.s.set_folds(folds.FoldSpec(**fs.to_dict()))
                self.log(f"Train/test split: {self.s.fold_spec.summary(len(self.s.df))}, seed {fs.seed}")
            else:
                self._last_folds = self.s.fold_spec or self._last_folds
                self.s.set_folds(None)
                self.log("Train/test split: random")
            self.s.code_override = None
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not make the folds", exc)
            self.prep_view.refresh()

    def apply_folds(self, fs: "folds.FoldSpec") -> None:
        try:
            self.s.set_folds(folds.FoldSpec(**fs.to_dict()))
            self.s.code_override = None
            self.log(f"Train/test split: {self.s.fold_spec.summary(len(self.s.df))}, seed {fs.seed}")
        except ValueError as exc:
            ui.notify(str(exc), type="warning", multi_line=True)
            self.prep_view.refresh()  # back to the settings in use

    def save_folds_table(self) -> None:
        fs, s = self.s.fold_spec, self.s
        if fs is None:
            return
        try:
            stem = Path(s.spec.data.path).stem if s.spec.data.path else s.spec.name
            folder = s.out_dir / "data"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{stem}_{fs.column}_test{fs.n_test}_{fs.n_folds}x{fs.n_train}_seed{fs.seed}.csv"
            s.df.to_csv(path, index=False)
            self.log(f"Saved the table with its '{fs.column}' column to {path}")
            ui.notify(f"Saved {path.name}", type="positive")
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not save the table", exc)

    @ui.refreshable
    def prep_view(self) -> None:
        if self.s.df is None:
            ui.label("Load data and pick inputs and an output to preview preprocessing.").classes("text-grey-7")
            return
        self.split_panel()
        if self.s.spec.problems():
            ui.label("Pick inputs and an output to preview preprocessing.").classes("text-grey-7")
            return
        try:
            design, prep = self.s.design(), self.s.prepared()
        except Exception as exc:  # noqa: BLE001
            ui.label(f"Cannot preprocess yet: {exc}").classes("text-negative")
            return
        self.scaled_matrix(design, prep)
        self._sync_views()
        names = self._order(self.s.spec.continuous + [self.s.spec.output])
        with ui.row().classes("items-center gap-1 w-full"):
            ui.label("Show:").classes("text-sm text-grey-8 mr-1")
            for name in names:
                self._drag_chip(name, name, name not in self.prep_hidden,
                                lambda e, n=name: self.toggle_prep_card(n, e.value))
            if self.var_order is not None:
                ui.button("Reset order", on_click=self._reset_order).props("flat dense no-caps size=sm") \
                    .tooltip("Outputs first, then the data's column order")
        ui.label(f"{len(prep.train_idx)} training rows, {len(prep.test_idx)} test rows"
                 + (f", {design.dropped_rows} rows dropped for missing values" if design.dropped_rows else "")
                 + ". Each transform is fit on the training rows only.") \
            .classes("text-xs text-grey-7")
        onehot = self.s.spec.categorical + self.s.spec.sources
        if onehot:
            ui.label(f"Not transformed (one-hot encoded instead): {', '.join(onehot)}.").classes("text-xs text-purple-8")
        self.prep_cards(design, prep)

    def toggle_prep_card(self, name: str, show: bool) -> None:
        (self.prep_hidden.discard if show else self.prep_hidden.add)(name)
        self.prep_cards.refresh()

    @ui.refreshable
    def prep_cards(self, design, prep) -> None:
        spec, pp = self.s.spec, self.s.spec.preprocess
        warnings = categorical_warnings(self.s.df, spec)
        with ui.grid().classes("w-full gap-2").style("grid-template-columns: repeat(auto-fill, minmax(330px, 1fr))"):
            for name in self._order(spec.continuous + [spec.output]):
                if name in self.prep_hidden:
                    continue
                is_out = name == spec.output
                if is_out:
                    train, test = design.y[prep.train_idx], design.y[prep.test_idx]
                    after = prep.y_train
                else:
                    j = spec.continuous.index(name)
                    train, test = design.X[prep.train_idx, j], design.X[prep.test_idx, j]
                    after = prep.X_train[:, j]
                kind, params = pp.transform_for(name, is_output=is_out)
                custom = name in pp.overrides
                options = {k: v["label"] for k, v in TRANSFORMS.items() if v["output"] or not is_out}
                with ui.card().props("flat bordered").classes("p-2 gap-1"):
                    with ui.row().classes("items-center w-full no-wrap gap-2"):
                        ui.label(name).classes("text-sm font-medium truncate")
                        ui.badge("output" if is_out else "input", color="orange" if is_out else "primary")
                        if custom:
                            ui.badge("custom", color="grey-7")
                        ui.space()
                        if custom:
                            ui.button(icon="restart_alt", on_click=lambda n=name: self.reset_transform(n)) \
                                .props("flat dense round size=sm").tooltip("Back to the default transform")
                    if name in warnings:
                        with ui.row().classes("items-start no-wrap gap-1 bg-amber-1 rounded p-1"):
                            ui.icon("warning", color="amber-9", size="16px")
                            ui.label(warnings[name]).classes("text-xs text-amber-10")
                    builtin = PreprocessSpec.y_scaling if is_out else PreprocessSpec.x_scaling
                    ui.select(with_default(options, builtin), value=kind,
                              on_change=lambda e, n=name, tr=train: self.set_transform(n, e.value, tr)) \
                        .props("dense options-dense " + DEFAULT_PROPS).classes("w-full")
                    with ui.row().classes("w-full no-wrap gap-0"):
                        with ui.column().classes("w-1/2"):
                            _bar_chart(*histogram(train), "before", color="#d9485f", height="h-28")
                        with ui.column().classes("w-1/2"):
                            after_chart = _bar_chart(*histogram(after), "after", color="#2f9e6e", height="h-28")
                    err = ui.label("").classes("text-xs text-negative")
                    for pname in TRANSFORMS[kind]["params"]:
                        lo, hi, step = param_range(kind, pname, train)
                        value = float(params.get(pname, lo))
                        lbl = ui.label(f"{pname} = {value:.3g}").classes("text-xs")
                        lbl.tooltip(PARAM_HELP.get(pname, ""))
                        slider = ui.slider(min=lo, max=hi, step=step, value=min(max(value, lo), hi)).props("dense")
                        slider.on("update:model-value",
                                  lambda e, n=name, k=kind, pn=pname, tr=train, te=test, ch=after_chart, lb=lbl, er=err:
                                  self.preview_param(n, k, pn, e.args, tr, te, ch, lb, er), throttle=0.08)
                        slider.on("change", lambda e, n=name, k=kind, pn=pname: self.commit_param(n, k, pn, e.args))

    def _current_params(self, name: str, kind: str) -> dict:
        pk, params = self.s.spec.preprocess.transform_for(name, is_output=(name == self.s.spec.output))
        return params if pk == kind else {}

    def set_transform(self, name: str, kind: str, train) -> None:
        pp = self.s.spec.preprocess
        current, _ = pp.transform_for(name, is_output=(name == self.s.spec.output))
        if kind == current and name in pp.overrides:
            return
        default_kind = pp.y_scaling if name == self.s.spec.output else pp.x_scaling
        params = default_params(kind, train)
        if kind == default_kind and params == default_params(kind):
            pp.overrides.pop(name, None)
        else:
            pp.overrides[name] = {"kind": kind, "params": params}
        self.log(f"{name}: {TRANSFORMS[kind]['label']}")
        self.touch()

    def reset_transform(self, name: str) -> None:
        self.s.spec.preprocess.overrides.pop(name, None)
        self.log(f"{name}: back to the default transform")
        self.touch()

    def preview_param(self, name, kind, pname, value, train, test, chart, lbl, err) -> None:
        params = {**self._current_params(name, kind), pname: float(value)}
        lbl.text = f"{pname} = {float(value):.3g}"
        try:
            tr, _te, _ = transform_column(kind, params, train, test)
            centres, counts = histogram(tr)
            chart.options["xAxis"]["data"] = [f"{c:.3g}" for c in centres]
            chart.options["series"][0]["data"] = counts
            chart.update()
            err.text = ""
        except Exception as exc:  # noqa: BLE001
            err.text = str(exc)

    def commit_param(self, name, kind, pname, value) -> None:
        params = {**self._current_params(name, kind), pname: round(float(value), 6)}
        self.s.spec.preprocess.overrides[name] = {"kind": kind, "params": params}
        self.touch()

    @ui.refreshable
    def cov_view(self) -> None:
        self._mf_args = None  # set again below when the kernel builds
        problems = self.s.spec.problems(preview=True) if self.s.df is not None else []
        if self.s.df is None or problems:
            msg = "Pick inputs and an output to see the kernel's covariance matrix."
            if problems and problems[0].startswith("Kernel"):
                msg = "Fix the kernel expression above to see its covariance matrix."
            ui.label(msg).classes("text-grey-7")
            self._draw_matrix_area()
            return
        try:
            design, prep = self.s.design(), self.s.prepared()
            if self.cov_kernel is None:
                self.cov_kernel = adapter.build_kernel(self.s.spec, design)
            X = prep.X_train
            if len(X) > MAX_HEATMAP_POINTS:
                X = X[np.linspace(0, len(X) - 1, MAX_HEATMAP_POINTS).astype(int)]
            if design.cont_cols:
                X = X[np.argsort(X[:, design.cont_cols[0]], kind="stable")]
            self.cov_points = X
            hypers = adapter.hyperparameters(self.cov_kernel, self.s.spec)
        except Exception as exc:  # noqa: BLE001
            ui.label(f"Cannot build the kernel: {exc}").classes("text-negative")
            self._draw_matrix_area()
            return
        sort_by = self.s.spec.continuous[0] if self.s.spec.continuous else "row order"
        with ui.row().classes("w-full no-wrap gap-4"):
            with ui.column().classes("grow"):
                ui.label(f"Prior covariance K(x, x') on {len(X)} training points, sorted by {sort_by}. "
                         "Move the sliders to see how each hyperparameter shapes it.").classes("text-xs text-grey-8") \
                    .style("max-width: 400px")
                self.heatmap = ui.echart(self._heatmap_options()).style("height: 380px; width: 400px")
                self.psd_label = ui.label("").classes("text-xs").style("max-width: 400px")
                self._show_psd()
            with ui.scroll_area().classes("w-64").style("height: 420px"):
                for h in hypers:
                    with ui.column().classes("gap-0 w-full"):
                        lbl = ui.label(f"{h.label} = {h.value:.2f}").classes("text-xs")
                        ui.tooltip(h.help)
                        ui.slider(min=h.lo, max=h.hi, step=0.05, value=round(h.value, 2)) \
                            .props("dense").on(
                                "update:model-value",
                                lambda e, h=h, lbl=lbl: self.on_hyper(h, e.args, lbl),
                                throttle=0.1)
                ui.button("Reset", icon="restart_alt", on_click=self.reset_cov).props("flat dense")
                trained = self._trained_values()
                ui.button("Use the trained values", icon="model_training", on_click=self.use_trained_values) \
                    .props("flat dense no-caps").set_enabled(bool(trained))
                ui.label("from the run shown in the Training view" if trained else
                         "(train, or open a run, to use its values)").classes("text-xs text-grey-7")
        self._mf_args = (hypers, prep)
        self._draw_matrix_area()

    def _trained_values(self) -> dict:
        """The shown run's selected restart as {(param, index): value} in the units the sliders use (log10 ...)."""
        run = getattr(self, "run", None)
        try:
            if run is None and self.s.run_path and Path(self.s.run_path).exists():
                run = GPRun(self.s.run_path)  # the run the Training view will show
            if run is None or run.selected is None or isinstance(run, multirun.MultiRun):
                return {}
            theta = np.asarray(run["theta_final"])[run.selected]
            return {(h["param"], int(h.get("index", 0))): float(v) for h, v in zip(run.manifest.get("hypers", []), theta)
                    if np.isfinite(v)}
        except Exception:  # noqa: BLE001
            return {}

    def use_trained_values(self) -> None:
        """Put the trained hyperparameters (and noise and mean) into the covariance view and the matrices."""
        vals = self._trained_values()
        if not vals or self.cov_kernel is None:
            return
        done = 0
        for h in adapter.hyperparameters(self.cov_kernel, self.s.spec):
            v = vals.get((f"covar_module.{h.param}", h.index))
            if v is not None:
                adapter.set_hyperparameter(self.cov_kernel, h.param, h.index, v)
                done += 1
        extra = {}
        for (param, _i), v in vals.items():
            if param.endswith("raw_noise"):
                # GP+'s log10 likelihood reports log10 of the noise; gpytorch's own reports the variance itself
                extra["noise"] = v if self.s.spec.kernel.likelihood != "gaussian" else float(np.log10(max(v, 1e-12)))
            elif param.endswith("raw_constant"):
                extra["c"] = v
        self._mf_trained = extra
        self.log(f"Covariance view: {done} trained kernel values from {Path(self.s.run_path).name}"
                 + (", noise and mean too" if extra else ""))
        if not done:
            ui.notify("The shown run's kernel does not match the Builder's kernel any more.", type="warning")
        self.cov_view.refresh()

    def _draw_matrix_area(self) -> None:
        holder, args = getattr(self, "matrix_holder", None), getattr(self, "_mf_args", None)
        if holder is None:
            return
        holder.clear()
        if args is None:  # no data or a kernel that cannot be built: no diagram
            return
        with holder:
            self.matrix_flow_panel(*args)

    def matrix_flow_panel(self, hypers, prep) -> None:
        """The GP as matrices (matrixflow.py): building the model and one prediction, with the slider values."""
        self._mf = {"hypers": hypers, "y": np.asarray(prep.y_train, dtype=float).reshape(-1),
                    "X_test": np.asarray(prep.X_test, dtype=float) if prep.X_test is not None and len(prep.X_test)
                    else np.asarray(prep.X_train, dtype=float)}
        self._mf.update(getattr(self, "_mf_trained", None) or {})  # noise and mean of the shown run, if asked
        with ui.expansion("The GP as matrices: from X to y, and one prediction", icon="grid_view",
                          value="cov.matrix_flow" in set(self.prefs.open_steps.split(","))) \
                .props("dense").classes("w-full gp-substep mt-2").style("max-width: 100%; min-width: 0") as exp:
            exp.on_value_change(lambda e: self._remember_open("matrix_flow", e.value))
            ui.label("Each block is a matrix with its real size under it (big ones are drawn shrunk). The values are "
                     "your data after preprocessing and the slider values above, so moving a slider changes K, the "
                     "draw of f and the prediction. Colours: light = small, dark = large (ε: red below 0, blue "
                     "above).").classes("text-xs text-grey-7").style("white-space: normal; max-width: 100%")
            with ui.row().classes("items-center gap-4"):
                ui.label("Noise σ²ₙ (log10)").classes("text-xs")
                ui.slider(min=-8, max=1, step=0.1, value=round(float(self._mf.get("noise", -2.0)), 1)).props("dense label") \
                    .classes("w-48").on("update:model-value", lambda e: self._set_mf("noise", float(e.args)),
                                         throttle=0.15)
                n_test = len(self._mf["X_test"])
                ui.label(f"Test input x* (row of the {'test' if prep.X_test is not None and len(prep.X_test) else 'training'} set)") \
                    .classes("text-xs")
                ui.slider(min=0, max=max(n_test - 1, 0), step=1, value=0).props("dense label").classes("w-48") \
                    .on("update:model-value", lambda e: self._set_mf("row", int(e.args)), throttle=0.15)
            ui.label("1. Building the model").classes("text-xs font-medium mt-1")
            self.mf_build = ui.html().classes("w-full").style("overflow-x: auto; max-width: 100%; min-width: 0")
            ui.label("2. One prediction: ŷ = c + k* (K + σ²ₙI)⁻¹ (y − c),  σ*² = k(x*, x*) − k* (K + σ²ₙI)⁻¹ k*ᵀ") \
                .classes("text-xs font-medium mt-1")
            self.mf_pred = ui.html().classes("w-full").style("overflow-x: auto; max-width: 100%; min-width: 0")
        self._mf.setdefault("noise", -2.0)
        self._mf.setdefault("row", 0)
        self._update_matrix_flow()

    def _remember_open(self, key: str, value: bool) -> None:
        now = [x for x in self.prefs.open_steps.split(",") if x and x != f"cov.{key}"] + ([f"cov.{key}"] if value else [])
        self.prefs.update(open_steps=",".join(now))

    def _set_mf(self, key: str, value) -> None:
        self._mf[key] = value
        self._update_matrix_flow()

    def _update_matrix_flow(self) -> None:
        from . import matrixflow

        mf = getattr(self, "_mf", None)
        if not mf or getattr(self, "mf_build", None) is None or self.cov_kernel is None:
            return
        try:
            # Both pictures use the same training rows: all of them, or (big data) the same evenly spaced subset,
            # labelled with the real count so the sizes always agree with each other and with the data.
            Xtr = np.asarray(self.s.prepared().X_train, dtype=float)
            n_all = len(Xtr)
            keep = np.arange(n_all) if n_all <= matrixflow.MAX_ROWS else \
                np.linspace(0, n_all - 1, matrixflow.MAX_ROWS).astype(int)
            Xp, yp = Xtr[keep], mf["y"][keep]
            K = adapter.covariance(self.cov_kernel, Xp)
            noise = 10.0 ** float(mf["noise"])
            c = float(mf["c"]) if "c" in mf else (float(np.mean(yp)) if len(yp) else 0.0)
            self.mf_build.content = matrixflow.build_svg(Xp, adapter.hyperparameters(self.cov_kernel, self.s.spec),
                                                         K, noise, c, n_total=n_all)
            if self.s.spec.is_multi_output:
                self.mf_build.content += self._multitask_picture(matrixflow, K, keep, n_all)
            row = min(int(mf["row"]), len(mf["X_test"]) - 1)
            xs = mf["X_test"][row]

            def kfn(A, B):
                import torch

                with torch.no_grad():
                    return self.cov_kernel(torch.as_tensor(A, dtype=adapter.DTYPE),
                                           torch.as_tensor(B, dtype=adapter.DTYPE)).to_dense().cpu().numpy()
            svg, _, _ = matrixflow.predict_svg(Xp, yp, xs, kfn, noise, c, n_total=n_all)
            self.mf_pred.content = svg
        except Exception as exc:  # noqa: BLE001
            self.mf_build.content = f"<span class='text-negative text-xs'>Cannot draw the matrices: " \
                                    f"{html.escape(str(exc))}</span>"

    def _multitask_picture(self, matrixflow, Kx, keep, n_all) -> str:
        """B ⊗ Kx: B from the shown run when it is a multi-output run of these outputs, else the data's."""
        spec, B, learned = self.s.spec, None, False
        run = self.run._parent if isinstance(getattr(self, "run", None), OutputView) else None
        if run is not None and run.outputs == spec.outputs:
            B = matrixflow.task_covariance(run.state_dict())
            learned = B is not None
        if B is None:
            Y = np.asarray(self.s.prepared().Y_train, dtype=float)[keep]
            B = np.corrcoef(Y.T) if len(Y) > 1 else np.eye(len(spec.outputs))
        head = ("<div class='text-xs text-grey-7' style='margin-top:6px'>Several outputs: the covariance of all "
                f"{n_all * len(spec.outputs)} training values ({n_all} rows × {len(spec.outputs)} outputs) is B ⊗ Kx. "
                "The picture above is for the first output, "
                f"{html.escape(spec.outputs[0])}.</div>")
        return head + matrixflow.multitask_svg(Kx, B, spec.outputs, int(spec.kernel.task_rank), learned,
                                               n_total=n_all)

    def _show_psd(self) -> None:
        """Say whether K is a valid covariance matrix (no negative eigenvalues)."""
        lam = self.cov_min_eig
        if lam is None:
            self.psd_label.text = ""
            return
        tol = 1e-8 * max(1.0, abs(self.cov_max))
        if lam >= -tol:
            self.psd_label.text = f"Valid covariance: smallest eigenvalue of K is {lam:.2g} (not negative)."
            self.psd_label.classes(replace="text-xs text-positive")
        else:
            self.psd_label.text = (f"Not a valid covariance: K has a negative eigenvalue ({lam:.3g}), so some "
                                   "combinations of points would get a negative variance.")
            self.psd_label.classes(replace="text-xs text-negative")

    def _heatmap_options(self) -> dict:
        K = adapter.covariance(self.cov_kernel, self.cov_points)
        try:
            self.cov_min_eig = float(np.linalg.eigvalsh(0.5 * (K + K.T)).min()) if np.isfinite(K).all() else None
        except np.linalg.LinAlgError:
            self.cov_min_eig = None
        self.cov_max = float(np.nanmax(np.abs(K))) if K.size else 1.0
        n = len(K)
        data = [[j, n - 1 - i, round(float(K[i, j]), 4)] for i in range(n) for j in range(n)]
        return {
            "animation": False,
            "tooltip": {"position": "top"},
            "grid": {"left": 10, "right": 70, "top": 10, "bottom": 10, "containLabel": False},
            "xAxis": {"type": "category", "data": list(range(n)), "show": False},
            "yAxis": {"type": "category", "data": list(range(n)), "show": False},
            "visualMap": {"min": float(min(np.nanmin(K), 0.0)), "max": float(max(np.nanmax(K), 1e-12)),
                          "calculable": True, "orient": "vertical", "right": 0, "top": "middle", "itemHeight": 200,
                          "inRange": {"color": (["#b2182b", "#f4a582"] if np.nanmin(K) < 0 else [])
                                      + ["#f7fcf0", "#ccebc5", "#7bccc4", "#2b8cbe", "#084081"]}},
            "series": [{"type": "heatmap", "data": data, "progressive": 0}],
        }

    def on_hyper(self, h: adapter.Hyper, value, lbl: ui.label) -> None:
        try:
            value = float(value)
            adapter.set_hyperparameter(self.cov_kernel, h.param, h.index, value)
            lbl.text = f"{h.label} = {value:.2f}"
            opts = self._heatmap_options()
            self.heatmap.options["series"] = opts["series"]
            self.heatmap.options["visualMap"] = opts["visualMap"]
            self.heatmap.update()
            self._show_psd()
            self._update_matrix_flow()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not update the kernel", exc)

    def reset_cov(self) -> None:
        self.cov_kernel = None
        self._mf_trained = None
        self.cov_view.refresh()

    @ui.refreshable
    def model_view(self) -> None:
        if self.s.df is None or self.s.spec.problems():
            ui.label("The model structure appears once data and variables are set.").classes("text-grey-7")
            return
        try:
            design, prep = self.s.design(), self.s.prepared()
            model = adapter.build_model(self.s.spec, design, prep.X_train, prep.y_train)
        except Exception as exc:  # noqa: BLE001
            ui.label(f"Cannot build the model: {exc}").classes("text-negative")
            return
        spec = self.s.spec
        lines = [f"Inputs: {len(design.feature_names)} columns in X, output: {spec.output}",
                 f"cont_cols = {design.cont_cols}  ({', '.join(spec.continuous) or 'none'})"]
        if design.cat_cols:
            lines.append(f"cat_cols = {design.cat_cols}  ({', '.join(spec.categorical)})")
        if design.source_cols:
            lines.append(f"source_cols = {design.source_cols}  ({', '.join(spec.sources)})")
        for name, levels in design.levels.items():
            lines.append(f"  {name} levels: {levels}")
        n_params = sum(p.numel() for p in model.parameters())
        lines.append(f"Trainable parameters: {n_params}")
        ui.code("\n".join(lines), language="text").classes("w-full text-xs")
        ui.code(str(model), language="text").classes("w-full text-xs")

    @ui.refreshable
    def hyper_view(self) -> None:
        spec, hy = self.s.spec, self.s.spec.hyper
        kinds = [k for k in hyper.relevant_kinds(spec) if k != "projection_matrix"]
        t = spec.train
        if self.hyper_starts is None and self.s.df is not None and not spec.problems(preview=True):
            try:
                design, prep = self.s.design(), self.s.prepared()
                model = adapter.build_model(spec, design, prep.X_train, prep.y_train)
                self.hyper_starts = hyper.starting_values(model, hy, t.num_inits, t.seed)
                self.hyper_note = ""
            except Exception as exc:  # noqa: BLE001
                self.hyper_starts, self.hyper_note = {}, f"Could not draw the restarts' starting values: {exc}"
        starts = self.hyper_starts or {}
        priors_on = spec.uses_priors
        with ui.row().classes("w-full items-center gap-3"):
            ui.label("Where the restarts start" + (", and the priors" if priors_on else "")) \
                .classes("text-sm font-medium")
            legend = [("init", "initializer density")] + ([("prior", "prior density")] if priors_on else []) \
                + [("start", f"start of each of the {t.num_inits} restarts (train seed {t.seed})")]
            for key, label in legend:
                with ui.row().classes("items-center gap-1"):
                    ui.element("div").style(f"width:12px;height:3px;background:{HYPER_COLORS[key]}")
                    ui.label(label).classes("text-xs text-grey-8")
        if not priors_on:
            ui.label(f"The loss is {OBJECTIVE_SHORT[t.objective]}, which uses no priors, so none are drawn. Pick MAP "
                     "(Loss, at the top of the settings on the left, or Trainer setup > Loss) to set priors and see "
                     "them here as red curves.").classes("text-xs text-grey-7")
        if self.s.df is None:
            ui.label("Load data to see the restarts' starting values; the densities are shown already.") \
                .classes("text-xs text-grey-7")
        if self.hyper_note:
            ui.label(self.hyper_note).classes("text-xs text-negative")
        ui.label("Grey bands: outside the hyperparameter's constraint (GP+'s default, or yours from the "
                 "settings on the left).").classes("text-xs text-grey-6")
        with ui.element("div").classes("w-full grid gap-2").style(
                "grid-template-columns: repeat(auto-fill, minmax(340px, 1fr))"):
            for kind in kinds:
                with ui.card().props("flat bordered").classes("p-1"):
                    ui.echart(chartzoom.add_zoom(self._hyper_chart(kind, starts.get(kind, [])),
                                                  {"right": 4, "itemSize": 10, "itemGap": 6})).classes("w-full h-56")
        if "projection_matrix" in hyper.relevant_kinds(spec):
            cfg = hyper.init_for(hy, "projection_matrix")
            params = ", ".join(f"{p} {cfg[p]:g}" for p, _, _ in hyper.INIT_METHODS[cfg["method"]][1])
            ui.label(f"Latent maps (MVMF): {hyper.INIT_METHODS[cfg['method']][0].lower()} start, {params}. "
                     "Each restart draws them with its own seed.").classes("text-xs text-grey-8 mt-2")

    def _hyper_chart(self, kind: str, starts: list) -> dict:
        hy, info = self.s.spec.hyper, hyper.KINDS[kind]
        cfg, prior = hyper.init_for(hy, kind), hyper.prior_for(hy, kind)
        if not self.s.spec.uses_priors:
            prior = {"kind": "none"}  # MLE: no prior curve, and the x range follows the initializer alone
        lo, hi = hyper.plot_range(kind, cfg, prior)
        flat = [v for run in starts for v in run]
        if flat:
            lo, hi = min(lo, min(flat) - 0.1), max(hi, max(flat) + 0.1)
        lo, hi = math.floor(lo * 2) / 2, math.ceil(hi * 2) / 2
        n = 241
        xs = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        series = []
        dens = hyper.init_density(cfg, xs)
        top = 1.0
        if dens is not None:
            top = max(dens) or 1.0
            series.append({"type": "line", "name": "initializer", "data": [[x, y] for x, y in zip(xs, dens)],
                           "showSymbol": False, "lineStyle": {"color": HYPER_COLORS["init"], "width": 2},
                           "areaStyle": {"color": HYPER_COLORS["init"], "opacity": 0.12}, "z": 2})
        elif cfg["method"] == "constant":
            series.append({"type": "line", "name": "initializer", "showSymbol": False,
                           "data": [[cfg["value"], 0], [cfg["value"], 1]],
                           "lineStyle": {"color": HYPER_COLORS["init"], "width": 2}})
        pd_ = hyper.prior_density(prior, xs)
        if pd_ is not None:
            top = max(top, max(pd_))
            series.append({"type": "line", "name": "prior", "data": [[x, y] for x, y in zip(xs, pd_)],
                           "showSymbol": False, "lineStyle": {"color": HYPER_COLORS["prior"], "width": 2,
                                                               "type": "dashed"}, "z": 3})
        if flat:
            pts = [[v, top * (0.04 + 0.05 * (j % 4))] for run in starts for j, v in enumerate(run)]
            series.append({"type": "scatter", "name": "restart starts", "data": pts, "symbolSize": 6,
                           "itemStyle": {"color": HYPER_COLORS["start"], "opacity": 0.7}, "z": 4})
        c_lo, c_hi = hyper.constraint_bounds(hyper.constraint_for(hy, kind, self.s.spec.kernel.likelihood))
        bands = ([[{"xAxis": lo}, {"xAxis": c_lo}]] if math.isfinite(c_lo) and c_lo > lo else []) + \
                ([[{"xAxis": c_hi}, {"xAxis": hi}]] if math.isfinite(c_hi) and c_hi < hi else [])
        if bands and series:
            series[0]["markArea"] = {"silent": True, "itemStyle": {"color": "rgba(0,0,0,0.06)"}, "data": bands}
        sub = ("ARD: dots of all inputs together" if kind == "raw_lengthscale" and flat and len(starts[0]) > 1
               else "")
        return {
            "title": {"text": info["label"], "subtext": sub, "left": 8, "top": 2,
                      "textStyle": {"fontSize": 12, "fontWeight": "normal"}, "subtextStyle": {"fontSize": 10}},
            "grid": {"left": 44, "right": 12, "top": 44 if sub else 32, "bottom": 26},
            "tooltip": {"trigger": "item"},
            "xAxis": {"type": "value", "min": math.floor(lo * 2) / 2, "max": math.ceil(hi * 2) / 2,
                      "axisLabel": {"fontSize": 10}},
            "yAxis": {"type": "value", "min": 0, "axisLabel": {"fontSize": 10}},
            "series": series,
            "animation": False,
        }
