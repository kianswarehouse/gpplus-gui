"""The builder's left side: data, variables, preprocessing, kernel.

A mixin of :class:`gpplus_gui.app.MainPage`: the methods use ``self`` (the page) and the names of
``pagecommon``. Moved here from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class BuilderMixin:
    # ------------------------------------------------------------------ builder
    def build_builder(self) -> None:
        builders = {"load": self.build_data_step, "vars": self.build_variables_step,
                    "prep": self.build_preprocess_step, "kernel": self.build_kernel_step,
                    "model": self.build_model_step, "hyper": self.build_hyper_step,
                    "optim": self.build_optimizer_step, "loss": self.build_loss_step, "run": self.build_run_step}
        self.sections_mode = self.prefs.step_style == "stepper"  # Settings > Layout > Builder steps
        self.stepper, self.section_exp = None, {}
        if self.sections_mode:
            self._build_sections(builders)
            return
        style = ("vertical flat animated header-nav" if self.prefs.step_style == "linked"
                 else "flat animated header-nav alternative-labels")
        with ui.stepper(on_value_change=lambda e: self.on_section(e.value, "left")) \
                .props(style).classes("w-full") as self.stepper:
            for sec, d in SECTIONS.items():
                with ui.step(sec, title=d["title"], icon=d["icon"]).props(f"active-color={d['color']} "
                                                                           f"done-color={d['color']}"):
                    self._section_body(sec, d, builders)
                    with ui.stepper_navigation():
                        self._step_buttons(sec)

    def _build_sections(self, builders: dict) -> None:
        """The three sections as panels that open and close on their own (several at once). Choosing a section or a
        step here leaves the views on the right alone; each section's Open editor shows its view there."""
        open_now = set(self.prefs.open_sections.split(","))
        with ui.column().classes("w-full gap-1 px-1"):
            for sec, d in SECTIONS.items():
                exp = ui.expansion(value=sec in open_now).props("dense switch-toggle-side") \
                    .classes("w-full gp-section rounded")
                with exp.add_slot("header"):
                    with ui.row().classes("w-full items-center no-wrap gap-2"):
                        ui.icon(d["icon"], size="20px", color=d["color"])
                        ui.label(d["title"]).classes(f"text-{d['color']} text-base font-medium")
                        ui.space()
                        views = ", ".join(v[0] for v in d["views"].values())
                        ui.button("Open editor", icon="open_in_new", on_click=lambda sec=sec: self.open_editor(sec)) \
                            .props(f"flat dense no-caps size=sm color={d['color']}") \
                            .on("click", js_handler="(e) => e.stopPropagation()") \
                            .tooltip(f"Show this step's view on the right ({views}), with the full editor and plots")
                exp.on_value_change(lambda e, sec=sec: self._section_toggled(sec, bool(e.value)))
                self.section_exp[sec] = exp
                with exp:
                    self._section_body(sec, d, builders)
                    with ui.row().classes("gap-2 pb-2"):
                        self._step_buttons(sec)

    def _section_body(self, sec: str, d: dict, builders: dict) -> None:
        first = next(iter(d["steps"]))
        if self.prefs.substep_style == "dropdowns":
            self._section_dropdowns(sec, d, builders)
            return
        with ui.tabs(value=first, on_change=lambda e, sec=sec: self.on_step(sec, e.value, "left")) \
                .props(f"dense no-caps align=left active-color={d['color']} indicator-color={d['color']}") \
                .classes("w-full gp-steps text-grey-8") as tabs:
            for key, label in d["steps"].items():
                ui.tab(key, label=label)
        self.step_tabs[sec] = tabs
        H.how_to(sec)
        with ui.tab_panels(tabs, value=first).props("animated keep-alive").classes("w-full"):
            for key in d["steps"]:
                with ui.tab_panel(key).classes("px-0 py-2"):
                    builders[key]()

    def _section_dropdowns(self, sec: str, d: dict, builders: dict) -> None:
        """A section's steps as dropdowns stacked vertically, several open at once (Settings > Layout >
        Sub-sections). ``step_tabs[sec]`` is then a :class:`StepPanels`, which works like the tabs for the rest."""
        open_now = set(self.prefs.open_steps.split(","))
        group = StepPanels()
        self.step_tabs[sec] = group
        H.how_to(sec)
        mine = [k for k in d["steps"] if f"{sec}.{k}" in open_now]
        group.value = mine[0] if mine else next(iter(d["steps"]))
        with ui.column().classes("w-full gap-1"):
            for key, label in d["steps"].items():
                exp = ui.expansion(label, value=f"{sec}.{key}" in open_now) \
                    .props(f"dense header-class='text-{d['color']} text-subtitle2'").classes("w-full gp-substep")
                exp.on_value_change(lambda e, key=key: self._substep_toggled(sec, key, bool(e.value)))
                group.exps[key] = exp
                with exp, ui.column().classes("w-full px-1 pb-2"):
                    builders[key]()

    def _substep_toggled(self, sec: str, key: str, opened: bool) -> None:
        """Remember open sub-sections; opening one makes it the section's current step (Open editor, Next)."""
        now = [s for s in self.prefs.open_steps.split(",") if s and s != f"{sec}.{key}"]
        if opened:
            now.append(f"{sec}.{key}")
            self.step_tabs[sec].value = key
            self.on_step(sec, key, "left")
        self.prefs.update(open_steps=",".join(now))

    def _step_buttons(self, sec: str) -> None:
        tabs = self.step_tabs[sec]
        nxt = ui.button("Next", on_click=lambda sec=sec: self.step_by(sec, 1))
        if sec == "trainer":
            nxt.bind_visibility_from(tabs, "value", lambda v: v != "run")
        if sec == "data":
            nxt.bind_enabled_from(self.s, "df", lambda d: d is not None)
        if sec != "data":
            ui.button("Back", on_click=lambda sec=sec: self.step_by(sec, -1)).props("flat")

    def _section_toggled(self, sec: str, opened: bool) -> None:
        """Remember which sections are open (Settings > Layout keeps the rest)."""
        now = [s for s in SECTIONS if (s == sec and opened) or (s != sec and self.section_exp[s].value)]
        self.prefs.update(open_sections=",".join(now))

    def _open_section(self, sec: str) -> None:
        """Bring a builder section into view on the left: open its panel, or select it in the stepper."""
        if self.sections_mode:
            if not self.section_exp[sec].value:
                self.section_exp[sec].set_value(True)
        elif self.stepper is not None:
            self.stepper.set_value(sec)

    def open_editor(self, sec: str, step: Optional[str] = None) -> None:
        """Show the view on the right that belongs to a section's current step (or ``step``)."""
        view = STEP_VIEW[step or self.step_tabs[sec].value]
        self._linking = True
        try:
            self.section_tabs.set_value(sec)
            self.view_tabs[sec].set_value(view)
        finally:
            self._linking = False
        self.on_view_shown()

    # ---- linking the left steps and the right views
    def step_by(self, sec: str, delta: int) -> None:
        """Next / Back: the next step of this section, then the next section's first step."""
        steps = [(s, st) for s, d in SECTIONS.items() for st in d["steps"]]
        i = steps.index((sec, self.step_tabs[sec].value)) + delta
        if 0 <= i < len(steps):
            new_sec, new_step = steps[i]
            self.step_tabs[new_sec].set_value(new_step)
            if self.sections_mode and new_sec != sec:  # leave the finished section folded, open the next one
                self.section_exp[sec].set_value(False)
            self._open_section(new_sec)
            self.on_step(new_sec, new_step, "left")

    def on_section(self, sec: str, side: str) -> None:
        if self._linking or sec not in SECTIONS or self.section_tabs is None:
            return
        if getattr(self, "sections_mode", False):  # sections: the left and the right are chosen apart (Open editor)
            if side == "right":
                self.on_view_shown()
            return
        self._linking = True
        try:
            if side == "left":
                self.section_tabs.set_value(sec)
                self.view_tabs[sec].set_value(STEP_VIEW[self.step_tabs[sec].value])
            else:
                self._open_section(sec)
                view = self.view_tabs[sec].value
                if STEP_VIEW[self.step_tabs[sec].value] != view:
                    self.step_tabs[sec].set_value(VIEW_STEP[view])
        finally:
            self._linking = False
        self.on_view_shown()

    def on_step(self, sec: str, key: str, side: str) -> None:
        if self._linking or self.section_tabs is None or len(self.view_tabs) < len(SECTIONS):
            return
        if getattr(self, "sections_mode", False):
            if side == "right":
                self.on_view_shown()
            return
        self._linking = True
        try:
            if side == "left":
                self.section_tabs.set_value(sec)
                self.view_tabs[sec].set_value(STEP_VIEW[key])
            else:  # a view on the right: show its step on the left, unless the step shown already belongs to it
                self._open_section(sec)
                if STEP_VIEW[self.step_tabs[sec].value] != key:
                    self.step_tabs[sec].set_value(VIEW_STEP[key])
        finally:
            self._linking = False
        self.on_view_shown()

    def show_view(self, view: str) -> None:
        """Open one view on the right (and its section and step on the left)."""
        sec = VIEW_SECTION[view]
        self._linking = True
        try:
            self.section_tabs.set_value(sec)
            self.view_tabs[sec].set_value(view)
        finally:
            self._linking = False
        self.on_step(sec, view, "right")

    def on_view_shown(self) -> None:
        if self.section_tabs.value == "gp" and self.view_tabs["gp"].value == "hyper":
            self.hyper_view.refresh()

    # ---- 1. data
    def build_data_step(self) -> None:
        ui.markdown("Load a **CSV**, **Excel**, **.npy** or **.npz** file. "
                    "From Python you can also call `gpplus_gui.launch(X, y)`.").classes("text-sm")
        self.path_input = ui.input("File path", placeholder=r"C:\data\my_data.csv").classes("w-full").props("dense clearable")
        with ui.row().classes("items-center gap-2"):
            ui.button("Browse...", icon="folder_open", on_click=self.browse_file).props("outline dense no-caps") \
                .tooltip("Pick a data file: the project folder's files, recent ones, or the Windows file dialog")
            ui.button("Load", icon="upload_file", on_click=self.load_from_path).props("dense")
        with ui.row().classes("items-center gap-2 w-full"):
            self.sheet_select = ui.select([], label="Excel sheet").props("dense").classes("w-40")
            self.sheet_select.set_visibility(False)
            self.header_row = number_field("Header row", value=0, min=0, step=1, format="%d", integer=True).props("dense").classes("w-28")
        with ui.expansion("...or drop a file here", icon="cloud_upload").classes("w-full text-sm"):
            ui.upload(on_upload=self.on_upload, auto_upload=True, max_files=1).props("accept=.csv,.txt,.tsv,.xlsx,.xls,.npy,.npz flat bordered").classes("w-full")
            ui.label("Uploaded files are copied into the project folder.").classes("text-xs text-grey-7")
        with ui.expansion("...or generate a test problem", icon="science").classes("w-full text-sm"):
            self.build_generator()
        self.data_info = ui.label("No data loaded yet.").classes("text-sm text-grey-8")

    def build_generator(self) -> None:
        g = self.gen
        ui.label("Synthetic train and test sets, made like the GP-vs-TabPFN benchmarks. The test rows become "
                 "the test set (a 'split' column), so the random split is not used.") \
            .classes("text-xs text-grey-7")
        problems = {k: p.label for k, p in synthetic.PROBLEMS.items()}
        note = ui.label(synthetic.PROBLEMS[g.problem].note).classes("text-xs text-grey-7")
        with ui.row().classes("gap-3 items-end w-full"):
            ui.select(problems, label="Test function", on_change=lambda e: note.set_text(
                synthetic.PROBLEMS[e.value].note)).bind_value(g, "problem").props("dense").classes("w-60")
            number_field("Inputs (D)", bind=(g, "dims"), min=1, max=100, step=1, format="%d", integer=True) \
                .props("dense").classes("w-24") \
                .bind_visibility_from(g, "problem", lambda p: synthetic.PROBLEMS[p].dims is None)
        with ui.row().classes("gap-3"):
            number_field("Training points", bind=(g, "n_train"), min=2, step=10, format="%d", integer=True) \
                .props("dense").classes("w-32") \
                .tooltip("Per fold")
            number_field("Folds (seeds)", bind=(g, "n_folds"), min=1, max=100, step=1, format="%d", integer=True) \
                .props("dense").classes("w-28") \
                .tooltip("Independent training sets that share one test set. Nested: fold k is the same "
                         "whether you ask for 5 or 20 folds, and no point is used twice.")
            number_field("Test points", bind=(g, "n_test"), min=0, step=100, format="%d", integer=True) \
                .props("dense").classes("w-28")
            number_field("Seed", bind=(g, "seed"), min=0, step=1, format="%d", integer=True) \
                .props("dense").classes("w-20")
        ui.checkbox("Same noise for test and train").bind_value(g, "same_noise").props("dense").classes("text-xs")
        with ui.row().classes("gap-3"):
            number_field("Train noise", bind=(g, "train_noise"), min=0, step=0.01, format="%.3f") \
                .props("dense").classes("w-28") \
                .tooltip("Noise std as a fraction of the std of the clean test outputs (0.05 = 5%)")
            number_field("Test noise", bind=(g, "test_noise"), min=0, step=0.01, format="%.3f") \
                .props("dense").classes("w-28") \
                .bind_enabled_from(g, "same_noise", lambda same: not same) \
                .tooltip("0 scores against the true function")
            ui.select(with_default(synthetic.NOISE_TYPES, synthetic.GenSpec.noise_type), label="Noise").props(DEFAULT_PROPS).bind_value(g, "noise_type").props("dense").classes("w-44")
        with ui.row().classes("gap-3 items-center"):
            ui.select(with_default(synthetic.SAMPLINGS, synthetic.GenSpec.sampling), label="Sampling").props(DEFAULT_PROPS).bind_value(g, "sampling").props("dense").classes("w-56")
            ui.button("Generate", icon="auto_awesome", on_click=self.generate_data).props("dense")

    def generate_data(self) -> None:
        g = self.gen
        try:
            df = synthetic.generate(g)
            folder = self.s.out_dir / "data"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{g.file_stem()}.csv"
            df.to_csv(path, index=False)
            self.path_input.value = str(path)
            self.s.load_file(str(path))
            self.s.spec.data.generator = g.to_dict()
            self.s.code_override = None
            self.log(f"Generated {synthetic.PROBLEMS[g.problem].label}: {g.n_train} train + {g.n_test} test rows, "
                     f"{synthetic.SAMPLINGS[g.sampling]}, seed {g.seed} -> {path}")
            ui.notify(f"Generated {path.name}", type="positive")
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not generate the data", exc)

    async def browse_file(self) -> None:
        start = filepicker.start_folder(self.path_input.value, self.s.spec.data.path, self.s.project_dir)
        p = await filepicker.pick("open", "data", folder=start)
        if p is not None:
            self.path_input.value = str(p)
            self.refresh_sheets()
            self.load_from_path()
            if self.s.df is not None:
                filepicker.RECENT.add("data", p)

    def refresh_sheets(self) -> None:
        p = (self.path_input.value or "").strip().strip('"')
        if p.lower().endswith((".xlsx", ".xls")) and Path(p).exists():
            sheets = excel_sheets(p)
            self.sheet_select.set_options(sheets, value=sheets[0])
            self.sheet_select.set_visibility(True)
        else:
            self.sheet_select.set_visibility(False)

    def load_from_path(self) -> None:
        p = (self.path_input.value or "").strip().strip('"')
        if not p:
            ui.notify("Type or browse to a file first.", type="warning")
            return
        if not Path(p).exists():
            ui.notify(f"File not found: {p}", type="negative")
            return
        if p.lower().endswith((".xlsx", ".xls")) and not self.sheet_select.visible:
            self.refresh_sheets()
        try:
            sheet = self.sheet_select.value if self.sheet_select.visible else None
            self.s.load_file(p, sheet=sheet, header_row=int(self.header_row.value or 0))
            self.s.code_override = None
            self.log(f"Loaded {p}: {len(self.s.df)} rows x {len(self.s.df.columns)} columns")
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not load the file", exc)

    async def on_upload(self, e) -> None:
        try:
            target_dir = self.s.out_dir / "data"
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / Path(e.file.name).name
            await e.file.save(target)
            self.path_input.value = str(target)
            self.refresh_sheets()
            self.load_from_path()
        except Exception as exc:  # noqa: BLE001
            self.fail("Upload failed", exc)

    # ---- 2. variables
    def build_variables_step(self) -> None:
        ui.markdown("Set what each column is. You can also change it from the dropdown on each plot in the "
                    "**Data** view, or switch a variable off there with its faint **✕**.").classes("text-sm")
        self.variables_list()

    @ui.refreshable
    def variables_list(self) -> None:
        if not self.s.spec.variables:
            ui.label("Load data first.").classes("text-grey-7 text-sm")
            return
        options = {k: v for k, v in ROLE_LABELS.items()}
        warnings = categorical_warnings(self.s.df, self.s.spec) if self.s.df is not None else {}
        for var in self.s.spec.variables:
            info = column_summary(self.s.df[var.name]) if self.s.df is not None else {}
            with ui.row().classes("items-center w-full no-wrap gap-2"):
                ui.icon("circle", color=ROLE_COLORS[var.role], size="10px")
                with ui.column().classes("gap-0 grow"):
                    ui.label(var.name).classes("text-sm font-medium" + (" text-grey-6 line-through" if var.role == "ignore" else ""))
                    if info.get("kind") == "numeric":
                        ui.label(f"{info['min']:.4g} to {info['max']:.4g}, {info['unique']} unique").classes("text-xs text-grey-7")
                    elif info:
                        ui.label(f"text, {info['unique']} levels").classes("text-xs text-grey-7")
                ui.select(options, value=var.role, on_change=lambda e, n=var.name: self.set_role(n, e.value)) \
                    .props("dense options-dense").classes("w-44")
            if var.name in warnings:
                with ui.row().classes("items-start no-wrap gap-1 pl-4"):
                    ui.icon("warning", color="amber-9", size="16px")
                    ui.label(warnings[var.name]).classes("text-xs text-amber-10")
        problems = [p for p in self.s.spec.problems() if "test fraction" not in p.lower()]
        for p in problems:
            ui.label(p).classes("text-xs text-negative")

    def set_role(self, name: str, role: str) -> None:
        if self.s.spec.role_of(name) == role:
            return
        # Keep the variable's plot where it is shown: a set on its default plots would otherwise
        # drop it once the variable is "Not used" (only used variables are shown by default).
        for vs in self.view_sets:
            if name in dataviews.shown_plots(vs, self.s.spec):
                dataviews.toggle_plot(vs, self.s.spec, name, True)
        self.s.spec.set_role(name, role)
        self.log(f"{name}: {ROLE_LABELS[role]}")
        warning = categorical_warnings(self.s.df, self.s.spec).get(name)
        if warning:
            ui.notify(warning, type="warning", multi_line=True, timeout=8000)
            self.log(f"[warning] {warning}")
        self.touch()

    # ---- 3. preprocessing
    def build_preprocess_step(self) -> None:
        pp = self.s.spec.preprocess
        ui.select(with_default(X_SCALINGS, PreprocessSpec.x_scaling), label="Default transform for inputs", on_change=lambda _: self.touch()) \
            .bind_value(pp, "x_scaling").classes("w-full").props("dense " + DEFAULT_PROPS)
        ui.select(with_default(Y_SCALINGS, PreprocessSpec.y_scaling), label="Default transform for the output", on_change=lambda _: self.touch()) \
            .bind_value(pp, "y_scaling").classes("w-full").props("dense " + DEFAULT_PROPS)
        ui.label("Change single variables, and tune log / power / Beta shapes with sliders, in the "
                 "Preprocessing view on the right.").classes("text-xs text-grey-7")
        ui.label("The train / test split (a random split, or a fixed test set with training folds) is set at "
                 "the top of the Preprocessing view too.").classes("text-xs text-grey-7")
        self.advice_box()

    @ui.refreshable
    def advice_box(self) -> None:
        try:
            tips = advice(self.s.design(), self.s.spec.preprocess, self.s.spec.continuous, self.s.spec.output) if self.s.df is not None and not self.s.spec.problems() else []
        except Exception:  # noqa: BLE001
            tips = []
        for tip in tips:
            with ui.row().classes("items-start no-wrap gap-1"):
                ui.icon("lightbulb", color="amber-8", size="18px")
                ui.label(tip).classes("text-xs")

    # ---- 4. kernel
    def build_kernel_step(self) -> None:
        k = self.s.spec.kernel
        self.mvmf_note = ui.label("").classes("text-xs text-teal-8")
        with ui.column().classes("w-full gap-1") as simple:
            kinds = {kk: v + ("" if caps.kernel_available(kk) else " (not in this GP+)")
                     for kk, v in with_default(KERNELS, KernelSpec.kind).items()
                     if caps.kernel_available(kk) or kk == k.kind}
            ui.select(kinds, label="Kernel for continuous inputs", on_change=lambda _: self.on_kernel_change()) \
                .bind_value(k, "kind").classes("w-full").props("dense " + DEFAULT_PROPS)
            number_field("Power (1 to 2)", bind=(k, "power"), min=1, max=2, step=0.1, format="%.2f",
                         on_commit=lambda _: self.on_kernel_change()) \
                .bind_visibility_from(k, "kind", lambda v: v == "power_exponential").props("dense").classes("w-32")
            ui.select({0.5: "ν = 0.5", 1.5: "ν = 1.5", 2.5: "ν = 2.5"}, label="Matern smoothness ν",
                      on_change=lambda _: self.on_kernel_change()).bind_value(k, "nu") \
                .bind_visibility_from(k, "kind", lambda v: v == "matern").props("dense").classes("w-40")
            number_field("Polynomial degree", bind=(k, "degree"), min=1, max=10, step=1, format="%d", integer=True,
                         on_commit=lambda _: self.on_kernel_change()) \
                .bind_visibility_from(k, "kind", lambda v: v == "polynomial").props("dense").classes("w-32")
            space_sel = ui.select({"log10": "log10 (GP+ default)", "linear": "linear (GPyTorch style)"},
                                  label="Hyperparameters stored in", on_change=lambda _: self.on_kernel_change())
            space_sel \
                .bind_value(k, "space").props("dense").classes("w-full") \
                .tooltip("log10: GP+ learns log10 values and uses 10^value. linear: it learns the values themselves, "
                         "as GPyTorch does. Start values and bounds follow the choice."
                         + ("" if caps.spaces_available() else f" Linear: {caps.NEWER_GP}."))
            if not caps.spaces_available() and k.space == "log10":
                space_sel.set_visibility(False)  # this GP+ stores everything as log10
            H.more_options_line()
        self.kernel_simple_box = simple
        simple.set_visibility(not k.custom)
        self.kernel_step_equation()
        with ui.row().classes("items-center gap-4"):
            self.ard_switch = ui.switch("One lengthscale per input (ARD)", on_change=lambda _: self.on_kernel_change()).bind_value(k, "ard")
            self.ard_switch.set_visibility(not k.custom)
            self.scale_switch = ui.switch("Learn an output scale (σ²)", on_change=lambda _: self.on_kernel_change()) \
                .bind_value(k, "output_scale")
            self.scale_switch.set_visibility(not k.custom)
        self.zdim_input = number_field("Latent size for categorical / source (z_dim)", bind=(k, "z_dim"),
                                       min=1, max=5, step=1, format="%d", integer=True,
                                       on_commit=lambda _: self.on_kernel_change()) \
            .props("dense").classes("w-full")
        self.zdim_input.set_visibility(self.s.spec.uses_mvmf)

    def build_model_step(self) -> None:
        k = self.s.spec.kernel
        ui.select(with_default(MEANS, KernelSpec.mean), label="Mean function", on_change=lambda _: self.on_kernel_change()) \
            .bind_value(k, "mean").classes("w-full").props("dense " + DEFAULT_PROPS)
        ui.select(with_default(LIKELIHOODS, KernelSpec.likelihood), label="Likelihood", on_change=lambda _: self.on_kernel_change()) \
            .bind_value(k, "likelihood").classes("w-full").props("dense " + DEFAULT_PROPS)
        ui.label("The Model structure view shows the GP+ model these choices build.").classes("text-xs text-grey-7")

    @ui.refreshable
    def kernel_step_equation(self) -> None:
        """The kernel written out, plus the way into the composer (Covariance tab)."""
        spec = self.s.spec
        with ui.row().classes("w-full items-center gap-2"):
            if spec.kernel.custom:
                from .kernel_expr import plain

                ui.label(f"Composed kernel: {plain(spec.kernel.tokens())}").classes("text-sm font-medium")
            ui.button("Compose a kernel" if not spec.kernel.custom else "Edit in the composer", icon="functions",
                      on_click=self.open_composer).props("flat dense no-caps")
        if spec.continuous:
            content, err = equation_html(spec, full=False)
            if err:
                ui.label(err).classes("text-xs text-negative")
            else:
                ui.html(content, sanitize=False).classes("kc-eq w-full overflow-x-auto text-sm")
        unsafe = [p for p in spec.problems() if "cannot train" in p]
        if unsafe:
            ui.label(unsafe[0] + " The Covariance tab still previews it.").classes("text-xs text-negative")

    def open_composer(self) -> None:
        self.show_view("cov")

    def on_kernel_change(self) -> None:
        self.cov_kernel = None
        self.touch()

    # ---- 5. run / export
    # ---- 2. GP setup: initializations, priors and constraints
    def build_hyper_step(self) -> None:
        ui.markdown("Each restart starts from a draw of GP+'s **default initializer**, spread with a Sobol "
                    "sequence. Change where the restarts start, add **priors** (with a loss that includes "
                    "them, such as MAP: pick it under Loss below), and set the **constraints** (bounds) each hyperparameter is kept in. Values are "
                    "GP+'s log10 numbers; the **Inits, priors & constraints** view plots them.") \
            .classes("text-sm")
        self.hyper_editor()

    def _missing_defaults_notice(self) -> None:
        """Warn about hyperparameters GP+ has no start values or bounds for (e.g. from a new kernel)."""
        try:
            from . import adapter

            if self.s.spec.problems(preview=True):
                return
            missing = adapter.missing_defaults(self.s.spec, hyper.gpplus_configs(self.s.spec.hyper))
        except Exception:  # noqa: BLE001  (no torch / older GP+ / kernel cannot be built yet)
            return
        if not missing:
            return
        with ui.card().classes("w-full p-2 bg-red-1"):
            ui.label("No defaults for some hyperparameters").classes("text-subtitle2 text-red-9")
            for m in missing:
                ui.label(f"{m['name']} (role '{m['role']}', {m['space']} space): GP+ has no start values"
                         + ("" if m["has_constraint"] else " and no bounds") + " for it.").classes("text-xs")
            ui.label("Add start values and bounds for these before training: in Python with "
                     "gpplus.config.register_parameter_default(role, bounds=(lo, hi), init={...}), or as "
                     "parameter_configs. Until then GP+ falls back to a small random start.").classes("text-xs")

    @ui.refreshable
    def hyper_editor(self) -> None:
        hy = self.s.spec.hyper
        self._hyper_kinds = hyper.relevant_kinds(self.s.spec)
        self._hyper_lik = self.s.spec.kernel.likelihood
        presets = hyper.load_presets()
        with ui.row().classes("w-full items-center gap-1"):
            options = {"": "GP+ defaults"} | {k: k for k in presets}
            ui.select(options, value=None, label="Load a saved set",
                      on_change=lambda e: self.load_hyper_preset(e.value, presets)) \
                .props("dense clearable").classes("w-48")
            ui.button("Save as…", icon="save", on_click=self.save_hyper_dialog).props("flat dense no-caps") \
                .tooltip(f"Save these initializations, priors and constraints under a name, for any project "
                         f"({hyper.PRESETS_PATH})")
            if presets:
                with ui.button(icon="delete").props("flat dense round size=sm").tooltip("Delete a saved set"):
                    with ui.menu():
                        for name in presets:
                            ui.menu_item(name, on_click=lambda name=name: self.delete_hyper_preset(name))
        self._missing_defaults_notice()
        self._hyper_priors_on = self.s.spec.uses_priors
        self._hyper_loss_picker()
        changed = [k for k in self._hyper_kinds if k in hy.init or k in hy.priors or k in hy.constraints]
        ui.label(f"{len(changed)} of {len(self._hyper_kinds)} changed from GP+'s defaults" if changed
                 else "All GP+ defaults (no priors, GP+'s constraints)").classes("text-xs text-grey-7")
        for kind in self._hyper_kinds:
            self._hyper_card(kind)
        unused = [k for k in list(hy.init) + list(hy.priors) + list(hy.constraints) if k not in self._hyper_kinds]
        if unused:
            ui.label("Also set, for kinds this model does not have: "
                     + ", ".join(sorted({hyper.KINDS[k]["short"] for k in unused if k in hyper.KINDS})))\
                .classes("text-xs text-grey-6")

    def _hyper_loss_picker(self) -> None:
        """The training loss (the same setting as Trainer setup > Loss): priors only count, and are only set and
        plotted here, with a loss that includes them (every loss but MLE)."""
        t, hy = self.s.spec.train, self.s.spec.hyper
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            ui.select(dict(OBJECTIVES), value=t.objective, label="Loss (also in Trainer setup > Loss)",
                      on_change=lambda e: self.set_objective(e.value)) \
                .props("dense options-dense").classes("grow text-sm") \
                .tooltip("Priors are part of the loss: MAP, LOO-CV and the kernel flow losses add their log density; "
                         "MLE leaves them out. The prior settings below, and the red prior curves in the plots, "
                         "show only with such a loss.")
        if not self.s.spec.uses_priors:
            n = len(hy.priors)
            ui.label("Priors: off, MLE leaves them out of the loss. Pick MAP (or another loss with priors) above to "
                     "set them here and see them in the plots."
                     + (f" {n} prior(s) set before are kept for when you switch back." if n else "")) \
                .classes("text-xs text-grey-7")

    def _hyper_card(self, kind: str) -> None:
        hy, info = self.s.spec.hyper, hyper.KINDS[kind]
        cfg, prior = hyper.init_for(hy, kind), hyper.prior_for(hy, kind)
        changed = kind in hy.init or kind in hy.priors or kind in hy.constraints
        with ui.card().props("flat bordered").classes("w-full p-2 gap-1"):
            with ui.row().classes("w-full items-center gap-1"):
                ui.label(info["label"]).classes("text-sm font-medium")
                ui.icon("help_outline", size="xs").classes("text-grey-6").tooltip(info["help"])
                ui.space()
                if changed:
                    ui.button("GP+ default", icon="restart_alt", on_click=lambda: self.reset_hyper(kind)) \
                        .props("flat dense no-caps size=sm")
            methods = hyper.MATRIX_METHODS if kind == "projection_matrix" else hyper.SCALAR_METHODS
            default = hyper.gpplus_defaults()[kind]
            with ui.row().classes("w-full items-end gap-2 no-wrap"):
                ui.select({m: hyper.INIT_METHODS[m][0] + (DEFAULT_HTML if m == default["method"] else "")
                           for m in methods}, value=cfg["method"], label="Start from",
                          on_change=lambda e: self.set_init_method(kind, e.value)) \
                    .props("dense " + DEFAULT_PROPS).classes("w-36")
                for pname, plabel, _ in hyper.INIT_METHODS[cfg["method"]][1]:
                    number_field(plabel, value=cfg.get(pname), step=0.1, format="%.4g",
                                 on_commit=lambda v, pname=pname: self.set_init_param(kind, pname, v)) \
                        .props("dense").classes("w-20") \
                        .tooltip(f"GP+ default: {default.get(pname, '—')}" if default["method"] == cfg["method"]
                                 else "")
            if info["prior"] and self.s.spec.uses_priors:
                kinds = hyper.prior_kinds_for(kind)
                with ui.row().classes("w-full items-end gap-2 no-wrap"):
                    ui.select({k: hyper.PRIORS[k][0] + (DEFAULT_HTML if k == "none" else "") for k in kinds},
                              value=prior.get("kind", "none"), label="Prior",
                              on_change=lambda e: self.set_prior_kind(kind, e.value)) \
                        .props("dense " + DEFAULT_PROPS).classes("w-36")
                    for pname, plabel, _ in hyper.PRIORS[prior.get("kind", "none")][1]:
                        number_field(plabel, value=prior.get(pname), step=0.1, format="%.4g",
                                     on_commit=lambda v, pname=pname: self.set_prior_param(kind, pname, v)) \
                            .props("dense").classes("w-20")
            if kind in hyper.CONSTRAINED_KINDS:
                self._constraint_row(kind)

    def _constraint_row(self, kind: str) -> None:
        """Type and bounds of one kind's constraint, with GP+'s default marked and a reset."""
        lik = self.s.spec.kernel.likelihood
        hy = self.s.spec.hyper
        cons, default = hyper.constraint_for(hy, kind, lik), hyper.default_constraint(kind, lik)
        on_var = hyper.variance_scale(kind, lik)
        labels = {t: v[0] for t, v in hyper.CONSTRAINT_TYPES.items()}
        if on_var:
            labels["none"] = "Positive"
        with ui.row().classes("w-full items-end gap-2 no-wrap"):
            ui.select({t: html.escape(l) + (DEFAULT_HTML if t == default["type"] else "") for t, l in labels.items()},
                      value=cons["type"], label="Constraint",
                      on_change=lambda e: self.set_constraint_type(kind, e.value)) \
                .props("dense " + DEFAULT_PROPS).classes("w-36") \
                .tooltip("Bounds the hyperparameter is kept in while training (log10 scale; the mean constant "
                         "as is). " + ("GPyTorch's Gaussian likelihood bounds the noise variance itself: these "
                                       "log10 bounds become bounds on 10^value." if on_var else
                                       "Inside the bounds the value is used as is; GP+'s SoftClamp squeezes it "
                                       "smoothly onto a bound within the soft margin."))
            fields = list(hyper.CONSTRAINT_TYPES[cons["type"]][1])
            if cons["type"] != "none" and not on_var:
                fields.append("margin")
            for f in fields:
                tip = f"GP+ default: {default[f]:g}" if f in default and default["type"] == cons["type"] else ""
                number_field(hyper.CONSTRAINT_FIELDS[f], value=cons.get(f), step=0.1 if f != "margin" else 0.01,
                             format="%.4g", on_commit=lambda v, f=f: self.set_constraint_param(kind, f, v)) \
                    .props("dense").classes("w-20").tooltip(tip)
            if kind in hy.constraints:
                ui.button(icon="restart_alt", on_click=lambda: self.reset_constraint(kind)) \
                    .props("flat dense round size=sm") \
                    .tooltip(f"Back to the default constraint ({hyper.constraint_text(default)})")
            else:
                ui.badge("default", color="grey-5").props("outline").classes("self-center") \
                    .tooltip("GP+'s own constraint for this hyperparameter" if kind != "constant"
                             else "GPyTorch's ConstantMean has no constraint")
        for msg in hyper.constraint_problems(kind, cons, lik):
            ui.label(msg).classes("text-xs text-negative")
        for msg in hyper.constraint_warnings(hy, kind, lik):
            ui.label(msg).classes("text-xs text-orange-9")

    def on_hyper_change(self, redraw: bool = False) -> None:
        self.hyper_starts = None
        if redraw:
            self.hyper_editor.refresh()
        self.touch()
        self.hyper_view.refresh()

    def set_init_method(self, kind: str, method: str) -> None:
        hyper.set_init(self.s.spec.hyper, kind, hyper.init_with_method(kind, method,
                                                                         hyper.init_for(self.s.spec.hyper, kind)))
        self.on_hyper_change(redraw=True)

    def set_init_param(self, kind: str, pname: str, value) -> None:
        cfg = hyper.init_for(self.s.spec.hyper, kind)
        cfg[pname] = float(value)
        hyper.set_init(self.s.spec.hyper, kind, cfg)
        self.on_hyper_change()

    def set_prior_kind(self, kind: str, prior_kind: str) -> None:
        hyper.set_prior(self.s.spec.hyper, kind, hyper.prior_with_kind(kind, prior_kind or "none"))
        if prior_kind and prior_kind != "none" and self.s.spec.train.objective == "mle":
            self.s.spec.train.objective = "map"  # a prior only counts in MAP (or LOO): say so instead of ignoring it
            ui.notify("Loss switched to MAP so the prior counts (Trainer setup > Loss; MLE leaves priors out).",
                      type="info", multi_line=True)
        self.on_hyper_change(redraw=True)
        self.loss_panel.refresh()

    def set_prior_param(self, kind: str, pname: str, value) -> None:
        p = hyper.prior_for(self.s.spec.hyper, kind)
        p[pname] = float(value)
        hyper.set_prior(self.s.spec.hyper, kind, p)
        self.on_hyper_change()
        self.loss_panel.refresh()

    def reset_hyper(self, kind: str) -> None:
        self.s.spec.hyper.init.pop(kind, None)
        self.s.spec.hyper.priors.pop(kind, None)
        self.s.spec.hyper.constraints.pop(kind, None)
        self.on_hyper_change(redraw=True)

    def set_constraint_type(self, kind: str, ctype: str) -> None:
        lik = self.s.spec.kernel.likelihood
        hy = self.s.spec.hyper
        hyper.set_constraint(hy, kind, hyper.constraint_with_type(kind, ctype or "none",
                                                                  hyper.constraint_for(hy, kind, lik), lik), lik)
        self.on_hyper_change(redraw=True)

    def set_constraint_param(self, kind: str, field: str, value) -> None:
        lik = self.s.spec.kernel.likelihood
        cons = hyper.constraint_for(self.s.spec.hyper, kind, lik)
        if value is None:
            return
        cons[field] = float(value)
        hyper.set_constraint(self.s.spec.hyper, kind, cons, lik)
        self.on_hyper_change(redraw=True)  # redraw: the badge, reset button and warnings follow the value

    def reset_constraint(self, kind: str) -> None:
        self.s.spec.hyper.constraints.pop(kind, None)
        self.on_hyper_change(redraw=True)

    def load_hyper_preset(self, name, presets: dict) -> None:
        if name is None:
            return
        hyper.apply_preset(self.s.spec.hyper, presets.get(name) if name else None)
        self.log(f"Initializations, priors and constraints: loaded {name or 'GP+ defaults'}")
        self.on_hyper_change(redraw=True)

    def save_hyper_dialog(self) -> None:
        with ui.dialog() as dialog, ui.card().classes("min-w-[22rem]"):
            ui.label("Save initializations, priors and constraints").classes("text-base font-medium")
            name = ui.input("Name", value=self.s.spec.name).props("dense autofocus").classes("w-full")
            ui.label("Saved sets can be loaded in any project. The project file keeps its own copy too.") \
                .classes("text-xs text-grey-7")

            def save() -> None:
                if not (name.value or "").strip():
                    return
                try:
                    hyper.save_preset(name.value.strip(), self.s.spec.hyper)
                    ui.notify(f"Saved '{name.value.strip()}'", type="positive")
                    dialog.close()
                    self.hyper_editor.refresh()
                except OSError as exc:
                    self.fail("Could not save the set", exc)

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Save", icon="save", on_click=save)
        dialog.open()

    def delete_hyper_preset(self, name: str) -> None:
        hyper.delete_preset(name)
        ui.notify(f"Deleted '{name}'")
        self.hyper_editor.refresh()

    # ---- 3. trainer setup: optimizer
    def _train_field(self, label: str, attr: str, tip: str, *, integer: bool = False, fmt: str = "%g",
                     lo: Optional[float] = 0, hi: Optional[float] = None, step: float = 1, width: str = "w-36"):
        t = self.s.spec.train
        default = getattr(TrainSpec, attr)
        f = number_field(label, bind=(t, attr), min=lo, max=hi, step=step, format=fmt, integer=integer,
                         on_commit=lambda _: self.touch()).props("dense").classes(width)
        f.tooltip(f"{tip} GP+ default: {default:g}.")
        return f

    def build_optimizer_step(self) -> None:
        t = self.s.spec.train
        ui.select(with_default(OPTIMIZERS, TrainSpec.optimizer), label="Optimizer", on_change=lambda _: self.touch()).bind_value(t, "optimizer") \
            .classes("w-full").props("dense " + DEFAULT_PROPS)
        with ui.row().classes("gap-3"):
            number_field("Restarts (num_inits)", bind=(t, "num_inits"), min=1, max=256, step=1, format="%d",
                         integer=True, on_commit=lambda _: (self.touch(), self.workers_box.refresh())) \
                .props("dense").classes("w-36") \
                .tooltip("Each restart starts from a different point of the initializer (GP setup, Inits and "
                         "priors); the one with the lowest loss is kept.")
            number_field("Train seed", bind=(t, "seed"), min=0, step=1, format="%d", integer=True,
                         on_commit=lambda _: self.touch()).props("dense").classes("w-28")
        self._starts_and_averaging(t)
        with ui.column().classes("w-full gap-1").bind_visibility_from(t, "optimizer", lambda v: v == "lbfgs"):
            ui.label("L-BFGS (scipy L-BFGS-B, one call per restart)").classes("text-sm font-medium mt-2")
            ui.label("A restart ends at whichever comes first: the iteration or evaluation limit, a small "
                     "gradient, or a small change in the loss.").classes("text-xs text-grey-7")
            with ui.row().classes("gap-3"):
                self._train_field("Max iterations", "lbfgs_max_iter", "Most L-BFGS iterations per restart.",
                                  integer=True, lo=1, step=100, fmt="%d")
                self._train_field("Max evaluations", "lbfgs_max_eval",
                                  "Most loss and gradient evaluations per restart (line searches use several "
                                  "per iteration).", integer=True, lo=1, step=100, fmt="%d")
            with ui.row().classes("gap-3"):
                self._train_field("Gradient tolerance", "lbfgs_tolerance_grad",
                                  "Stop when every entry of the (projected) gradient is below this (scipy pgtol).",
                                  fmt="%.1e", step=1e-6)
                self._train_field("Loss change tolerance", "lbfgs_tolerance_change",
                                  "Stop when the relative change of the loss between iterations is below this "
                                  "(scipy factr x machine epsilon).", fmt="%.1e", step=1e-9)
            self._train_field("History size", "lbfgs_history_size",
                              "How many past steps L-BFGS keeps to estimate the curvature.",
                              integer=True, lo=1, step=1, fmt="%d")
        with ui.column().classes("w-full gap-1").bind_visibility_from(t, "optimizer", lambda v: v == "adam"):
            ui.label("Adam (torch.optim.Adam)").classes("text-sm font-medium mt-2")
            with ui.row().classes("gap-3"):
                self._train_field("Max epochs", "num_epochs", "Most Adam steps per restart.", integer=True, lo=1,
                                  step=100, fmt="%d")
                self._train_field("Learning rate", "learning_rate", "Step size. The GUI starts at 0.01; torch's "
                                  "own default is 0.001.", lo=1e-6, step=0.001, fmt="%.4g")
            with ui.row().classes("gap-3"):
                self._train_field("β1", "adam_beta1", "Decay of the running mean of the gradient.", hi=0.9999,
                                  step=0.01, fmt="%.3f", width="w-24")
                self._train_field("β2", "adam_beta2", "Decay of the running mean of the squared gradient.",
                                  hi=0.999999, step=0.001, fmt="%.4f", width="w-24")
                self._train_field("Weight decay", "adam_weight_decay", "L2 penalty on the raw parameters.",
                                  step=1e-4, fmt="%g", width="w-28")
            ui.switch("AMSGrad", on_change=lambda _: self.touch()).bind_value(t, "adam_amsgrad").props("dense") \
                .tooltip("Use the AMSGrad variant of Adam. GP+ default: off.")
            ui.label("Early stopping (checked after every epoch)").classes("text-sm font-medium mt-2")
            with ui.row().classes("gap-3"):
                self._train_field("Patience", "patience", "Stop after this many epochs without a new best loss "
                                  "(0: never).", integer=True, step=5, fmt="%d", width="w-28")
                self._train_field("Min loss change", "min_loss_change", "Stop when the loss changes less than this "
                                  "between two epochs (0: never).", fmt="%.1e", step=1e-7)
                self._train_field("Min epochs", "min_epochs", "The two conditions wait this many epochs.",
                                  integer=True, step=10, fmt="%d", width="w-28")
        with ui.expansion("More", icon="tune").props("dense").classes("w-full text-sm"):
            self._train_field("Cholesky jitter", "cholesky_jitter", "Added to the kernel diagonal while training "
                              "so the Cholesky factorization stays stable.", fmt="%.1e", step=1e-6)
        self.build_hardware_settings()
        ui.button("Reset to GP+ defaults", icon="restart_alt", on_click=self.reset_trainer) \
            .props("flat dense no-caps").tooltip("Every optimizer and stopping setting above (not the restarts, seed or hardware)")

    # ---- 3. trainer setup: loss
    def _starts_and_averaging(self, t) -> None:
        """Where the restarts start, and averaging them for the prediction (newer GP+; greyed out otherwise)."""
        nw, ens = caps.has("narrow_wide"), caps.has("ensemble")
        if not (nw or ens or t.starts != "default" or t.average_restarts):
            H.more_options_line()  # this GP+ has neither: the options are not shown
            return
        ui.label("Restart starts and averaging").classes("text-sm font-medium mt-2")
        starts = ui.select({"default": "GP+ default starts", "narrow_wide": "Narrow / wide (half each)"},
                           label="Where the restarts start", on_change=lambda _: self.touch()) \
            .bind_value(t, "starts").props("dense").classes("w-full") \
            .tooltip("Narrow / wide: the first half of the restarts start in the middle of each hyperparameter's "
                     "bounds, the rest from wide distributions (GP+'s NarrowWideParameterInitializer)."
                     + ("" if nw else f" {caps.NEWER_TRAINER}."))
        if not nw and t.starts == "default":
            starts.set_visibility(False)
        avg = ui.switch("Average the restarts for the prediction", value=t.average_restarts,
                        on_change=lambda e: (setattr(t, "average_restarts", bool(e.value)), self.touch())) \
            .props("dense").classes("text-sm") \
            .tooltip("GP+'s GPEnsemble: the test prediction mixes the restarts' fits, weighted by "
                     "exp(power x (log posterior - best)), using fits within the cutoff. The Training view still "
                     "shows each restart and the selected one; the averaged scores are in the console and the "
                     "study results." + ("" if ens else f" {caps.NEWER_TRAINER}."))
        if not ens and not t.average_restarts:
            avg.set_visibility(False)
        with ui.row().classes("gap-3").bind_visibility_from(t, "average_restarts"):
            number_field("Power", bind=(t, "average_power"), min=0.01, max=1, step=0.05, format="%.2f",
                         on_commit=lambda _: self.touch()).props("dense").classes("w-24") \
                .tooltip("1 = plain evidence weights (the best fit takes almost all the weight); 0.2 is flatter.")
            number_field("Cutoff (log units)", bind=(t, "average_cutoff"), min=0.5, max=100, step=1, format="%g",
                         on_commit=lambda _: self.touch()).props("dense").classes("w-32") \
                .tooltip("Only fits within this many log units of the best fit's log posterior take part.")

    def build_loss_step(self) -> None:
        """Trainer setup > Loss: the objective the restarts minimize, and (MAP) the prior of each hyperparameter."""
        ui.markdown("What training minimizes. Each restart minimizes **minus** the objective, divided by the "
                    "number of training points.").classes("text-sm")
        self.loss_panel()

    @ui.refreshable
    def loss_panel(self) -> None:
        t, hy = self.s.spec.train, self.s.spec.hyper
        ui.radio({k: v for k, v in OBJECTIVES.items()}, value=t.objective,
                 on_change=lambda e: self.set_objective(e.value)).props("dense").classes("text-sm")
        with ui.row().classes("items-center gap-1 pl-1"):
            ui.icon("block", size="16px", color="grey-5")
            ui.label("KL divergence").classes("text-sm text-grey-5")
            ui.icon("help_outline", size="16px", color="grey-6").tooltip(LOSS_HELP["kl"])
        with ui.row().classes("items-start no-wrap gap-1 mt-1"):
            ui.icon("functions", size="18px", color="teal-8")
            ui.label(LOSS_HELP[t.objective]).classes("text-xs text-grey-8")
        n_priors = len(hy.priors)
        if t.objective == "mle" and n_priors:
            with ui.row().classes("items-start no-wrap gap-1"):
                ui.icon("warning", size="16px", color="amber-9")
                ui.label(f"{n_priors} prior(s) are set but MLE leaves them out of the loss. Pick MAP (or LOO) to use "
                         "them.").classes("text-xs text-amber-10")
        if t.objective == "mle":
            self._kernel_flow_settings()
            return
        if not n_priors:
            ui.label(("No priors yet, so MAP is the same as MLE. " if t.objective == "map" else "")
                     + "Pick a prior for any hyperparameter below.").classes("text-xs text-grey-7")
        ui.label("Priors").classes("text-sm font-medium mt-2")
        ui.label("The same settings as GP setup > Inits, priors & constraints (which also plots them against the "
                 "restarts' starting points). Curves are on GP+'s log10 axis.").classes("text-xs text-grey-7")
        kinds = [k for k in hyper.relevant_kinds(self.s.spec) if hyper.KINDS.get(k, {}).get("prior")]
        for kind in kinds:
            self._loss_prior_row(kind)
        self._kernel_flow_settings()
        ui.button("Data-informed priors (coming soon)", icon="insights").props("flat dense no-caps disable") \
            .classes("mt-1").tooltip("Planned: noise prior from the output's spread or replicate variance; "
                                     "lengthscale priors from input ranges or pairwise-distance quantiles; output "
                                     "scale from the output variance; the same numbers as starting ranges for the "
                                     "restarts. See the README's Planned section.")

    def _kernel_flow_settings(self) -> None:
        """Kernel flow ρ: the trace (a training-data metric) and the subsets the kflow losses share."""
        if not caps.KERNEL_FLOWS:
            return
        t = self.s.spec.train
        ui.label("Kernel flow ρ").classes("text-sm font-medium mt-2")
        ui.label(kflow.VARIANT_NOTE).classes("text-xs text-grey-7")
        ui.switch("Trace ρ along each restart (Training view plot, deployment view too)", value=t.kflow_metric,
                  on_change=lambda e: (setattr(t, "kflow_metric", bool(e.value)), self.touch())) \
            .props("dense").classes("text-sm") \
            .tooltip("Uses the training data only. Each point costs one Cholesky of the n x n kernel matrix plus K "
                     "half-size ones, O(n³): computed live in the script's main process while the restarts train, "
                     "and at up to 30 points per restart after training (not counted as training time). Turn off "
                     "for large n.")
        with ui.row().classes("gap-2 items-end"):
            number_field("Subsets K", bind=(t, "kflow_k"), min=1, max=100, step=1, format="%d", integer=True,
                         on_commit=lambda _: self.touch()).props("dense").classes("w-24") \
                .tooltip("ρ is averaged over K random subsets, drawn once per run (same for every restart and step).")
            number_field("Subset fraction", bind=(t, "kflow_fraction"), min=0.05, max=0.95, step=0.05,
                         format="%.2f", on_commit=lambda _: self.touch()).props("dense").classes("w-28") \
                .tooltip("Share of the training points in each subset (the paper: half).")
            number_field("Subset seed", bind=(t, "kflow_seed"), min=0, step=1, format="%d", integer=True,
                         on_commit=lambda _: self.touch()).props("dense").classes("w-24")
            if t.objective == "kflow_mle":
                number_field("λ (weight of ρ)", bind=(t, "kflow_lambda"), min=0, step=0.1, format="%.3g",
                             on_commit=lambda _: self.touch()).props("dense").classes("w-28") \
                    .tooltip("Loss = −(log marginal likelihood per point) + λ·ρ. λ = 0 is MLE (or MAP with priors).")

    def _loss_prior_row(self, kind: str) -> None:
        hy, info = self.s.spec.hyper, hyper.KINDS[kind]
        prior = hyper.prior_for(hy, kind)
        pk = prior.get("kind", "none")
        with ui.card().props("flat bordered").classes("w-full p-2 gap-1"):
            ui.label(info["label"]).classes("text-sm font-medium")
            with ui.row().classes("w-full items-end gap-2"):
                ui.select({k: hyper.PRIORS[k][0] for k in hyper.prior_kinds_for(kind)}, value=pk, label="Prior",
                          on_change=lambda e: self.set_prior_kind(kind, e.value)) \
                    .props("dense options-dense").classes("w-52").tooltip(hyper.PRIOR_HELP.get(pk, ""))
                for pname, plabel, _ in hyper.PRIORS[pk][1]:
                    number_field(plabel, value=prior.get(pname), step=0.1, format="%.4g",
                                 on_commit=lambda v, pname=pname: self.set_prior_param(kind, pname, v)) \
                        .props("dense").classes("w-20")
            if pk != "none":
                cfg = hyper.init_for(hy, kind)
                lo, hi = hyper.plot_range(kind, cfg, prior)
                xs = [lo + (hi - lo) * i / 120 for i in range(121)]
                ys = hyper.prior_density(prior, xs) or []
                ui.echart({
                    "grid": {"left": 36, "right": 8, "top": 8, "bottom": 22},
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {"type": "value", "min": round(lo, 3), "max": round(hi, 3), "axisLabel": {"fontSize": 9},
                              "name": "log10 value" if kind != "constant" else "value", "nameLocation": "middle",
                              "nameGap": 14, "nameTextStyle": {"fontSize": 9}},
                    "yAxis": {"type": "value", "axisLabel": {"fontSize": 9}},
                    "series": [{"type": "line", "showSymbol": False, "data": [[x, y] for x, y in zip(xs, ys)],
                                "lineStyle": {"color": HYPER_COLORS["prior"]},
                                "areaStyle": {"color": HYPER_COLORS["prior"], "opacity": 0.12}}],
                    "animation": False,
                }).classes("w-full h-24")

    def set_objective(self, value: str) -> None:
        if value not in OBJECTIVES or value == self.s.spec.train.objective:
            return
        self.s.spec.train.objective = value
        self.log(f"Loss: {OBJECTIVES[value]}")
        self.touch()
        self.loss_panel.refresh()

    def build_hardware_settings(self) -> None:
        """Advanced: where and how the restarts run (device, precision, parallel workers, joblib backend)."""
        t = self.s.spec.train
        with ui.expansion("Advanced: hardware and parallel restarts", icon="memory").props("dense") \
                .classes("w-full text-sm"):
            with ui.row().classes("gap-3 items-center"):
                ui.select(with_default(DEVICES, TrainSpec.device), label="Train on",
                          on_change=lambda _: self.touch()).bind_value(t, "device") \
                    .props("dense " + DEFAULT_PROPS).classes("w-40") \
                    .tooltip("GPU needs a CUDA build of torch; GP+ falls back to the CPU when none is found. "
                             "On GPUs the restarts are spread over the GPUs, one per GPU at a time.")
                ui.select(with_default(DTYPES, TrainSpec.dtype), label="Precision",
                          on_change=lambda _: self.touch()).bind_value(t, "dtype") \
                    .props("dense " + DEFAULT_PROPS).classes("w-44") \
                    .tooltip("Number type of the data and the model. float64 is GP+'s default and the safer "
                             "choice for Cholesky factorizations; float32 is faster on GPUs but less stable.")
            with ui.row().classes("gap-3 items-center"):
                ui.switch("Run restarts in parallel", on_change=lambda _: self.touch()).bind_value(t, "parallel") \
                    .props("dense").tooltip("Off: the restarts run one after another in the main process "
                                            "(simplest to debug, and each restart's time is its true cost).")
                with ui.row().classes("items-center gap-1").bind_visibility_from(t, "parallel"):
                    self.workers_box()
                ui.select(with_default(BACKENDS, TrainSpec.backend), label="Parallel backend",
                          on_change=lambda _: self.touch()).bind_value(t, "backend") \
                    .props("dense " + DEFAULT_PROPS).classes("w-72").bind_visibility_from(t, "parallel") \
                    .tooltip("loky (default): each worker is its own process, so restarts never share torch "
                             "threads or the Python lock. threading: workers are threads in one process; they "
                             "start faster but share the lock, so they suit GPUs more than CPUs.")

            def reset() -> None:
                fresh = TrainSpec()
                for name in ("device", "dtype", "parallel", "n_workers", "backend"):
                    setattr(t, name, getattr(fresh, name))
                self.touch()
                self.workers_box.refresh()

            ui.button("Reset hardware to defaults", icon="restart_alt", on_click=reset).props("flat dense no-caps") \
                .tooltip("CPU, float64, parallel with min(16, restarts, CPU cores - 2) workers, loky")

    @ui.refreshable
    def workers_box(self) -> None:
        """Workers: automatic min(16, restarts, cores - 2) until you type a number (then yours, with a hint)."""
        import os

        t = self.s.spec.train
        cores, auto = os.cpu_count() or 1, t.n_workers <= 0
        formula = workers_formula(t.num_inits)
        field = number_field("Workers" + (" (auto)" if auto else ""), value=t.workers(), min=1, max=256, step=1,
                             format="%d", integer=True, on_commit=self.set_workers).props("dense").classes("w-32")
        field.tooltip(f"Restarts running at once. Automatic: {formula} on this machine; it follows the number of "
                      "restarts until you type your own value." + ("" if auto else " You set this one."))
        if not auto:
            ui.button(icon="autorenew", on_click=lambda: self.set_workers(0)).props("flat dense round size=sm") \
                .tooltip(f"Back to automatic: {formula}")
            hints = []
            if t.n_workers > t.num_inits:
                hints.append(f"more than the {t.num_inits} restarts (GP+ runs at most one worker per restart)")
            if t.n_workers > cores:
                hints.append(f"more than the {cores} CPU threads")
            if hints:
                ui.icon("info", size="18px", color="amber-9").tooltip("Workers: " + "; ".join(hints) + ".")

    def set_workers(self, value) -> None:
        t = self.s.spec.train
        v = int(value or 0)
        t.n_workers = 0 if v <= 0 or (t.n_workers <= 0 and v == t.workers()) else v  # unchanged auto value: stay auto
        self.touch()
        self.workers_box.refresh()

    def set_recording(self, value: str) -> None:
        t = self.s.spec.train
        t.recording = value if value in RECORDINGS else "light"
        t.record = t.recording != "off"
        self.log(f"Recording: {RECORDINGS[t.recording]}")
        self.touch()

    def reset_trainer(self) -> None:
        t, keep = self.s.spec.train, ("optimizer", "num_inits", "seed", "device", "record", "record_every", "recording",
                                      "deployment_mode", "warmup", "dtype", "parallel", "n_workers", "backend", "objective",
                                      "kflow_metric", "kflow_k", "kflow_fraction", "kflow_seed", "kflow_lambda")
        fresh = TrainSpec()
        for name in fresh.__dataclass_fields__:
            if name not in keep:
                setattr(t, name, getattr(fresh, name))
        self.touch()

    # ---- 3. trainer setup: train and export
    def build_run_step(self) -> None:
        t = self.s.spec.train
        with ui.row().classes("gap-3 items-center"):
            ui.label("Recording").classes("text-sm")
            ui.toggle(RECORDINGS, value=t.recording if t.recording in RECORDINGS else "light",
                      on_change=lambda e: self.set_recording(e.value)).props("dense no-caps") \
                .tooltip("What the run file (.gprun) keeps for the Training view. Full: every kept iteration of "
                         "every restart and the test RRMSE / NIS along each restart (the 'vs iteration' plots); "
                         "logging can then take longer than the training itself. Light (default): every 5th "
                         "iteration and no test curves, for a fraction of the cost. Off: no run file. Training "
                         "time is measured without the recording either way.")
            number_field("Keep every n-th iteration", bind=(t, "record_every"), min=1, step=1, format="%d",
                         integer=True, on_commit=lambda _: self.touch()).props("dense").classes("w-44") \
                .bind_visibility_from(t, "recording", lambda v: v == "full")
        ui.switch("Deployment mode", on_change=lambda _: self.touch()).bind_value(t, "deployment_mode") \
            .props("dense").bind_visibility_from(t, "record") \
            .tooltip("Score only the selected restart (lowest training loss) on the test data, as in practice, "
                     "where the other restarts are thrown away. Their training histories are still kept, "
                     "since those never touch the test data. Off: every restart is scored on the test set "
                     "(the 'does the lowest loss give the best test score?' charts).")
        ui.switch("Warm up first (not timed)", on_change=lambda _: self.touch()).bind_value(t, "warmup") \
            .props("dense") \
            .tooltip("Fit a tiny GP before the real one and leave it out of 'Training took'. The first fit in a "
                     "script pays one-time costs (starting the restarts' worker processes, loading torch and "
                     "GPplus in each, torch's first-call setup); the real fit then reuses the warm workers, so "
                     "every run's time is comparable.")
        with ui.row().classes("w-full items-center no-wrap gap-1"):
            pdir = ui.input("Project folder", on_change=self.set_project_dir).props("dense").classes("grow")
            pdir.set_value(str(self.s.project_dir))
            ui.button(icon="folder_open", on_click=filepicker.browse_into(pdir, "folder", "folder",
                                                                          start=lambda: self.s.project_dir)) \
                .props("flat dense round").tooltip("Choose the project folder")
        ui.checkbox("Temp data").bind_value(self.s, "temp_data").props("dense").classes("text-xs") \
            .tooltip("Write the script, run files, model and any generated or uploaded data to a temporary "
                     "folder instead. After each run you choose to save them to the project folder or "
                     "discard them; whatever is left is deleted when the app closes.")
        with ui.row().classes("gap-2 mt-2"):
            self.run_button = ui.button("Run script", icon="play_arrow", color="positive", on_click=self.run_script)
            self.stop_button = ui.button("Stop", icon="stop", color="negative", on_click=self.stop_script)
            self.stop_button.disable()
        ui.label("Export").classes("text-sm font-medium mt-3")
        with ui.row().classes("gap-2"):
            ui.button("Script (.py)", icon="description", on_click=lambda: self.export("py")).props("outline dense")
            ui.button("Notebook", icon="book", on_click=lambda: self.export("ipynb")).props("outline dense")
            ui.button("Project (.gpplus.json)", icon="save", on_click=self.save_project_as).props("outline dense") \
                .tooltip("Save the project: pick a folder and a name")

    def ask_keep_temp(self) -> None:
        """After a run in temp mode: move its files to the project folder, or delete them."""
        files = self.s.temp_files()
        if not files:
            return
        with ui.dialog().props("persistent") as dialog, ui.card().classes("min-w-[28rem]"):
            ui.label("Save this run?").classes("text-base font-medium")
            ui.label(f"Temp data is on, so these files are in {self.s.temp_dir}:").classes("text-sm text-grey-8")
            with ui.column().classes("gap-0 max-h-48 overflow-auto"):
                for p in files:
                    ui.label(str(p.relative_to(self.s.temp_dir))).classes("text-xs font-mono")
            with ui.row().classes("w-full justify-end gap-2 mt-2"):
                ui.button("Discard", icon="delete", color="negative",
                          on_click=lambda: (dialog.close(), self.discard_temp())).props("flat")
                ui.button(f"Save to {self.s.project_dir.name}", icon="save", color="positive",
                          on_click=lambda: (dialog.close(), self.keep_temp()))
        dialog.open()

    def keep_temp(self) -> None:
        try:
            t = self.s.temp_dir
            moved = self.s.keep_temp()
            where = {(t / m.relative_to(self.s.project_dir)).resolve(): m for m in moved}
            if isinstance(self.run, GPRun) and self.run.path.resolve() in where:
                self.run.path = where[self.run.path.resolve()]
            for r in getattr(self.run, "runs", []):
                r.path = where.get(r.path.resolve(), r.path)
            self.fold_runs = [where.get(p.resolve(), p) for p in self.fold_runs]
            for rec in self.s.recent_runs:
                rec["paths"] = [str(where.get(Path(p).resolve(), Path(p))) for p in rec.get("paths", [])]
                rec["path"] = str(where.get(Path(rec["path"]).resolve(), Path(rec["path"])))
            self.runs_list.refresh()
            if self.s.spec.data.path:
                self.path_input.value = self.s.spec.data.path
            self.log(f"Saved {len(moved)} file(s) to {self.s.project_dir}")
            ui.notify(f"Saved {len(moved)} file(s) to {self.s.project_dir}", type="positive")
            self.training_view.refresh()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not save the run files", exc)

    def discard_temp(self) -> None:
        try:
            for r in getattr(self.run, "runs", [self.run] if self.run is not None else []):
                if self.s.in_temp(r.path):
                    r.load_all()  # keep showing it after the file is gone
            self.fold_runs = [p for p in self.fold_runs if not self.s.in_temp(p)]
            gone = self.s.discard_temp()
            self.log(f"Discarded {len(gone)} temp file(s)")
            ui.notify(f"Discarded {len(gone)} file(s)")
            self.training_view.refresh()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not delete the temp files", exc)

    def set_project_dir(self, e) -> None:
        if e.value:
            self.s.project_dir = Path(e.value).expanduser()
