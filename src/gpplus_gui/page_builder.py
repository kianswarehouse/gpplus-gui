"""The builder's left side: steps, data, variables, preprocessing, kernel (inits: page_hyper, trainer: page_trainer).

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
        k = self.s.spec.kernel
        with ui.row().classes("items-center gap-3"):
            ui.switch("Several outputs (multi-output GP)", value=k.multitask,
                      on_change=lambda e: self.set_multitask(bool(e.value))).props("dense") \
                .tooltip("Model several output columns together (GP+'s MTGPR): the outputs share the kernel on the "
                         "inputs, and a learned matrix B says how they are correlated (K = B ⊗ Kx). Set each output "
                         "column's role to Output.")
            number_field("Output correlation rank", bind=(k, "task_rank"), min=1, max=20, step=1, format="%d",
                         integer=True, on_commit=lambda _: self.touch()).props("dense").classes("w-44") \
                .bind_visibility_from(k, "multitask") \
                .tooltip("Columns of W in B = W Wᵀ + diag(v): 1 = the outputs follow one shared latent function "
                         "(strongly tied); higher = freer, more parameters.")
        if k.multitask:
            H.in_progress("multi_output", dense=True)
        self.variables_list()

    def set_multitask(self, on: bool) -> None:
        self.s.spec.kernel.multitask = on
        if not on:  # back to one output: keep the first, the others become unused
            for name in self.s.spec.names_with_role("output")[1:]:
                self.s.spec.set_role(name, "ignore")
        self.log("Multi-output " + ("on: set the role of each output column to Output" if on else "off"))
        self.touch()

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
