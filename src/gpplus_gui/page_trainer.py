"""The builder's trainer steps: optimizer, loss, train and export.

A mixin of :class:`gpplus_gui.app.MainPage` (see page_builder.py). Moved from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class TrainerStepMixin:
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
        ui.label(kfnotes.VARIANT_NOTE).classes("text-xs text-grey-7")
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
