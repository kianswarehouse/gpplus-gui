"""The builder's GP setup step: initializations, priors and constraints.

A mixin of :class:`gpplus_gui.app.MainPage` (see page_builder.py). Moved from app.py without changes."""

from __future__ import annotations

from .pagecommon import *  # noqa: F401,F403


class HyperStepMixin:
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
