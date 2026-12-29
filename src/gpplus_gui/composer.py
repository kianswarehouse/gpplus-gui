"""The kernel composer: drag kernels, σ², + - * / and ( ) into a box, and see the equation.

The box always shows the kernel the model uses. Until you edit it, that is the single kernel of
GP setup > Kernel (by default GP+'s σ² × RBF). Editing the box switches the model to the composed kernel
(``spec.kernel.custom``); "Back to the picked kernel" switches back. After every edit it calls
``on_change``, and the page rebuilds the kernel, so the covariance heatmap follows the box.

Equations are LaTeX placeholders (``kernel_expr.tex_to_html``) typeset in the browser by the
KaTeX copy bundled in ``static/katex``, so they work offline and need no extra install.
"""

from __future__ import annotations

import copy
import html
from pathlib import Path
from typing import Callable, Optional

from nicegui import app, ui

from . import capabilities as caps
from . import help as H
from . import kernel_expr as E
from .numfield import number_field
from .spec import ModelSpec

STATIC = "/gpplus_static"
app.add_static_files(STATIC, str(Path(__file__).parent / "static"))

KATEX_HEAD = f"""
<link rel="stylesheet" href="{STATIC}/katex/katex.min.css">
<script src="{STATIC}/katex/katex.min.js"></script>
<script>
function gpRenderTex() {{
  if (!window.katex) return;
  document.querySelectorAll('span.gp-tex:not([data-done])').forEach(e => {{
    e.setAttribute('data-done', '1');
    try {{ katex.render(e.dataset.tex, e, {{throwOnError: false}}); }} catch (err) {{}}
  }});
}}
new MutationObserver(() => gpRenderTex()).observe(document.documentElement, {{childList: true, subtree: true}});
window.addEventListener('load', gpRenderTex);
</script>
"""

CSS = """
<style>
.kc-chip{cursor:grab;user-select:none;border-radius:8px;padding:3px 10px;font-size:13px;line-height:20px;
  border:1px solid transparent;display:inline-flex;align-items:center;gap:4px}
.kc-chip:active{cursor:grabbing}
.kc-kernel{background:#e8eefc;border-color:#9fb4ee;color:#1d3a8a}
.kc-off{opacity:.4;cursor:not-allowed;border-style:dashed}
.kc-scale{background:#e6f4ea;border-color:#81c995;color:#0d652d;font-weight:600}
.kc-op{background:#fff4e0;border-color:#f0c27a;color:#8a5200;font-weight:600;min-width:28px;justify-content:center}
.kc-paren{background:#eeeeee;border-color:#bdbdbd;color:#424242;font-weight:600;min-width:22px;justify-content:center}
.kc-bad{border-color:#e53935 !important;box-shadow:0 0 0 2px #ffcdd2}
.kc-hint{box-shadow:-3px 0 0 0 #1976d2}
.kc-box{border:2px dashed #b0bec5;border-radius:10px;min-height:52px;padding:8px;background:#fafcff}
.kc-box.kc-over{border-color:#1976d2;background:#f0f6ff}
.kc-end{flex-grow:1;min-width:40px;min-height:30px}
.kc-trash{border:1px dashed #ef9a9a;border-radius:8px;padding:3px 10px;color:#c62828;font-size:12px}
.kc-group{font-size:11px;color:#757575;margin-right:2px}
.kc-x{display:none !important}
.kc-chip:hover .kc-x{display:inline-flex !important}
.kc-eq > div{margin:3px 0}
.kc-eq .katex{font-size:1.08em}
.kc-eq .kc-def .katex{font-size:0.98em}
</style>
"""
ENTER = "(e) => e.currentTarget.classList.add('{cls}')"
LEAVE = "(e) => e.currentTarget.classList.remove('{cls}')"
HINT = ("Drag pieces into the box, or click one to add it at the end. σ² is a learnable output scale: put it in "
        "front of each kernel term, as in σ² × RBF + σ² × Periodic. Click a kernel in the box to choose its inputs.")


def head_html() -> str:
    return KATEX_HEAD + CSS


def equation_html(spec: ModelSpec, full: bool = True) -> tuple[str, Optional[str]]:
    """(HTML with the kernel equation, error message or None)."""
    k = spec.kernel
    try:
        eq = E.equation(k.tokens(), spec.continuous, categorical=bool(spec.categorical), source=bool(spec.sources),
                        z_dim=int(k.z_dim), mean=k.mean, likelihood=k.likelihood)
    except E.ExprError as exc:
        return "", str(exc)
    parts = [f"<div>{E.tex_to_html(eq.main)}</div>"]
    if full:
        grey = '<div style="font-size:12px;color:#666;margin-top:8px">{}</div>'
        parts.append(grey.format("where"))
        parts += [f'<div class="kc-def">{E.tex_to_html(d)}</div>' for d in eq.definitions]
        parts.append(grey.format("and the model is"))
        parts.append(f'<div class="kc-def">{E.tex_to_html(eq.model)}</div>')
        parts.append(grey.format(html.escape(" ".join(eq.notes))))
    return "".join(parts), None


class KernelComposer:
    def __init__(self, spec_getter: Callable[[], ModelSpec], on_change: Callable[[], None]):
        self.spec_of = spec_getter
        self.on_change = on_change
        self.drag: Optional[tuple[str, object]] = None  # ("new", token) or ("move", index)
        self._inputs_seen: tuple = ()
        self.status = None
        self.eq_view = None

    @property
    def k(self):
        return self.spec_of().kernel

    # ------------------------------------------------------------------ layout
    def build(self) -> None:
        ui.add_head_html(head_html())
        with ui.expansion("Kernel composer", icon="functions", value=True).classes("w-full") \
                .props("dense header-class='text-subtitle2'"):
            self.body()

    @ui.refreshable
    def body(self) -> None:
        spec = self.spec_of()
        self._inputs_seen = tuple(spec.continuous)
        k = self.k
        ui.label(HINT).classes("text-xs text-grey-8")
        with ui.row().classes("items-center gap-2 mt-1"):
            ui.label("Kernels").classes("kc-group")
            for kind, meta in E.LEAF_KINDS.items():
                if not caps.kernel_available(kind):  # the installed GP+ has no such kernel: not offered
                    continue
                self.palette_chip(meta["short"], E.leaf(kind, ard=k.ard, power=k.power, nu=k.nu, space=k.space,
                                                         degree=k.degree),
                                  "kc-kernel", meta["label"])
            ui.separator().props("vertical")
            ui.label("Output scale").classes("kc-group")
            self.palette_chip("σ²", E.SCALE, "kc-scale", "Learnable output scale σ² = 10^s. Multiply a kernel by it.")
            ui.separator().props("vertical")
            ui.label("Operators").classes("kc-group")
            for o in E.OPS:
                self.palette_chip(E.OP_SYMBOL[o], E.op(o), "kc-op", E.OPS[o])
            ui.separator().props("vertical")
            ui.label("Brackets").classes("kc-group")
            self.palette_chip("(", E.LP, "kc-paren", "open bracket")
            self.palette_chip(")", E.RP, "kc-paren", "close bracket")
            ui.space()
            H.more_options_line()
            trash = ui.element("div").classes("kc-trash").props("title='Drag a piece of the box here to remove it'")
            with trash:
                ui.icon("delete", size="16px")
                ui.label("drop to remove").classes("inline")
            trash.on("dragover.prevent", lambda: None)
            trash.on("drop", self.drop_trash)
        self.box()
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            self.status = ui.row().classes("items-center gap-1 no-wrap grow")
            ui.select(list(E.PRESETS), label="Examples", on_change=lambda e: self.load_preset(e.value)) \
                .props("dense outlined").classes("w-64 shrink-0")
            if k.custom:
                ui.button("Back to the picked kernel", icon="undo", on_click=lambda: self.set_custom(False)) \
                    .props("flat dense no-caps").classes("shrink-0")
            ui.button("Clear", icon="backspace", on_click=self.clear).props("flat dense no-caps").classes("shrink-0")
        self.refresh_equation()

    def equation_panel(self) -> None:
        """The equation, built apart from the box so the page can place it next to the heatmap."""
        ui.label("The kernel, written out").classes("text-subtitle2")
        self.eq_view = ui.html("", sanitize=False).classes("kc-eq w-full overflow-x-auto")
        self.refresh_equation()

    def palette_chip(self, text: str, token: dict, cls: str, tip: str) -> None:
        chip = ui.element("div").classes(f"kc-chip {cls}").props("draggable=true")
        with chip:
            ui.label(text)
        chip.tooltip(tip)
        chip.on("dragstart", lambda t=token: self.start(("new", t)))
        chip.on("click", lambda t=token: self.insert(copy.deepcopy(t), None))

    @ui.refreshable
    def box(self) -> None:
        tokens = self.k.tokens()
        bad = self.bad_pos(tokens)
        box = ui.row().classes("kc-box w-full items-center gap-1 mt-2")
        box.on("dragover.prevent", lambda: None)
        box.on("dragenter", js_handler=ENTER.format(cls="kc-over"))
        box.on("dragleave", js_handler=LEAVE.format(cls="kc-over"))
        box.on("drop", lambda: self.drop(None))
        n = 0
        with box:
            for i, t in enumerate(tokens):
                if t["t"] == "k":
                    n += 1
                    self.box_kernel(i, t, n, bad == i)
                    continue
                if t["t"] == "s":
                    cls, text = "kc-scale", "σ²"
                elif t["t"] == "op":
                    cls, text = "kc-op", E.OP_SYMBOL[t["v"]]
                else:
                    cls, text = "kc-paren", t["t"]
                chip = ui.element("div").classes(f"kc-chip {cls}" + (" kc-bad" if bad == i else "")) \
                    .props("draggable=true")
                with chip:
                    ui.label(text)
                    ui.icon("close", size="12px").classes("kc-x cursor-pointer opacity-50") \
                        .on("click.stop", lambda i=i: self.remove(i))
                self.make_target(chip, i)
            if not tokens:
                ui.label("Empty: drag a kernel here").classes("text-grey-6 text-sm")
            end = ui.element("div").classes("kc-end")
            end.on("dragover.prevent", lambda: None)

    @staticmethod
    def _chip_where(t: dict) -> str:
        return ("on " + ", ".join(t["inputs"])) if t.get("inputs") else ""

    def box_kernel(self, i: int, t: dict, n: int, bad: bool) -> None:
        spec = self.spec_of()
        names = E.resolve_inputs(t, spec.continuous)
        chip = ui.element("div").classes("kc-chip kc-kernel" + (" kc-bad" if bad else "")).props("draggable=true")
        with chip:
            ui.html(f"<b>k<sub>{n}</sub></b>", sanitize=False)
            ui.label(E.LEAF_KINDS[t["kind"]]["short"])
            where = ui.label(self._chip_where(t)).classes("text-xs opacity-70")
            ui.icon("tune", size="13px").classes("opacity-60")
            ui.icon("close", size="12px").classes("kc-x cursor-pointer opacity-50").on("click.stop", lambda: self.remove(i))
            with ui.menu().props("anchor='bottom left' self='top left'"), ui.card().classes("p-3 gap-2 w-72"):
                ui.label(f"Kernel k{n}").classes("text-subtitle2")
                ui.select({kk: m["label"] + ("" if caps.kernel_available(kk) else " (not in this GP+)")
                           for kk, m in E.LEAF_KINDS.items() if caps.kernel_available(kk) or kk == t["kind"]},
                          value=t["kind"], label="Kernel",
                          on_change=lambda e: self.edit_kind(i, e)).props("dense").classes("w-full")
                ui.select(list(spec.continuous), value=[x for x in t.get("inputs", []) if x in spec.continuous],
                          multiple=True, label="Inputs it looks at (empty = all)",
                          on_change=lambda e: self.edit(i, "inputs", list(e.value or []), where)) \
                    .props("dense use-chips clearable").classes("w-full")
                ui.switch("One lengthscale per input (ARD)", value=bool(t.get("ard", True)),
                          on_change=lambda e: self.edit(i, "ard", bool(e.value), None))
                number_field("Power (1 to 2)", value=float(t.get("power", 1.5)), min=1, max=2, step=0.1, format="%.2f",
                             on_commit=lambda v: self.edit(i, "power", float(v), None)) \
                    .props("dense").classes("w-32") \
                    .bind_visibility_from(t, "kind", lambda v: v == "power_exponential")
                ui.select({nu: f"ν = {nu:g}" for nu in E.MATERN_NUS}, value=float(t.get("nu", 2.5)),
                          label="Matern smoothness ν", on_change=lambda e: self.edit(i, "nu", float(e.value), None)) \
                    .props("dense").classes("w-40") \
                    .bind_visibility_from(t, "kind", lambda v: v == "matern")
                number_field("Polynomial degree", value=int(t.get("degree", 2)), min=1, max=10, step=1, format="%d",
                             integer=True, on_commit=lambda v: self.edit(i, "degree", int(v), None)) \
                    .props("dense").classes("w-32") \
                    .bind_visibility_from(t, "kind", lambda v: v == "polynomial")
                space = ui.select(E.SPACES, value=t.get("space", "log10"), label="Hyperparameters stored in",
                                  on_change=lambda e: self.edit(i, "space", e.value, None)) \
                    .props("dense").classes("w-full") \
                    .tooltip("log10: GP+ learns log10 values and uses 10^value. linear: it learns the values "
                             "themselves, as GPyTorch does. Start values and bounds follow the choice."
                             + ("" if caps.spaces_available() else f" Linear: {caps.NEWER_GP}."))
                if not caps.spaces_available() and t.get("space", "log10") == "log10":
                    space.set_visibility(False)  # this GP+ stores everything as log10
        chip.tooltip(f"{E.LEAF_KINDS[t['kind']]['label']} on {', '.join(names)}. Click to change it.")
        self.make_target(chip, i)

    def edit_kind(self, i: int, e) -> None:
        """Change a kernel's kind, unless the installed GP+ does not have it."""
        if not caps.kernel_available(e.value):
            ui.notify(f"{E.LEAF_KINDS[e.value]['label']}: {caps.NEWER_GP}.", type="warning")
            e.sender.value = self.k.tokens()[i]["kind"]
            return
        self.edit(i, "kind", e.value, None)

    def make_target(self, chip, i: int) -> None:
        chip.on("dragstart", lambda: self.start(("move", i)))
        chip.on("dragover.prevent", lambda: None)
        chip.on("dragenter", js_handler=ENTER.format(cls="kc-hint"))
        chip.on("dragleave", js_handler=LEAVE.format(cls="kc-hint"))
        chip.on("drop.stop", lambda: self.drop(i))

    # ------------------------------------------------------------------ editing
    def ensure_custom(self) -> None:
        """Editing the box switches to the composed kernel, starting from what the box shows."""
        if not self.k.custom:
            self.k.expr = self.k.tokens()
            self.k.custom = True

    def set_custom(self, on: bool) -> None:
        if on:
            self.ensure_custom()
        else:
            self.k.custom = False
        self.changed(rebuild_all=True)

    def load_preset(self, name: Optional[str]) -> None:
        if not name:
            return
        self.k.expr = copy.deepcopy(E.PRESETS[name])
        self.k.custom = True
        self.changed(rebuild_all=True)

    def clear(self) -> None:
        self.k.expr = []
        self.k.custom = True
        self.changed(rebuild_all=True)

    def start(self, what) -> None:
        self.drag = what

    def insert(self, token: dict, before: Optional[int]) -> None:
        was_custom = self.k.custom
        self.ensure_custom()
        expr = self.k.expr
        expr.insert(len(expr) if before is None else before, token)
        self.changed(rebuild_all=not was_custom)

    def drop(self, before: Optional[int]) -> None:
        what, self.drag = self.drag, None
        if what is None:
            return
        kind, payload = what
        if kind == "new":
            self.insert(copy.deepcopy(payload), before)
            return
        was_custom = self.k.custom
        self.ensure_custom()
        expr = self.k.expr
        src = int(payload)
        if src >= len(expr):
            return
        token = expr.pop(src)
        if before is None:
            expr.append(token)
        else:
            expr.insert(before - 1 if before > src else before, token)
        self.changed(rebuild_all=not was_custom)

    def drop_trash(self) -> None:
        what, self.drag = self.drag, None
        if what and what[0] == "move":
            self.remove(int(what[1]))

    def remove(self, i: int) -> None:
        was_custom = self.k.custom
        self.ensure_custom()
        if 0 <= i < len(self.k.expr):
            self.k.expr.pop(i)
        self.changed(rebuild_all=not was_custom)

    def edit(self, i: int, key: str, value, where_label) -> None:
        was_custom = self.k.custom
        self.ensure_custom()
        t = self.k.expr[i]
        t[key] = value
        if key == "kind":  # the chip's name changes: rebuild the box (closes the menu)
            self.changed(rebuild_all=True)
            return
        if where_label is not None:
            where_label.text = self._chip_where(t)
        self.changed(rebuild_all=not was_custom, structure=False)

    def changed(self, rebuild_all: bool = False, structure: bool = True) -> None:
        if rebuild_all:
            self.body.refresh()
        elif structure:
            self.box.refresh()
        self.refresh_equation()
        self.on_change()

    # ------------------------------------------------------------------ status and equation
    def bad_pos(self, tokens) -> Optional[int]:
        try:
            E.parse(tokens)
        except E.ExprError as exc:
            return exc.pos
        return None

    def _say(self, icon: str, color: str, text: str) -> None:
        ui.icon(icon, color=color)
        ui.label(text).classes(f"text-sm text-{color}")

    def refresh_equation(self) -> None:
        spec = self.spec_of()
        if self.status is None or self.eq_view is None:
            return
        self.status.clear()
        with self.status:
            if not spec.continuous:
                self._say("info", "grey-8", "Pick at least one continuous input to compose a kernel.")
                self.eq_view.content = ""
                return
            content, err = equation_html(spec)
            tokens = self.k.tokens()
            probs = [p for p in spec.problems(preview=True) if p.startswith("Kernel")]
            unsafe = not err and E.ops_used(E.parse(tokens)) & E.UNSAFE_OPS
            if err or probs:
                self._say("error", "negative", err or probs[0])
            elif unsafe:
                self._say("warning", "orange-9", "Preview only: " + E.UNSAFE_NOTE)
            elif not self.k.custom:
                name = E.LEAF_KINDS.get(self.k.kind, {}).get("short", self.k.kind)
                default = "GP+'s default kernel" if self.k.kind == "gaussian" else "the kernel picked under GP setup > Kernel"
                self._say("check_circle", "positive",
                          f"This is {default}: " + E.plain(tokens).replace("k1", name)
                          + ". Change the box to compose your own.")
            elif not E.has_scale(tokens):
                self._say("info", "blue-8", "Valid kernel. It has no σ², so its variance is fixed at 1; "
                          "add σ² × in front of a term to learn one.")
            else:
                self._say("check_circle", "positive", "Valid kernel: sums and products of kernels are kernels, "
                          "so GP+ can train this.")
        self.eq_view.content = content

    def maybe_refresh(self) -> None:
        """Call on any spec change: rebuilds only what changed (keeps an open kernel menu open)."""
        if tuple(self.spec_of().continuous) != self._inputs_seen:
            self.body.refresh()
        else:
            if not self.k.custom:
                self.box.refresh()
            self.refresh_equation()
