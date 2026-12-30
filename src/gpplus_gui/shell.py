"""The app shell: commands, keyboard shortcuts, the command palette and the status bar.

Every action the app offers in menus can also be a :class:`Command`: an id, a title, a category, an optional
shortcut and a handler. ``Shell.add`` registers one; the command palette (Ctrl+K or Ctrl+Shift+P) searches them,
the keyboard handler runs them by shortcut, and Help > Keyboard shortcuts lists them, so a new action needs one
line in ``register_app_commands`` to appear everywhere.

Shortcuts are written like ``"ctrl+shift+s"`` (``ctrl`` also matches Cmd on macOS). They are ignored while the
focus is in a text field, except the ones marked ``global`` (palette, save, run).
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Callable, Optional

from nicegui import ui

FOOT = 26  # px, the status bar's height (--gp-foot)


@dataclass
class Command:
    id: str
    title: str
    category: str
    handler: Callable[[], object]
    shortcut: str = ""
    global_: bool = False  # also while typing in a field
    hint: str = ""

    def label(self) -> str:
        return f"{self.category}: {self.title}"


def _norm(shortcut: str) -> str:
    parts = [p.strip().lower() for p in shortcut.split("+") if p.strip()]
    mods = [m for m in ("ctrl", "alt", "shift") if m in parts]
    keys = [p for p in parts if p not in ("ctrl", "alt", "shift", "cmd", "meta")]
    if "cmd" in parts or "meta" in parts:
        mods = ["ctrl"] + [m for m in mods if m != "ctrl"]
    return "+".join(mods + keys)


def pretty(shortcut: str) -> str:
    return "+".join(p.capitalize() if len(p) > 1 else p.upper() for p in _norm(shortcut).split("+")) if shortcut else ""


def matches(query: str, text: str) -> bool:
    """Every word of ``query`` appears in ``text`` (case ignored), so "sav exp" finds "Save experiment"."""
    t = text.lower()
    return all(w in t for w in query.lower().split())


class Shell:
    def __init__(self) -> None:
        self.commands: dict[str, Command] = {}
        self.by_key: dict[str, Command] = {}
        self.status: dict[str, ui.label] = {}
        self._palette = None

    # ---- commands
    def add(self, id: str, title: str, category: str, handler: Callable[[], object], shortcut: str = "",
            global_: bool = False, hint: str = "") -> Command:
        cmd = Command(id, title, category, handler, _norm(shortcut) if shortcut else "", global_, hint)
        self.commands[id] = cmd
        if cmd.shortcut:
            self.by_key[cmd.shortcut] = cmd
        return cmd

    def run(self, id: str) -> None:
        cmd = self.commands.get(id)
        if cmd is None:
            return
        try:
            out = cmd.handler()
            if hasattr(out, "__await__"):
                import asyncio

                asyncio.ensure_future(out)
        except Exception as exc:  # noqa: BLE001
            ui.notify(f"{cmd.title}: {exc}", type="negative")

    # ---- keyboard
    def install_keys(self) -> None:
        """Two page-wide key listeners: one that waits while a field has the focus (most shortcuts), one that
        does not (the ``global_`` ones: palette, save, run)."""
        ui.add_head_html(PREVENT_JS)
        ui.add_head_html(SETTINGS_JS)
        ui.keyboard(on_key=lambda e: self._on_key(e, typing=False))
        ui.keyboard(on_key=lambda e: self._on_key(e, typing=True), ignore=[])

    def _on_key(self, e, typing: bool) -> None:
        if not e.action.keydown or e.action.repeat:
            return
        mods = [m for m, on in (("ctrl", e.modifiers.ctrl or e.modifiers.meta), ("alt", e.modifiers.alt),
                                ("shift", e.modifiers.shift)) if on]
        name = str(e.key.name or "").lower()
        name = {"control": "", "shift": "", "alt": "", "meta": "", " ": "space", "arrowup": "up",
                "arrowdown": "down", "`": "backquote"}.get(name, name)
        if not name:
            return
        key = "+".join(mods + [name])
        cmd = self.by_key.get(key)
        if cmd is None:
            return
        if cmd.global_ != typing:  # each command runs from exactly one of the two listeners
            return
        self.run(cmd.id)

    # ---- command palette
    def palette(self) -> None:
        cmds = sorted(self.commands.values(), key=lambda c: (c.category, c.title))
        with ui.dialog().props("position=top") as dialog, \
                ui.card().classes("p-2 mt-12").style("width: min(40rem, 94vw); max-width: 94vw"):
            box = ui.input(placeholder="Type a command (e.g. 'save exp', 'night', 'table')") \
                .props("dense autofocus outlined clearable").classes("w-full")
            listing = ui.column().classes("w-full gap-0").style("max-height: 60vh; overflow: auto")
            state = {"hits": cmds, "i": 0}

            def draw():
                listing.clear()
                with listing:
                    if not state["hits"]:
                        ui.label("No command matches.").classes("text-xs text-grey-7 p-2")
                    for i, c in enumerate(state["hits"][:40]):
                        on = i == state["i"]
                        with ui.row().classes("w-full items-center no-wrap gap-2 px-2 py-1 rounded cursor-pointer"
                                              + (" bg-primary text-white" if on else "")) \
                                .on("click", lambda c=c: (dialog.close(), self.run(c.id))):
                            ui.label(c.category).classes("text-xs w-24 " + ("" if on else "text-grey-7"))
                            ui.label(c.title).classes("text-sm grow")
                            if c.shortcut:
                                ui.html(f"<kbd>{html.escape(pretty(c.shortcut))}</kbd>").classes("text-xs")

            def filt(q):
                state["hits"] = [c for c in cmds if matches(q or "", c.label() + " " + c.hint)]
                state["i"] = 0
                draw()

            def move(step):
                if state["hits"]:
                    state["i"] = (state["i"] + step) % min(len(state["hits"]), 40)
                    draw()

            def go():
                if state["hits"]:
                    c = state["hits"][state["i"]]
                    dialog.close()
                    self.run(c.id)
            box.on_value_change(lambda e: filt(e.value))
            box.on("keydown.down", lambda: move(1))
            box.on("keydown.up", lambda: move(-1))
            box.on("keydown.enter", go)
            draw()
        dialog.open()

    def shortcuts_dialog(self) -> None:
        cmds = sorted([c for c in self.commands.values() if c.shortcut], key=lambda c: (c.category, c.title))
        with ui.dialog() as dialog, ui.card().style("width: min(36rem, 94vw); max-width: 94vw"):
            with ui.row().classes("w-full items-center"):
                ui.label("Keyboard shortcuts").classes("text-base font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            ui.label("Ctrl is Cmd on macOS. Shortcuts wait while you type in a field, except the palette, Save and "
                     "Run.").classes("text-xs text-grey-7")
            with ui.grid(columns="auto 1fr auto").classes("w-full gap-x-4 gap-y-1 text-sm items-center"):
                for c in cmds:
                    ui.label(c.category).classes("text-xs text-grey-7")
                    ui.label(c.title)
                    ui.html(f"<kbd>{html.escape(pretty(c.shortcut))}</kbd>")
        dialog.open()

    # ---- status bar
    def status_bar(self, items: list[tuple]) -> None:
        """A footer: ``items`` = (key, icon, tooltip[, on_click]). ``set_status(key, text)`` changes one later."""
        with ui.footer().classes("gp-statusbar items-center no-wrap gap-4 px-3 py-0"):
            for key, icon, tip, *click in items:
                with ui.row().classes("items-center no-wrap gap-1" + (" cursor-pointer" if click else "")) as cell:
                    ui.icon(icon, size="14px")
                    self.status[key] = ui.label("").classes("whitespace-nowrap")
                if tip:
                    cell.tooltip(tip)
                if click:
                    cell.on("click", click[0])
                if key == "_space":
                    cell.classes("grow")
            from . import support

            ui.button("Beta: report / ask", icon="feedback", on_click=lambda: support.open_dialog("report")) \
                .props("flat dense no-caps size=xs").classes("text-orange-3") \
                .tooltip("GP+ GUI is in early development: some features may have issues or be missing, and Studies "
                         "and Benchmarks are still works in progress. Your feedback helps.")
            ui.button(icon="keyboard_command_key", on_click=self.palette).props("flat dense round size=xs") \
                .tooltip("Command palette (Ctrl+K)")

    def set_status(self, key: str, text: str) -> None:
        lbl = self.status.get(key)
        if lbl is not None and lbl.text != text:
            lbl.text = text


SETTINGS_JS = """<script>
// Settings search: show the dialog's rows whose text contains every word typed (section titles stay visible).
window.gpFilterSettings = function (q) {
  const card = document.querySelector('.gp-settings'); if (!card) return;
  const words = (q || '').toLowerCase().split(/\\s+/).filter(Boolean);
  for (const el of card.children) {
    if (el === card.firstElementChild) continue;
    const t = (el.innerText || '').toLowerCase();
    el.style.display = !words.length || words.every(w => t.includes(w)) ? '' : 'none';
  }
};
</script>"""

# The browser's own Ctrl+S / Ctrl+O / Ctrl+K ... would open its dialogs over the app's.
PREVENT_JS = """<script>
document.addEventListener('keydown', function (e) {
  if ((e.ctrlKey || e.metaKey) && ['s', 'o', 'k', 'e', 't', 'p', ',', 'j', 'enter'].includes(e.key.toLowerCase()))
    e.preventDefault();
}, true);
</script>"""

STATUS_CSS = f"""<style>
:root{{--gp-foot:{FOOT}px}}
.gp-statusbar{{height:var(--gp-foot);min-height:var(--gp-foot);font-size:11.5px;background:#1e293b;color:#cbd5e1}}
.gp-statusbar .q-icon{{color:#94a3b8}}
kbd{{font-family:inherit;font-size:11px;padding:1px 6px;border:1px solid #9aa1ab;border-bottom-width:2px;
    border-radius:4px;white-space:nowrap}}
</style>"""
