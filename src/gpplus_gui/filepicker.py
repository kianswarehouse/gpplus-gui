"""One file picker for every place the GUI asks for a file or folder (projects, data, run files, studies, folders).

``await pick(...)`` opens a dialog with:

* **Browse...**: the real Windows file dialog. In the app's own window (pywebview) it is pywebview's dialog; in a
  browser tab the server runs on the same PC, so a small helper process opens tkinter's dialog, kept on top.
* the files of the current folder that have the right extension, newest first, with its subfolders (click a
  folder to go in, the up arrow to go out). Click a file to pick it; double-click opens (or saves) at once.
* **Recent**: the last files of that kind opened or saved (``~/.gpplus_gui/recent.json``), missing ones left out.
* a path box (open, folders) or file name box (save) to type into, filled in by the clicks.

Saving asks before it replaces a file. The listing, the recent list and the save target are plain functions,
tested without a browser.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .paths import CONFIG_DIR
from typing import Optional, Sequence

RECENT_FILE = CONFIG_DIR / "recent.json"
RECENT_MAX = 10

# kind -> (label in the dialogs, extensions; the first is added when saving a name without one)
KINDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "project": ("GP+ GUI project", (".gpplus.json",)),
    "data": ("Data file", (".csv", ".txt", ".tsv", ".xlsx", ".xls", ".npy", ".npz")),
    "run": ("Run file", (".gprun",)),
    "experiment": ("Experiment", (".gpexp",)),
    "settings_zip": ("GP+ GUI settings", (".zip",)),
    "study": ("Study", (".study.json",)),
    "study_data": ("Data or project", (".csv", ".txt", ".tsv", ".xlsx", ".xls", ".gpplus.json")),
    "folder": ("Folder", ()),
}


# ---------------------------------------------------------------------------- listing
@dataclass
class Entry:
    name: str
    path: Path
    is_dir: bool
    modified: float = 0.0
    size: int = 0

    @property
    def when(self) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(self.modified)) if self.modified else ""


def matches(name: str, exts: Sequence[str]) -> bool:
    """Whether a file name has one of ``exts`` (case ignored; no extensions: every file)."""
    low = name.lower()
    return not exts or any(low.endswith(e.lower()) for e in exts)


def list_folder(folder, exts: Sequence[str] = (), dirs: bool = True, hidden: bool = False) -> list[Entry]:
    """The subfolders of ``folder`` (by name) and then its files with one of ``exts`` (newest first).

    A folder that is missing or cannot be read lists nothing. Names starting with "." (or "__") are left out
    unless ``hidden``.
    """
    folder = Path(folder)
    out_dirs, out_files = [], []
    try:
        items = list(os.scandir(folder))
    except OSError:
        return []
    for it in items:
        if not hidden and (it.name.startswith(".") or it.name.startswith("__")):
            continue
        try:
            if it.is_dir():
                if dirs:
                    out_dirs.append(Entry(it.name, Path(it.path), True))
            elif matches(it.name, exts):
                st = it.stat()
                out_files.append(Entry(it.name, Path(it.path), False, st.st_mtime, st.st_size))
        except OSError:
            continue
    out_dirs.sort(key=lambda e: e.name.lower())
    out_files.sort(key=lambda e: (-e.modified, e.name.lower()))
    return out_dirs + out_files


def save_target(folder, name: str, exts: Sequence[str] = ()) -> Optional[Path]:
    """Where "Save" writes: ``name`` (a file name, or a full path) in ``folder``, given the kind's first extension
    when it has none of them. None for an empty name."""
    name = (name or "").strip().strip('"')
    if not name:
        return None
    p = Path(name)
    if not p.is_absolute():
        p = Path(folder) / p
    if exts and not matches(p.name, exts):
        p = p.with_name(p.name + exts[0])
    return p


def start_folder(*candidates) -> Path:
    """The first candidate that is an existing folder (a file: its folder), else the home folder."""
    for c in candidates:
        if not c:
            continue
        p = Path(str(c).strip().strip('"')).expanduser()
        if p.is_file():
            p = p.parent
        if p.is_dir():
            return p
    return Path.home()


# ---------------------------------------------------------------------------- recent files
class Recent:
    """The last files opened or saved, per kind, newest first (kept in a small JSON file)."""

    def __init__(self, path: Path = RECENT_FILE, limit: int = RECENT_MAX):
        self.path, self.limit = Path(path), limit

    def _read(self) -> dict:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def get(self, kind: str, existing: bool = True) -> list[Path]:
        items = [Path(p) for p in self._read().get(kind, []) if isinstance(p, str)]
        return [p for p in items if p.exists()] if existing else items

    def add(self, kind: str, path) -> None:
        d = self._read()
        p = str(Path(path).resolve())
        items = [q for q in d.get(kind, []) if isinstance(q, str) and os.path.normcase(q) != os.path.normcase(p)]
        d[kind] = [p] + items[: self.limit - 1]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(d, indent=1), encoding="utf-8")
        except OSError:
            pass


RECENT = Recent()


# ---------------------------------------------------------------------------- the Windows dialog
def _type_filters(kind: str) -> tuple[str, list[tuple[str, str]]]:
    label, exts = KINDS.get(kind, ("Files", ()))
    pattern = ";".join("*" + e for e in exts) or "*.*"
    return f"{label} ({pattern})", [(label, pattern), ("All files", "*.*")]


# Runs in its own process (tkinter must own its thread and must not share the server's event loop).
_TK_SCRIPT = r"""
import json, sys
import tkinter as tk
from tkinter import filedialog
a = json.loads(sys.argv[1])
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)  # in front of the browser
root.lift()
root.update()
kw = dict(parent=root, title=a["title"], initialdir=a["folder"] or None)
if a["mode"] == "open":
    p = filedialog.askopenfilename(filetypes=[tuple(t) for t in a["types"]], **kw)
elif a["mode"] == "save":
    p = filedialog.asksaveasfilename(filetypes=[tuple(t) for t in a["types"]], initialfile=a["filename"] or "",
                                     defaultextension=a["ext"], confirmoverwrite=True, **kw)
else:
    p = filedialog.askdirectory(mustexist=True, **kw)
root.destroy()
sys.stdout.write(json.dumps(p or ""))
"""


def _tk_dialog(mode: str, kind: str, title: str, folder: str, filename: str) -> Optional[str]:
    _, types = _type_filters(kind)
    exts = KINDS.get(kind, ("", ()))[1]
    args = json.dumps({"mode": mode, "title": title, "folder": folder, "filename": filename, "types": types,
                       "ext": exts[0] if exts else ""})
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out = subprocess.run([sys.executable, "-c", _TK_SCRIPT, args], capture_output=True, text=True, timeout=3600,
                         creationflags=flags)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "the dialog failed")
    return json.loads(out.stdout or '""') or None


async def system_dialog(mode: str, kind: str, title: str, folder, filename: str = "") -> Optional[Path]:
    """The Windows open / save / folder dialog; None when cancelled. Raises when no dialog can be shown."""
    from nicegui import app, run

    folder = str(folder or "")
    win = getattr(app.native, "main_window", None)
    if win is not None:  # the app's own window (pywebview)
        import webview

        fd = getattr(webview, "FileDialog", None)
        dtype = {"open": fd.OPEN if fd else webview.OPEN_DIALOG, "save": fd.SAVE if fd else webview.SAVE_DIALOG,
                 "folder": fd.FOLDER if fd else webview.FOLDER_DIALOG}[mode]
        kw = {"directory": folder}
        if mode != "folder":
            kw["file_types"] = (_type_filters(kind)[0], "All files (*.*)")
        if mode == "save":
            kw["save_filename"] = filename
        res = await win.create_file_dialog(dtype, **kw)
        if not res:
            return None
        return Path(res if isinstance(res, str) else res[0])
    res = await run.io_bound(_tk_dialog, mode, kind, title, folder, filename)
    return Path(res) if res else None


# ---------------------------------------------------------------------------- the in-app dialog
async def pick(mode: str = "open", kind: str = "project", title: str = "", folder=None, filename: str = "",
               recent: bool = True) -> Optional[Path]:
    """Ask for a file to open (``mode="open"``), a file to save to (``"save"``) or a folder (``"folder"``).

    ``folder``: where the list starts (a file: its folder); ``filename``: the name a save starts with. The
    chosen file is added to the recent list of ``kind`` by the caller (``RECENT.add``), once it really opened or
    saved. Returns None when cancelled.
    """
    from nicegui import ui

    label, exts = KINDS.get(kind, ("File", ()))
    if mode == "folder":
        exts = ()
    title = title or {"open": f"Open: {label}", "save": f"Save: {label}",
                      "folder": "Choose a folder"}[mode]
    st = {"folder": start_folder(folder), "selected": None}

    with ui.dialog() as dialog, ui.card().classes("w-[46rem] max-w-full gap-2"):
        ui.label(title).classes("text-base font-medium")
        with ui.row().classes("w-full items-center no-wrap gap-1"):
            up = ui.button(icon="arrow_upward").props("flat dense round").tooltip("Up one folder")
            folder_in = ui.input("Folder", value=str(st["folder"])).props("dense outlined").classes("grow") \
                .tooltip("Type a folder and press Enter")
            browse = ui.button("Browse...", icon="folder_open").props("outline dense no-caps") \
                .tooltip("Open the Windows file dialog")
        recent_box = ui.column().classes("w-full gap-0")
        listing = ui.scroll_area().classes("w-full h-72 border rounded")
        if mode == "save":
            name_in = ui.input("File name", value=filename).props("dense outlined").classes("w-full")
        elif mode == "open":
            name_in = ui.input(f"{label} path", value="").props("dense outlined clearable").classes("w-full")
        else:
            name_in = None
        note = ui.label("").classes("text-xs text-negative")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=lambda: dialog.submit(None)).props("flat no-caps")
            ok = ui.button({"open": "Open", "save": "Save", "folder": "Choose this folder"}[mode]) \
                .props("unelevated no-caps")

    def go(path) -> None:
        p = Path(str(path).strip().strip('"')).expanduser()
        if p.is_file():
            p = p.parent
        if not p.is_dir():
            note.text = f"No such folder: {p}"
            return
        note.text = ""
        st["folder"] = p
        folder_in.value = str(p)
        draw()

    def choose(p: Path) -> None:
        st["selected"] = p
        if name_in is not None:
            name_in.value = p.name if mode == "save" else str(p)

    async def finish(p: Optional[Path] = None) -> None:
        if mode == "folder":
            dialog.submit(p or st["folder"])
            return
        if mode == "open":
            raw = (name_in.value or "").strip().strip('"') if p is None else str(p)
            target = Path(raw) if raw else None
            if target is not None and not target.is_absolute():
                target = st["folder"] / target
            if target is None or not target.is_file():
                note.text = "Pick a file from the list, Browse..., or type its path." if target is None \
                    else f"File not found: {target}"
                return
            dialog.submit(target)
            return
        target = p if p is not None else save_target(st["folder"], name_in.value, exts)
        if target is None:
            note.text = "Type a file name."
            return
        if not target.parent.is_dir():
            note.text = f"No such folder: {target.parent}"
            return
        if target.exists() and not await confirm_replace(target):
            return
        dialog.submit(target)

    def draw() -> None:
        recent_box.clear()
        items = RECENT.get(kind) if recent and mode != "folder" else []
        if items:
            with recent_box:
                ui.label("Recent").classes("text-xs font-medium text-grey-7")
                with ui.row().classes("w-full gap-1"):
                    for p in items[:6]:
                        chip = ui.button(p.name, icon="history", on_click=lambda p=p: (choose(p), go(p.parent))) \
                            .props("outline dense no-caps size=sm").classes("text-xs")
                        chip.tooltip(str(p))
                        chip.on("dblclick", lambda p=p: finish(p))
        listing.clear()
        entries = list_folder(st["folder"], exts)
        with listing:
            if not entries:
                ui.label(f"No matching files here ({', '.join(exts)})." if exts else "No subfolders here.") \
                    .classes("text-sm text-grey-6 p-2")
            with ui.list().props("dense separator").classes("w-full"):
                for e in entries:
                    if e.is_dir:
                        item = ui.item(on_click=lambda e=e: go(e.path)).props("clickable")
                    else:
                        item = ui.item(on_click=lambda e=e: choose(e.path)).props("clickable")
                        item.on("dblclick", lambda e=e: finish(e.path))
                    with item:
                        with ui.item_section().props("avatar"):
                            ui.icon("folder" if e.is_dir else "description",
                                    color="amber-8" if e.is_dir else "grey-7")
                        with ui.item_section():
                            ui.item_label(e.name).classes("text-sm")
                        if not e.is_dir:
                            with ui.item_section().props("side"):
                                ui.item_label(e.when).props("caption")

    async def native() -> None:
        try:
            name = name_in.value if (mode == "save" and name_in is not None) else ""
            p = await system_dialog(mode, kind, title, st["folder"], name)
        except Exception as exc:  # noqa: BLE001  (no desktop to show it on: the list still works)
            note.text = f"The Windows dialog could not open ({exc}); pick from the list or type the path."
            return
        if p is not None:
            dialog.submit(p)  # the Windows dialog already asked before replacing a file

    up.on_click(lambda: go(st["folder"].parent))
    folder_in.on("keydown.enter", lambda: go(folder_in.value))
    browse.on_click(native)
    ok.on_click(lambda: finish())
    if name_in is not None:
        name_in.on("keydown.enter", lambda: finish())
    draw()
    return await dialog


async def confirm_replace(path: Path) -> bool:
    from nicegui import ui

    with ui.dialog() as d, ui.card().classes("w-[30rem] max-w-full"):
        ui.label(f"{path.name} already exists. Replace it?").classes("text-sm font-medium")
        ui.label(str(path.parent)).classes("text-xs text-grey-7 break-all")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=lambda: d.submit(False)).props("flat no-caps")
            ui.button("Replace", on_click=lambda: d.submit(True)).props("unelevated no-caps color=negative")
    return bool(await d)


def browse_into(input_el, mode: str, kind: str, start=None, after=None):
    """A "Browse" handler for a path box: opens ``pick`` from the box's value (else ``start``) and fills it in."""
    async def handler():
        p = await pick(mode, kind, folder=start_folder(input_el.value, start() if callable(start) else start))
        if p is not None:
            input_el.value = str(p)
            if mode != "folder":
                RECENT.add(kind, p)
            if after is not None:
                r = after()
                if hasattr(r, "__await__"):
                    await r
    return handler
