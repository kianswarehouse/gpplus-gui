"""Help & Support: the "(?)" dialog with the how-to text and a form to report a bug or ask a question.

A ticket becomes a **prefilled GitHub "new issue" page** opened in the user's browser, so it is filed from the
user's own GitHub account: the app holds no token and sends nothing by itself. Pictures cannot travel in a URL, so
attached pictures are saved to a folder that opens for the user to drag into the issue. The ticket can also be
copied as markdown or saved as a ``.zip`` (markdown + pictures) to send another way.

The issue page is public: the name and e-mail go into it only when the user ticks "include my contact details".
The destination repository is the ``support_repo`` setting (default :data:`DEFAULT_REPO`).
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .paths import CONFIG_DIR
from typing import Optional
from urllib.parse import urlencode

# Where tickets go by default (owner/name on GitHub). Change this one line to move them, e.g. to
# "Bostanabad-Research-Group/gpplus-gui"; users can still override it in Settings > Help & Support.
DEFAULT_REPO = "kianswarehouse/gpplus-gui"
MAX_URL = 7500  # GitHub refuses much longer "new issue" URLs; the body is shortened to fit
TICKETS_DIR = CONFIG_DIR / "tickets"

# kind -> (label, GitHub label, hint shown under the message box)
TYPES = {
    "bug": ("Bug", "bug", "What did you do, what happened, and what did you expect? Steps to repeat it help most."),
    "feature": ("Feature request", "enhancement", "What would you like the GUI to do, and what would you use it for?"),
    "concern": ("Criticism / concern", "feedback", "What bothers you, and how could it be better?"),
    "question": ("Question / help", "question", "What are you trying to do, and where did you get stuck?"),
    "appreciation": ("Appreciation", "appreciation", "What do you like? Which features help you most?"),
}


@dataclass
class Ticket:
    kind: str = "bug"
    title: str = ""
    message: str = ""
    name: str = ""
    email: str = ""
    include_contact: bool = False  # put name / e-mail in the public issue
    include_system: bool = True  # GUI, GP+, Python and OS versions
    system: dict = field(default_factory=dict)
    images: list = field(default_factory=list)  # [(file name, bytes)]


def system_info() -> dict:
    """Versions that help with a bug report. No paths, user names or computer names."""
    from . import capabilities as caps
    from . import runenv

    sw = runenv.software()

    def ver(v, branch=None, commit=None):
        return " ".join(x for x in (v or "unknown", f"({branch} @ {commit})" if commit else "") if x)

    c = caps.summary()
    return {
        "GP+ GUI": ver(sw.get("gpplus_gui"), sw.get("gpplus_gui_git_branch"), sw.get("gpplus_gui_git_commit")),
        "GP+": ver(sw.get("gpplus"), sw.get("gpplus_git_branch"), sw.get("gpplus_git_commit")),
        "GP+ features": (f"{len(c['kernels'])} kernels, linear storage {'yes' if c['linear_space'] else 'no'}"),
        "Python": sw.get("python") or platform.python_version(),
        "torch / gpytorch": f"{sw.get('torch')} / {sw.get('gpytorch')}",
        "OS": platform.platform(terse=True),
    }


def label(kind: str) -> str:
    return TYPES.get(kind, TYPES["bug"])[0]


def markdown(t: Ticket, for_issue: bool = True) -> str:
    """The ticket as markdown. ``for_issue``: the text of the public issue (contact only if allowed)."""
    lines = [f"**Type:** {label(t.kind)}", "", t.message.strip() or "_(no message)_", ""]
    if t.images:
        lines += [f"**Pictures:** {len(t.images)} attached ("
                  + ", ".join(n for n, _ in t.images) + ")" + (" - dragged in below" if for_issue else ""), ""]
    contact = ", ".join(x for x in (t.name.strip(), t.email.strip()) if x)
    if contact and (t.include_contact or not for_issue):
        lines += [f"**Contact (for a reply):** {contact}", ""]
    if t.include_system and t.system:
        lines += ["<details><summary>System</summary>", ""]
        lines += [f"- {k}: {v}" for k, v in t.system.items()]
        lines += ["", "</details>", ""]
    lines.append("_Sent from GP+ GUI's Help & Support form._")
    return "\n".join(lines)


def issue_title(t: Ticket) -> str:
    return f"[{label(t.kind)}] {t.title.strip() or (t.message.strip().splitlines() or ['(no title)'])[0][:80]}"


def issue_url(t: Ticket, repo: str = DEFAULT_REPO, max_len: int = MAX_URL) -> tuple[str, bool]:
    """The prefilled GitHub "new issue" URL and whether the body had to be shortened to fit ``max_len``."""
    repo = repo.strip().strip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError(f"Not a GitHub repository (owner/name): {repo!r}")
    base = f"https://github.com/{repo}/issues/new?"
    lab = TYPES.get(t.kind, TYPES["bug"])[1]
    title, body = issue_title(t), markdown(t, for_issue=True)

    def build(b: str) -> str:
        return base + urlencode({"title": title, "body": b, "labels": lab})

    url = build(body)
    if len(url) <= max_len:
        return url, False
    note = "\n\n_(Shortened to fit in a link: the full ticket is in the saved .md file or the clipboard.)_"
    lo, hi = 0, len(body)
    while lo < hi:  # the longest prefix of the body that fits
        mid = (lo + hi + 1) // 2
        if len(build(body[:mid] + note)) <= max_len:
            lo = mid
        else:
            hi = mid - 1
    return build(body[:lo] + note), True


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("._") or "picture"


def save(t: Ticket, folder: Path = TICKETS_DIR) -> tuple[Path, Path]:
    """Write ``ticket.md`` and the pictures to a new folder, and a ``.zip`` of both beside it."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(folder) / f"{stamp}_{t.kind}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ticket.md").write_text(f"# {issue_title(t)}\n\n{markdown(t, for_issue=False)}\n", encoding="utf-8")
    for i, (name, data) in enumerate(t.images):
        (out / f"{i + 1:02d}_{_safe(name)}").write_bytes(data)
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            z.write(f, f.name)
    return out, zpath


def open_folder(path: Path) -> None:
    """Show a folder in the file manager (the app runs on the user's own computer)."""
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:  # noqa: BLE001  (no file manager: the path is shown in the dialog anyway)
        pass


# ---------------------------------------------------------------------------- the dialog
def open_dialog(tab: str = "help", repo: Optional[str] = None) -> None:
    """The Help & Support dialog: "How to use" and "Report / ask"."""
    from nicegui import events, ui

    from . import help as H
    from .settings import SETTINGS

    repo = repo or getattr(SETTINGS, "support_repo", "") or DEFAULT_REPO
    t = Ticket()
    try:
        t.system = system_info()
    except Exception:  # noqa: BLE001
        t.system = {}

    with ui.dialog() as dialog, ui.card().classes("w-[56rem] max-w-full p-0"):
        with ui.row().classes("w-full items-center px-4 pt-3"):
            ui.icon("help_outline", size="22px", color="primary")
            ui.label("Help & Support").classes("text-h6")
            ui.space()
            ui.button(icon="close", on_click=dialog.close).props("flat round dense")
        with ui.tabs().props("dense no-caps align=left").classes("w-full px-2") as tabs:
            ui.tab("help", label="How to use", icon="menu_book")
            ui.tab("report", label="Report / ask", icon="feedback")
            ui.tab("about", label="About", icon="info")
        with ui.tab_panels(tabs, value=tab).classes("w-full").style("max-height: 70vh; overflow: auto"):
            with ui.tab_panel("help"):
                ui.label("Step by step").classes("text-subtitle1 font-medium")
                for key, sec in H.WALKTHROUGHS.items():
                    with ui.expansion(sec["title"], value=False).classes("w-full") \
                            .props("dense header-class='text-subtitle2'"):
                        ui.markdown(sec["text"]).classes("text-sm")
                        H.pictures(key)
                ui.label("Page by page").classes("text-subtitle1 font-medium mt-3")
                for key, sec in H.SECTIONS.items():
                    with ui.expansion(sec["title"], value=key == "overview").classes("w-full") \
                            .props("dense header-class='text-subtitle2'"):
                        ui.markdown(sec["text"]).classes("text-sm")
                        H.pictures(key)
                with ui.expansion("Still in progress", icon="construction").classes("w-full") \
                        .props("dense header-class='text-subtitle2'"):
                    for note in H.IN_PROGRESS.values():
                        ui.label("- " + note).classes("text-sm")
            with ui.tab_panel("report"):
                _report_form(t, repo, dialog, ui, events)
            with ui.tab_panel("about"):
                _about(ui)
    dialog.open()


def about_rows() -> list[tuple[str, str]]:
    """(label, value) rows for the About tab: versions, where GP+ comes from, and what it supports."""
    from . import capabilities as caps
    from . import kernel_expr as E
    from . import runenv

    sw = runenv.software()

    def git(prefix):
        b, c = sw.get(f"{prefix}_git_branch"), sw.get(f"{prefix}_git_commit")
        return f"{b} @ {c}" + (", modified" if sw.get(f"{prefix}_git_dirty") else "") if c else "not a git checkout"

    c = caps.summary()
    from . import __version__

    rows = [("GP+ GUI", f"{__version__} (beta; {git('gpplus_gui')})"),
            ("GP+", f"{sw.get('gpplus') or 'not installed'} ({git('gpplus')})"),
            ("GP+ location", sw.get("gpplus_path") or "-"),
            ("Python", f"{sw.get('python')} ({sw.get('python_executable')})"),
            ("torch / gpytorch", f"{sw.get('torch')} / {sw.get('gpytorch')}"),
            ("Kernels available", ", ".join(E.LEAF_KINDS[k]["label"] for k in c["kernels"]) or "-"),
            ("Kernels not in this GP+", ", ".join(E.LEAF_KINDS[k]["label"] for k in c["missing_kernels"]) or "none"),
            ("Linear hyperparameter storage", "yes" if c["linear_space"] else "no")]
    rows += [(label, "yes" if c["features"][k] else "no") for k, label in caps.FEATURES.items()]
    return rows


def _about(ui) -> None:
    ui.label("What is installed, and which GP+ features this GUI can use with it. Options that need a newer GP+ "
             "are hidden in the builder.").classes("text-sm")
    with ui.grid(columns="auto 1fr").classes("gap-x-4 gap-y-1 mt-2 text-sm"):
        for k, v in about_rows():
            ui.label(k).classes("font-medium")
            ui.label(v).classes("break-all")


def _report_form(t: Ticket, repo: str, dialog, ui, events) -> None:
    ui.label("Report a bug, ask a question, or tell us what you think. Send opens a GitHub issue in your browser, "
             f"filled in, for you to check and submit with your GitHub account ({repo}).").classes("text-sm")
    hint = ui.label(TYPES[t.kind][2]).classes("text-xs text-grey-7")

    def set_kind(e):
        t.kind = e.value
        hint.text = TYPES[t.kind][2]

    with ui.row().classes("w-full items-start gap-3"):
        ui.select({k: v[0] for k, v in TYPES.items()}, value=t.kind, label="Type", on_change=set_kind) \
            .props("dense outlined").classes("w-52")
        ui.input("Title").bind_value(t, "title").props("dense outlined").classes("grow")
    ui.textarea("Message").bind_value(t, "message").props("outlined autogrow").classes("w-full")

    names = ui.label("").classes("text-xs text-grey-7")

    async def on_upload(e: events.UploadEventArguments):
        t.images.append((e.file.name or "picture", await e.file.read()))
        names.text = "Attached: " + ", ".join(n for n, _ in t.images)

    ui.upload(label="Pictures (optional): screenshots or anything that helps", multiple=True, auto_upload=True,
              on_upload=on_upload).props("accept=image/* flat bordered").classes("w-full")

    ui.label("Contact (optional, only if you want a reply)").classes("text-subtitle2 mt-2")
    with ui.row().classes("w-full gap-3"):
        ui.input("Name").bind_value(t, "name").props("dense outlined").classes("grow")
        ui.input("E-mail").bind_value(t, "email").props("dense outlined").classes("grow")
    ui.checkbox("Include my contact details in the issue (GitHub issues are public)").bind_value(t, "include_contact")

    with ui.expansion("System information sent with the ticket").classes("w-full").props("dense"):
        ui.checkbox("Include it").bind_value(t, "include_system")
        for k, v in t.system.items():
            ui.label(f"{k}: {v}").classes("text-xs font-mono")

    status = ui.label("").classes("text-xs text-grey-8 whitespace-pre-line")

    def ready() -> bool:
        if not (t.message.strip() or t.title.strip()):
            ui.notify("Write a title or a message first.", type="warning")
            return False
        return True

    def send():
        if not ready():
            return
        try:
            url, short = issue_url(t, repo)
        except ValueError as exc:
            ui.notify(str(exc), type="negative")
            return
        notes = ["Your browser opens GitHub with the issue filled in: check it and press Submit."]
        if short:
            notes.append("The message was too long for a link and was shortened: paste the full text from Copy.")
        if t.images:
            folder, _ = save(t)
            open_folder(folder)
            notes.append(f"Drag the pictures from {folder} into the issue box.")
        if (t.name or t.email) and not t.include_contact:
            notes.append("Your contact details are not in the public issue.")
        ui.navigate.to(url, new_tab=True)
        status.text = "\n".join(notes)

    def copy():
        if ready():
            ui.clipboard.write(f"# {issue_title(t)}\n\n{markdown(t, for_issue=False)}")
            ui.notify("Ticket copied as markdown.")

    def save_zip():
        if ready():
            folder, zpath = save(t)
            open_folder(folder)
            status.text = f"Saved {zpath} (ticket.md and pictures) to send another way."

    with ui.row().classes("w-full justify-end gap-2 mt-2"):
        ui.button("Copy ticket", icon="content_copy", on_click=copy).props("flat no-caps")
        ui.button("Save ticket", icon="save_alt", on_click=save_zip).props("flat no-caps") \
            .tooltip("A .zip with the ticket and pictures, to e-mail")
        ui.button("Send on GitHub", icon="open_in_new", on_click=send).props("unelevated no-caps color=primary")
