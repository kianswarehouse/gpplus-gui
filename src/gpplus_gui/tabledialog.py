"""The table designer dialog: pick the rows, the metric columns and their order, the format, then copy or save.

The rows come from named sources (e.g. the folds of the shown run, the experiments of the project folder);
the design (:class:`gpplus_gui.tabledesign.TableDesign`) can be saved by name and used again for other runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from nicegui import app, ui

from . import metrics as M
from . import tabledesign as T

AGG_LABELS = {"mean": "Mean", "mean_std": "Mean ± std", "median": "Median", "median_std": "Median ± std"}


def open_designer(sources: dict[str, Callable[[], list]], out_dir: Path, base_name: str,
                  log: Callable[[str], None] = print, initial: T.TableDesign | None = None,
                  registry: dict | None = None) -> None:
    """``sources``: label -> function returning ``(label, GPRun, fold)`` rows (metric columns), or plain-dict rows
    when ``registry`` (column key -> Col) is given, e.g. a study's summary. ``out_dir``: where Save writes."""
    reg = registry or M.BY_KEY
    design = (initial or T.TableDesign()).clean(reg)
    state = {"source": next(iter(sources)), "kind": "tex", "rows": None}

    def rows():
        if state["rows"] is None:
            try:
                state["rows"] = sources[state["source"]]()
            except Exception as exc:  # noqa: BLE001
                ui.notify(f"Could not read the rows: {exc}", type="negative")
                state["rows"] = []
        return state["rows"]

    with ui.dialog() as dialog, ui.card().style("width: min(84rem, 94vw); max-width: 94vw; max-height: 92vh"):
        with ui.row().classes("w-full items-center"):
            ui.icon("table_chart", size="22px").classes("text-primary")
            ui.label("Table designer").classes("text-base font-medium")
            ui.label("Pick the rows and the columns (and their order), format it, then copy or save it. Save the "
                     "design to make the same table again for other runs.").classes("text-xs text-grey-7")
            ui.space()
            ui.button(icon="close", on_click=dialog.close).props("flat dense round")
        with ui.row().classes("w-full no-wrap gap-4 items-start").style("min-height: 0"):
            left = ui.column().classes("gap-1").style("width: 30rem; max-height: 78vh; overflow: auto")
            right = ui.column().classes("grow gap-1 min-w-0")

        with right:
            with ui.row().classes("items-center gap-2"):
                fmt = ui.toggle(T.FORMATS, value=state["kind"]).props("dense no-caps")
                ui.space()
                ui.button("Copy", icon="content_copy", on_click=lambda: copy()).props("flat dense no-caps")
                ui.button("Save file", icon="save", on_click=lambda: save_file()).props("flat dense no-caps")
            info = ui.label().classes("text-xs text-grey-7")
            preview_html = ui.html().classes("w-full text-xs").style("overflow: auto; max-height: 30vh")
            code = ui.code("", language="latex").classes("w-full text-xs").style("max-height: 40vh; overflow: auto")

        def text() -> str:
            return T.render(rows(), design, state["kind"], reg)

        def update_preview():
            r = rows()
            info.text = f"{len(r)} rows from: {state['source']}" if r else \
                f"No rows from: {state['source']} (nothing trained there yet?)"
            head, body, marks, n = T.table(r, design, reg) if r else ([], [], [], 0)
            cells = "".join(f"<th style='padding:2px 8px;text-align:{'left' if j == 0 else 'right'}'>{h}</th>"
                            for j, h in enumerate(head))
            trs = []
            for i, (row, mk) in enumerate(zip(body, marks)):
                style = "border-top:1px solid #9aa1ab;" if i == n and i > 0 else ""
                tds = "".join(f"<td style='padding:2px 8px;{style}text-align:{'left' if j == 0 else 'right'};"
                              f"{'font-weight:700' if on else ''}'>{t}</td>" for j, (t, on) in enumerate(zip(row, mk)))
                trs.append(f"<tr>{tds}</tr>")
            preview_html.content = (f"<table style='border-collapse:collapse'><thead><tr style='border-bottom:1px "
                                    f"solid #9aa1ab'>{cells}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
                                    if head else "")
            code.content = text() if r else ""
            code.language = {"tex": "latex", "md": "markdown", "csv": "text"}[state["kind"]]

        def copy():
            ui.clipboard.write(text())
            ui.notify(f"Copied as {T.FORMATS[state['kind']]}")

        def save_file():
            ext = {"tex": ".tex", "md": ".md", "csv": ".csv"}[state["kind"]]
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in design.name)
            path = Path(out_dir) / f"{base_name}_{safe}{ext}"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text(), encoding="utf-8")
                log(f"Saved {path}")
                ui.notify(f"Saved {path}", type="positive")
                if app.native.main_window is None:
                    ui.download.content(text(), path.name)
            except OSError as exc:
                ui.notify(f"Could not save: {exc}", type="negative")

        fmt.on_value_change(lambda e: (state.update(kind=e.value), update_preview()))

        @ui.refreshable
        def controls():
            with ui.row().classes("w-full items-center gap-2"):
                ui.select(list(sources), value=state["source"], label="Rows",
                          on_change=lambda e: (state.update(source=e.value, rows=None), update_preview())) \
                    .props("dense").classes("grow")
                ui.input("Row header", value=design.row_title,
                         on_change=lambda e: (setattr(design, "row_title", e.value or ""), update_preview())) \
                    .props("dense").classes("w-28")
            saved = T.load_designs()
            with ui.row().classes("w-full items-center gap-1"):
                ui.input("Design name", value=design.name, on_change=lambda e: setattr(design, "name", e.value or
                                                                                       "My table")) \
                    .props("dense").classes("w-40")
                ui.button(icon="save", on_click=lambda: (T.save_design(design), ui.notify(f"Saved design "
                                                                                          f"{design.name}"),
                                                         controls.refresh())) \
                    .props("flat dense round").tooltip("Save this design (by its name) to use it again")
                if saved:
                    ui.select(list(saved), label="Load a saved design",
                              on_change=lambda e: load(saved[e.value]) if e.value else None) \
                        .props("dense clearable").classes("grow")
                    ui.button(icon="delete", on_click=lambda: (T.delete_design(design.name), controls.refresh())) \
                        .props("flat dense round").tooltip("Delete the saved design with this name")

            ui.label("Columns: tick to show; the arrows set the order; digits after the point (blank: automatic)") \
                .classes("text-xs font-medium text-grey-8 mt-1")
            if reg is not M.BY_KEY:
                ui.select({"": "Off: one row per dataset and model", **{k: f"Datasets × models: {c.label}"
                                                                        for k, c in reg.items() if c.fmt != "text"}},
                          value=design.pivot, label="Layout",
                          on_change=lambda e: (setattr(design, "pivot", e.value or ""), update_preview())) \
                    .props("dense").classes("w-full").tooltip("Datasets × models: one table per value, datasets as "
                                                            "rows and models as columns (the usual paper table)")
            chosen = list(design.columns)
            others = [k for k in reg if k not in chosen]
            for idx, key in enumerate(chosen + others):
                m = reg[key]
                on = key in chosen
                with ui.row().classes("w-full items-center no-wrap gap-1"):
                    ui.checkbox(m.label, value=on, on_change=lambda e, k=key: toggle(k, e.value)) \
                        .props("dense size=xs").classes("text-xs grow").tooltip(m.help or m.label)
                    if on:
                        ui.button(icon="arrow_upward", on_click=lambda k=key: move(k, -1)) \
                            .props("flat dense round size=xs").set_enabled(idx > 0)
                        ui.button(icon="arrow_downward", on_click=lambda k=key: move(k, 1)) \
                            .props("flat dense round size=xs").set_enabled(idx < len(chosen) - 1)
                        if m.fmt not in ("text", "secs"):
                            ui.number(value=design.decimals.get(key), min=0, max=12, step=1, format="%.0f",
                                      on_change=lambda e, k=key: set_dec(k, e.value)) \
                                .props("dense borderless hide-bottom-space").classes("w-12 text-xs") \
                                .tooltip("Digits after the point")
            if reg is M.BY_KEY:
                ui.label("Rows under the table (for every shown column)") \
                    .classes("text-xs font-medium text-grey-8 mt-2")
                with ui.row().classes("gap-2"):
                    for how, lab in AGG_LABELS.items():
                        ui.checkbox(lab, value=any(a.get(how) for a in design.aggs.values()),
                                    on_change=lambda e, h=how: set_agg(h, e.value)).props("dense size=xs") \
                            .classes("text-xs")
            with ui.row().classes("gap-3 mt-1"):
                ui.checkbox("Bold the best value", value=design.bold_best,
                            on_change=lambda e: (setattr(design, "bold_best", e.value), update_preview())) \
                    .props("dense size=xs").classes("text-xs")
                ui.checkbox("Transpose (metrics as rows)", value=design.transpose,
                            on_change=lambda e: (setattr(design, "transpose", e.value), update_preview())) \
                    .props("dense size=xs").classes("text-xs")
            ui.label("LaTeX").classes("text-xs font-medium text-grey-8 mt-2")
            ui.input("Caption", value=design.caption,
                     on_change=lambda e: (setattr(design, "caption", e.value or ""), update_preview())) \
                .props("dense").classes("w-full")
            with ui.row().classes("w-full items-center gap-2"):
                ui.input("Label", value=design.label,
                         on_change=lambda e: (setattr(design, "label", e.value or ""), update_preview())) \
                    .props("dense").classes("w-36")
                ui.select(list(T.SIZES), value=design.size, label="Font size",
                          on_change=lambda e: (setattr(design, "size", e.value), update_preview())) \
                    .props("dense").classes("w-32")
                ui.number("Column gap (pt)", value=design.colsep_pt, min=0, max=30, step=0.5,
                          on_change=lambda e: (setattr(design, "colsep_pt", float(e.value or 6)), update_preview())) \
                    .props("dense").classes("w-28")
            with ui.row().classes("w-full items-center gap-3"):
                ui.checkbox("Fit to text width", value=design.fit_width,
                            on_change=lambda e: (setattr(design, "fit_width", e.value), update_preview())) \
                    .props("dense size=xs").classes("text-xs")
                ui.checkbox("booktabs rules", value=design.booktabs,
                            on_change=lambda e: (setattr(design, "booktabs", e.value), update_preview())) \
                    .props("dense size=xs").classes("text-xs")
                ui.input("Placement", value=design.placement,
                         on_change=lambda e: (setattr(design, "placement", e.value or "t"), update_preview())) \
                    .props("dense").classes("w-20")

        def load(d: T.TableDesign):
            for k, v in d.to_dict().items():
                setattr(design, k, v)
            design.clean(reg)
            controls.refresh()
            update_preview()

        def toggle(key, on):
            cols = [k for k in design.columns if k != key] + ([key] if on else [])
            design.columns = cols
            controls.refresh()
            update_preview()

        def move(key, step):
            cols = list(design.columns)
            i = cols.index(key)
            j = max(0, min(len(cols) - 1, i + step))
            cols[i], cols[j] = cols[j], cols[i]
            design.columns = cols
            controls.refresh()
            update_preview()

        def set_dec(key, value):
            if value is None or value == "":
                design.decimals.pop(key, None)
            else:
                design.decimals[key] = int(value)
            update_preview()

        def set_agg(how, on):
            for k in M.BY_KEY:
                a = dict(design.aggs.get(k, {}))
                a[how] = bool(on)
                design.aggs[k] = a
            design.clean(reg)
            update_preview()

        with left:
            controls()
        update_preview()
    dialog.open()
