"""Figure export with presets: any plot as a paper-ready PNG or SVG of a set size, resolution and font size.

The plot is drawn again off screen at the asked size (width x height in inches at 96 px per inch) with its fonts
scaled to the asked point size, a light background, and no zoom buttons; the image comes back to Python and is
written to ``<output folder>/figures/``. Presets (paper single / double column, slide, poster) and the user's
own (saved by name in ``~/.gpplus_gui/figure_presets.json``) fill the size fields.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .paths import CONFIG_DIR
from typing import Callable, Optional

from nicegui import ui


@dataclass
class FigPreset:
    name: str
    width_in: float
    height_in: float
    dpi: int = 300
    font_pt: float = 8.0
    fmt: str = "png"  # png / svg
    background: str = "#ffffff"  # or "transparent"


BUILT_IN = [
    FigPreset("Paper, single column", 3.5, 2.6, 300, 8.0),
    FigPreset("Paper, double column", 7.0, 3.2, 300, 9.0),
    FigPreset("Slide (16:9)", 10.0, 5.6, 150, 16.0),
    FigPreset("Poster panel", 12.0, 8.0, 200, 20.0),
    FigPreset("Screen (as shown)", 8.0, 5.0, 96, 12.0),
]


def _store() -> Path:
    return CONFIG_DIR / "figure_presets.json"


def load_presets(path: Optional[Path] = None) -> list[FigPreset]:
    try:
        raw = json.loads((path or _store()).read_text(encoding="utf-8"))
        own = [FigPreset(**{k: v for k, v in d.items() if k in FigPreset.__dataclass_fields__}) for d in raw]
    except (OSError, ValueError, TypeError):
        own = []
    return BUILT_IN + own


def save_preset(p: FigPreset, path: Optional[Path] = None) -> None:
    path = path or _store()
    own = [x for x in load_presets(path)[len(BUILT_IN):] if x.name != p.name] + [p]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(x) for x in own], indent=2), encoding="utf-8")


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "figure"


def decode(result: str, fmt: str) -> bytes:
    """The browser's answer (a data URL for PNG, the SVG text for SVG) as file bytes."""
    if fmt == "svg":
        return result.encode("utf-8")
    return base64.b64decode(result.split(",", 1)[1])


# Draws the chart again in a hidden div at the asked size; fonts scaled, toolbox / zoom removed, light background.
FIG_JS = """<script>
window.gpExportFigure = async function (id, cfg) {
  const el = getElement(id); if (!el || !el.chart) return null;
  let echarts; try { echarts = (await import('nicegui-echart')).echarts; } catch (e) { return null; }
  const opt = el.chart.getOption();
  const k = (cfg.font_pt * 96 / 72) / 12;
  const walk = (o) => { if (Array.isArray(o)) { o.forEach(walk); return; }
    if (o && typeof o === 'object') { for (const key of Object.keys(o)) {
      if ((key === 'fontSize' || key === 'nameGap') && typeof o[key] === 'number') o[key] = o[key] * k;
      else walk(o[key]); } } };
  // margins in pixels follow the font size, so titles and axis names keep their room
  for (const g of [].concat(opt.grid || [])) for (const side of ['left', 'right', 'top', 'bottom'])
    if (typeof g[side] === 'number') g[side] = Math.round(g[side] * Math.max(k, 0.6));
  walk(opt); delete opt.toolbox; delete opt.dataZoom; opt.animation = false;
  opt.backgroundColor = cfg.background;
  const w = Math.round(cfg.width_in * 96), h = Math.round(cfg.height_in * 96);
  const div = document.createElement('div');
  div.style.cssText = `position:fixed;left:-20000px;top:0;width:${w}px;height:${h}px`;
  document.body.appendChild(div);
  const inst = echarts.init(div, null, {renderer: cfg.fmt === 'svg' ? 'svg' : 'canvas', width: w, height: h,
                                        devicePixelRatio: cfg.dpi / 96});
  inst.setOption(opt);
  const out = cfg.fmt === 'svg' ? inst.renderToSVGString()
                                : inst.getDataURL({type: 'png', pixelRatio: cfg.dpi / 96,
                                                   backgroundColor: cfg.background});
  inst.dispose(); div.remove();
  return out;
};
</script>"""


def export_dialog(chart: ui.echart, title: str, out_dir: Path, log: Callable[[str], None] = print) -> None:
    presets = load_presets()
    cur = asdict(presets[0])
    cur["name"] = title
    with ui.dialog() as dialog, ui.card().style("width: min(30rem, 94vw); max-width: 94vw"):
        ui.label(f"Export figure: {title}").classes("text-base font-medium")
        ui.label("Drawn again at this size, with fonts at this point size and a light background, then saved in "
                 "the output folder's figures subfolder.").classes("text-xs text-grey-7")
        pick = ui.select({p.name: p.name for p in presets}, value=presets[0].name, label="Preset").classes("w-full")
        with ui.row().classes("w-full gap-2 no-wrap"):
            w = ui.number("Width (in)", value=cur["width_in"], min=0.5, max=40, step=0.1).classes("w-24")
            h = ui.number("Height (in)", value=cur["height_in"], min=0.5, max=40, step=0.1).classes("w-24")
            dpi = ui.number("DPI", value=cur["dpi"], min=50, max=1200, step=50).classes("w-20")
            font = ui.number("Font (pt)", value=cur["font_pt"], min=4, max=48, step=0.5).classes("w-24")
        with ui.row().classes("w-full gap-3 items-center"):
            fmt = ui.toggle({"png": "PNG", "svg": "SVG"}, value="png").props("dense no-caps")
            bg = ui.toggle({"#ffffff": "White", "transparent": "Transparent"}, value="#ffffff").props("dense no-caps")
        name = ui.input("File name", value=safe_name(title)).classes("w-full")
        px = ui.label().classes("text-xs text-grey-7")

        def show_px():
            try:
                px.text = (f"{round(float(w.value) * float(dpi.value))} × {round(float(h.value) * float(dpi.value))} "
                           f"pixels" if fmt.value == "png" else "vector (sizes in the file are in points)")
            except (TypeError, ValueError):
                px.text = ""
        for el in (w, h, dpi, fmt):
            el.on_value_change(lambda _: show_px())
        show_px()

        def use(n):
            p = next((x for x in presets if x.name == n), None)
            if p:
                w.value, h.value, dpi.value, font.value, fmt.value, bg.value = (p.width_in, p.height_in, p.dpi,
                                                                                p.font_pt, p.fmt, p.background)
        pick.on_value_change(lambda e: use(e.value))

        def cfg() -> dict:
            return {"width_in": float(w.value), "height_in": float(h.value), "dpi": int(dpi.value),
                    "font_pt": float(font.value), "fmt": fmt.value, "background": bg.value}

        async def go():
            c = cfg()
            try:
                result = await ui.run_javascript(f"gpExportFigure({chart.id}, {json.dumps(c)})", timeout=30)
            except Exception as exc:  # noqa: BLE001
                ui.notify(f"Export failed: {exc}", type="negative")
                return
            if not result:
                ui.notify("The plot could not be drawn for export.", type="negative")
                return
            folder = Path(out_dir) / "figures"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{safe_name(name.value)}.{c['fmt']}"
            path.write_bytes(decode(result, c["fmt"]))
            log(f"Saved figure {path}")
            ui.notify(f"Saved {path}", type="positive")
            dialog.close()

        def keep():
            p = FigPreset(name=f"My preset ({cfg()['width_in']:g} × {cfg()['height_in']:g} in)", **cfg())
            save_preset(p)
            ui.notify(f"Saved preset: {p.name}")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Save as preset", icon="bookmark_add", on_click=keep).props("flat dense no-caps")
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Export", icon="file_download", on_click=go)
    dialog.open()
