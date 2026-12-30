"""Shared by the main page's modules (app.py and page_*.py): imports, singletons, constants, styles and
small helpers. ``from .pagecommon import *`` gives a module all of them (private names too, via __all__).
"""

from __future__ import annotations

import html
import json
import time
import math
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
from nicegui import app, ui

from . import (benchmark, experiment, chartzoom, filepicker, dataviews, hyper, folds, livetrace, metrics, multirun, plotstyle, overlay, runarchive, runenv, study,
               summary, updates,
               synthetic, trainlayout, trainviz, warmup)
from .uiprefs import CHOICES, CODE_WIDTHS, CONSOLE_BAR, TEXT_SIZES, UiPrefs
from . import help as H
from . import shell
from . import figexport
from .history import History
from . import capabilities as caps
from . import kfnotes


class _Lazy:
    """A module imported on first use (``adapter`` pulls in torch and GP+: seconds at start-up)."""

    def __init__(self, name: str):
        self._name, self._mod = name, None

    def __getattr__(self, attr):
        if self._mod is None:
            import importlib

            self._mod = importlib.import_module(self._name)
        return getattr(self._mod, attr)


adapter = _Lazy("gpplus_gui.adapter")
from . import support
from .session import Session
from .benchpage import BenchmarkPage
from .studypage import StudyPage
from .settings import SETTINGS, VERBOSITY, find_bench_repo, is_bench_repo
from .runfile import SUFFIX as RUN_SUFFIX, GPRun, OutputView, add_json, fold_of, script_runs
from .data import categorical_warnings, column_summary, excel_sheets, histogram
from .preprocess import advice, transform_column
from .transforms import PARAM_HELP, TRANSFORMS, default_params, param_range
from .composer import KernelComposer, equation_html
from .numfield import number_field
from .runner import ScriptRunner
from .spec import (BACKENDS, DEVICES, DTYPES, KERNELS, LIKELIHOODS, MEANS, OBJECTIVE_SHORT, OBJECTIVES, OPTIMIZERS,
                   ROLE_LABELS,
                   X_SCALINGS,
                   Y_SCALINGS, KernelSpec, ModelSpec, PreprocessSpec, TrainSpec, default_workers, workers_formula)
from .state import AppState
from .viz import Column, matrix_svg, split_colours

ROLE_COLORS = {"continuous": "primary", "categorical": "purple", "source": "teal", "output": "orange",
               "split": "brown", "ignore": "grey"}
MAX_CARDS = 40
MAX_HEATMAP_POINTS = 150

STATE = AppState()
RUNNER = ScriptRunner()
BENCH = benchmark.BenchmarkRunner()
STUDY = study.StudyRunner()
SESSION = Session()
NOTICES: list[tuple[str, str, str]] = []  # (time, kind, text): errors and warnings of this app run (status bar bell)
RECORDINGS = {"full": "Full", "light": "Light", "off": "Off"}  # Trainer setup > Recording (TrainSpec.recording)
RESTORE_NOTES: list[str] = []  # filled by launch() when the last session was restored
RESTART_REQUESTED = False  # set by the Restart button; launch() then exits so the supervisor starts the app again


# The console's Verbose menu (Settings also has "info").
VERBOSE_MENU = {"silent": "0 · Silent", "warnings": "1 · Warnings only", "progress": "2 · Progress (per restart)",
                "debug": "3 · Everything (per iteration)"}

# The builder's three sections. Each step on the left has a view on the right (and back).
SECTIONS = {
    "data": {"title": "1. Data", "icon": "table_view", "color": "blue-8",
             "steps": {"load": "Load", "vars": "Variables", "prep": "Preprocessing"},
             "views": {"data": ("Data", "table_chart"), "prep": ("Preprocessing", "tune")}},
    "gp": {"title": "2. GP setup", "icon": "hub", "color": "deep-purple-6",
           "steps": {"kernel": "Kernel", "model": "Mean and likelihood", "hyper": "Inits, priors & constraints"},
           "views": {"cov": ("Covariance", "grid_on"), "model": ("Model structure", "account_tree"),
                     "hyper": ("Inits, priors & constraints", "stacked_line_chart")}},
    "trainer": {"title": "3. Trainer setup", "icon": "model_training", "color": "teal-8",
                "steps": {"optim": "Optimizer", "loss": "Loss", "run": "Train and export"},
                "views": {"train": ("Training", "insights")}},
}
STEP_VIEW = {"load": "data", "vars": "data", "prep": "prep", "kernel": "cov", "model": "model", "hyper": "hyper",
             "optim": "train", "loss": "train", "run": "train"}
VIEW_STEP = {"data": "load", "prep": "prep", "cov": "kernel", "model": "model", "hyper": "hyper", "train": "optim"}
VIEW_SECTION = {v: sec for sec, d in SECTIONS.items() for v in d["views"]}
STEP_SECTION = {st: sec for sec, d in SECTIONS.items() for st in d["steps"]}
HYPER_COLORS = {"init": "#4f6fd9", "prior": "#d9534f", "start": "#222222"}

# Page-wide styles. --gp-top is the header's height and --gp-bar the experiment bar's, so the panels
# below fill the window exactly (no page scrollbar; each panel scrolls on its own).
STYLE = """<style>
:root{--gp-top:48px;--gp-bar:46px}
.nicegui-content{padding:0}
.q-btn{text-transform:none}
.gp-header{height:var(--gp-top)}
.gp-header .q-btn{font-size:13px}
.gp-header .q-btn__content{flex-wrap:nowrap;white-space:nowrap}
@layer theme {  /* the first layer: its !important wins over Quasar's .block { display: block !important } */
  @media (max-width:1400px){.gp-header .q-btn .q-icon + .block{display:none !important}}
}
@media (max-width:1400px){.gp-header .q-btn-group .q-btn{padding:0 6px;font-size:12px}}
.q-stepper__tab{padding:6px 14px}
.q-stepper--vertical{padding:6px 0}
.q-stepper--vertical .q-stepper__step-inner{padding:0 12px 10px 40px}
.gp-steps .q-tab{min-height:32px;padding:0 10px}
.gp-sections .q-tab{min-height:36px;padding:0 14px}
.gp-section{border:1px solid #e2e8f0;background:white}
.gp-soft{background:#fafafa}
.gp-soft2{background:#eeeeee}
.gp-views .q-tab{min-height:30px}
.gp-bar{height:var(--gp-bar);border-bottom:1px solid #e2e8f0;background:#f8fafc}
.gp-chip{max-width:30%;min-width:0;cursor:pointer;border-radius:6px;padding:2px 8px;border:1px solid #e2e8f0;
  background:white;transition:border-color .15s}
.gp-chip:hover{border-color:#94a3b8}
.gp-chip .gp-chip-text{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:12.5px}
.gp-status{font-size:12.5px;white-space:nowrap}
.gp-console-head{height:38px;min-height:38px}
.gp-console-head .q-field--dense .q-field__control{min-height:28px;height:28px}
.gp-console-head .q-field--dense .q-field__native{min-height:28px;padding:0}
.gp-bar .q-btn__content{flex-wrap:nowrap;white-space:nowrap}
@media (max-width:1350px){.gp-bar .gp-wide-label .q-btn__content>.block{display:none}}
.q-expansion-item .q-item{min-height:36px;padding:2px 8px}
.q-expansion-item .q-item__section--avatar{min-width:32px}
.gp-console-right .gp-console-head{flex-wrap:wrap;height:auto}
.gp-console-thin .gp-console-head>*:not(:first-child){display:none}
.gp-console-thin .q-log,.gp-console-thin .nicegui-log{display:none}
.gp-plot-grid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:.5rem;width:100%}
.gp-outlines .gp-plot-cell{border:1px solid #e0e0e0;border-radius:6px;padding:2px}
.gp-plot-cell{position:relative}
.gp-rs{position:absolute;z-index:3;opacity:0;transition:opacity .15s}
.gp-plot-cell:hover>.gp-rs,.gp-resizing>.gp-rs{opacity:1}
.gp-rs::after{content:'';position:absolute;border-radius:2px;background:#94a3b8}
.gp-rs:hover::after,.gp-resizing>.gp-rs::after{background:#4f6fd9}
.gp-rs-x{top:0;right:-7px;width:10px;height:100%;cursor:col-resize}
.gp-rs-x::after{left:4px;top:calc(50% - 20px);width:3px;height:40px}
.gp-rs-y{left:0;bottom:-7px;height:10px;width:100%;cursor:row-resize}
.gp-rs-y::after{top:4px;left:calc(50% - 20px);height:3px;width:40px}
.gp-resizing{outline:2px dashed #4f6fd9!important}
.gp-last-line{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-family:monospace;font-size:11.5px}
</style>"""

# The Training view's plots can be dragged to reorder them. A drag that starts inside a chart, below its title strip,
# zooms (box zoom) or pans the chart instead: the plot stops being draggable until the mouse button is released.
# Each plot also has two resize handles: its right edge (width, snapped to the 12-column grid; a plot beside it on
# the same row gives or takes the same columns) and its bottom edge (height in pixels). The chart redraws at the new
# size as the edge moves (NiceGUI's echart watches its size); on release the cell sends "gp-resize" with the new size
# to Python, which saves it. Double-clicking a handle sends a reset of that size.
PLOT_GRID_JS = """<script>
(() => {
  if (window.__gpPlotGrid) return;
  window.__gpPlotGrid = true;
  const TITLE_STRIP = 32;  // px at the top of a plot that still drag it to reorder
  const MIN_H = %d, MAX_H = %d;
  let drag = null;
  const hold = (cell) => {
    if (cell && cell.getAttribute('draggable') === 'true') {
      cell.setAttribute('draggable', 'false'); cell.dataset.gpHeld = '1';
    }
  };
  const spanOf = (cell) => parseInt(((cell.style.gridColumn || '').match(/span\\s+(\\d+)/) || [])[1] || '12');
  const shown = (el) => el && el.classList.contains('gp-plot-cell') && el.offsetParent !== null;
  document.addEventListener('mousedown', (ev) => {
    const cell = ev.target.closest && ev.target.closest('.gp-plot-cell');
    if (!cell) return;
    const h = ev.target.closest('.gp-rs');
    if (!h) {
      if (ev.target.tagName === 'CANVAS' && ev.clientY - cell.getBoundingClientRect().top > TITLE_STRIP) hold(cell);
      return;
    }
    ev.preventDefault(); ev.stopPropagation();
    hold(cell);
    const grid = cell.parentElement, gap = parseFloat(getComputedStyle(grid).columnGap) || 0;
    let next = cell.nextElementSibling;
    while (next && !shown(next)) next = next.nextElementSibling;
    const top = cell.getBoundingClientRect().top;
    if (next && Math.abs(next.getBoundingClientRect().top - top) > 2) next = null;  // not on the same row
    const chart = cell.querySelector('.gp-chart');
    drag = {cell, next, chart, axis: h.dataset.axis, x0: ev.clientX, y0: ev.clientY,
            unit: (grid.clientWidth - 11 * gap) / 12 + gap, span0: spanOf(cell), nspan0: next ? spanOf(next) : 0,
            h0: chart ? chart.offsetHeight : 0};
    drag.span = drag.span0; drag.nspan = drag.nspan0; drag.height = drag.h0;
    document.body.style.cursor = drag.axis === 'x' ? 'col-resize' : 'row-resize';
    cell.classList.add('gp-resizing');
  }, true);
  document.addEventListener('mousemove', (ev) => {
    if (!drag) return;
    ev.preventDefault();
    if (drag.axis === 'x') {
      const total = drag.span0 + drag.nspan0;
      let s = drag.span0 + Math.round((ev.clientX - drag.x0) / drag.unit);
      s = Math.max(1, Math.min(drag.next ? total - 1 : 12, s));
      drag.span = s; drag.cell.style.gridColumn = 'span ' + s;
      if (drag.next) { drag.nspan = total - s; drag.next.style.gridColumn = 'span ' + drag.nspan; }
    } else if (drag.chart) {
      drag.height = Math.max(MIN_H, Math.min(MAX_H, Math.round(drag.h0 + ev.clientY - drag.y0)));
      drag.chart.style.height = drag.height + 'px';
    }
  }, true);
  document.addEventListener('mouseup', () => {
    document.querySelectorAll('.gp-plot-cell[data-gp-held]').forEach((c) => {
      c.setAttribute('draggable', 'true'); delete c.dataset.gpHeld;
    });
    if (!drag) return;
    const d = drag; drag = null;
    document.body.style.cursor = ''; d.cell.classList.remove('gp-resizing');
    if (d.axis === 'x' && d.span !== d.span0) {
      d.cell.dispatchEvent(new CustomEvent('gp-resize', {detail: {axis: 'x', span: d.span,
        next_key: d.next ? d.next.dataset.plotKey : null, next_span: d.nspan}}));
    } else if (d.axis === 'y' && d.height !== d.h0) {
      d.cell.dispatchEvent(new CustomEvent('gp-resize', {detail: {axis: 'y', height: d.height}}));
    }
  }, true);
  document.addEventListener('dblclick', (ev) => {
    const h = ev.target.closest && ev.target.closest('.gp-rs');
    if (!h) return;
    h.closest('.gp-plot-cell').dispatchEvent(new CustomEvent('gp-resize', {detail: {axis: h.dataset.axis, reset: true}}));
  }, true);
})();
</script>""" % (trainlayout.MIN_HEIGHT, trainlayout.MAX_HEIGHT)

# Settings > Layout > Density: compact
COMPACT_CSS = """<style>
.q-tab{min-height:28px!important;padding:0 8px!important}
.q-stepper__tab{padding:2px 10px!important}
.q-stepper--vertical .q-stepper__step-inner{padding:0 8px 6px 34px!important}
.q-field--dense .q-field__control,.q-field--dense .q-field__marginal{height:34px;min-height:34px}
.q-expansion-item .q-item{min-height:30px!important}
.nicegui-column{gap:.5rem}
.q-card{padding:8px}
</style>"""


def text_size_css(percent: int) -> str:
    """Settings > Layout > Text size: scales Quasar's 14 px body text and every rem-based size."""
    return f"<style>html{{font-size:{16 * percent / 100:.2f}px}}body{{font-size:{14 * percent / 100:.2f}px}}</style>"


# Trainer setup > Loss: what each objective is (shown under the choice)
LOSS_HELP = {
    "mle": "log p(y | θ) = −½ yᵀK⁻¹y − ½ log|K| − (n/2) log 2π, with K = k(X, X) + noise. GP+'s default; any priors "
           "set are left out.",
    "map": "log p(y | θ) + Σ log p(θ): the marginal likelihood plus the log density of each prior below "
           "(the posterior mode of the hyperparameters).",
    "loo": "L_PL = Σᵢ ln p(yᵢ | x, y₋ᵢ, θ) = Σᵢ ½[ln [C⁻¹]ᵢᵢ − ([C⁻¹(y − m)]ᵢ)² / [C⁻¹]ᵢᵢ] − (n/2) ln 2π, "
           "C = K + noise: the leave-one-out log pseudo-likelihood (Rasmussen & Williams, "
           "Gaussian Processes for Machine Learning, Sec. 5.4.2); the cross-entropy of the data under the leave-one-out "
           "predictive Gaussians "
           "(each point predicted from the others), in closed form from K⁻¹ (Sundararajan & Keerthi 2001; "
           "gpytorch LeaveOneOutPseudoLikelihood). The same loss as GP+ (LOO) in the GP-vs-TabPFN paper "
           "(loss_type=\"loo\" in its GP+). Targets predictive quality rather than evidence. Priors, if set, "
           "are added as in MAP.",
    "kflow": "ρ = 1 − [(y_s − m_s)ᵀ K_s⁻¹ (y_s − m_s)] / [(y − m)ᵀ K⁻¹ (y − m)] (paper Eq. 5; Owhadi & Yoo kernel "
             "flows), K the prior kernel matrix, averaged over fixed random subsets s (below), so L-BFGS sees the same "
             "objective every step. Small ρ: half the points explain the data almost as well as all of them. ρ does "
             "not change when K is scaled and ignores the noise, so it cannot set the output scale or noise level and "
             "gives no uncertainty calibration of its own: the paper pairs it with a likelihood (next option). "
             "Priors, if set, are added. " + kfnotes.EXPERIMENTAL_NOTE + " " + kfnotes.VARIANT_NOTE,
    "kflow_mle": "log p(y | θ) − λ·ρ: the marginal likelihood (per point, priors included) with the kernel flow ρ "
                 "as a penalty, like the paper's nll_kf loss. The likelihood sets the scale and noise and keeps the "
                 "uncertainty calibrated; ρ favours kernels that generalize from half the data. "
                 + kfnotes.EXPERIMENTAL_NOTE,
    "kl": "Not offered: for an exact GP, minimizing KL(data ‖ model) over the training points is maximum likelihood "
          "again (they differ by a constant), so it would only duplicate MLE. A KL term between posterior and prior "
          "belongs to variational / sparse GPs (the ELBO), which GP+'s exact GPR does not have.",
}

DEFAULT_HTML = ' <span style="color:#9e9e9e">(default)</span>'
DEFAULT_PROPS = "options-html display-value-html"  # lets option labels carry the grey "(default)" tag


def with_default(options: dict, default) -> dict:
    """Option labels for a dropdown, with a light grey "(default)" after the GP+ / GUI default."""

    return {k: html.escape(str(v)) + (DEFAULT_HTML if k == default else "") for k, v in options.items()}


def _bar_chart(centres, counts, title: str, color: str = "#4f6fd9", height: str = "h-40") -> ui.echart:
    return ui.echart(chartzoom.add_zoom({
        "title": {"text": title, "textStyle": {"fontSize": 12, "fontWeight": "normal"}, "left": "center"},
        "grid": {"left": 40, "right": 10, "top": 28, "bottom": 24},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": [f"{c:.3g}" for c in centres], "axisLabel": {"fontSize": 9}},
        "yAxis": {"type": "value", "axisLabel": {"fontSize": 9}},
        "series": [{"type": "bar", "data": counts, "itemStyle": {"color": color}, "barCategoryGap": "5%"}],
        "animation": False,
    }, {"right": 4, "itemSize": 10, "itemGap": 6})).classes(f"w-full {height}")


def _compare_chart(categories, series, share: bool, levels: bool = False, height: str = "h-32") -> ui.echart:
    """One subset: plain bars. Several: an outlined, lightly filled step histogram per subset, on shared bins,
    or bars side by side for category levels (``levels``)."""
    many = len(series) > 1

    def one(name, data, colour):
        if not many or levels:
            return {"type": "bar", "name": name, "data": data, "barCategoryGap": "5%", "itemStyle": {"color": colour}}
        return {"type": "line", "name": name, "data": data, "step": "middle", "symbol": "none",
                "lineStyle": {"color": colour, "width": 2}, "itemStyle": {"color": colour},
                "areaStyle": {"color": colour, "opacity": 0.1}}

    return ui.echart({
        "grid": {"left": 40, "right": 10, "top": 14, "bottom": 24},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": list(categories), "axisLabel": {"fontSize": 9}},
        "yAxis": {"type": "value", "name": "%" if share else "", "nameGap": 4,
                  "nameTextStyle": {"fontSize": 9}, "axisLabel": {"fontSize": 9}},
        "series": [one(*s) for s in series],
        "animation": False,
    }).classes(f"w-full {height}")


# Night mode: Quasar's dark theme for the page; plots, matrix pictures and the kernel builder keep a light panel
# (their colours are chosen for a white background, and downloaded figures stay light).
DARK_CSS = """<style>
/* plots and pictures: shown inverted (hues kept) so they follow the dark theme; exports use the canvas, so they
   stay light */
.body--dark .nicegui-echart > div, .body--dark .nicegui-html svg { filter: invert(0.9) hue-rotate(180deg); }
.body--dark .cm-editor { filter: invert(0.9) hue-rotate(180deg); }
/* light backgrounds set in the layout */
.body--dark .gp-soft { background: #1d1f23; }
.body--dark .gp-soft2 { background: #2a2d33; }
.body--dark .gp-section { background: #1d1d1d; border-color: #3a3f47; }
.body--dark .gp-bar { background: #181a1d; border-color: #3a3f47; }
.body--dark .gp-chip { background: #23262b; border-color: #3a3f47; color: #e5e7eb; }
.body--dark .gp-outlines .gp-plot-cell { border-color: #3a3f47; }
.body--dark .q-card, .body--dark .q-menu, .body--dark .q-dialog .q-card { background: #1f2227; }
.body--dark .kc-box { background: #1b1f27; border-color: #4b5563; }
.body--dark .kc-box.kc-over { background: #1e2a3d; }
.body--dark .kc-eq, .body--dark .kc-eq .katex { color: #e5e7eb; }
.body--dark .kc-group { color: #aeb4bd; }
.body--dark .gp-notice { background: #1e2a3d !important; border-color: #33415c !important; color: #e5e7eb; }
.body--dark .gp-wip { background: #3a2a12 !important; border-color: #8a5a1a !important; color: #f5e6cc; }
/* muted text and the section colours, brighter on dark. Quasar's colour classes are !important inside a cascade
   layer, so these sit in the first declared layer ("theme"), whose !important wins over later layers. */
@layer theme {
  .body--dark .text-grey-5, .body--dark .text-grey-6 { color: #9aa1ab !important; }
  .body--dark .text-grey-7, .body--dark .text-grey-8, .body--dark .text-grey-9 { color: #c4c9d1 !important; }
  .body--dark .q-tab .text-dark, .body--dark .gp-chip .text-dark { color: #c4c9d1 !important; }
  .body--dark .text-blue-8 { color: #7fb3ff !important; }
  .body--dark .text-deep-purple-6 { color: #b39ddb !important; }
  .body--dark .text-teal-8 { color: #4fd1c5 !important; }
  .body--dark .text-primary { color: #7fb3ff !important; }
  .body--dark .gp-notice .text-grey-9 { color: #e5e7eb !important; }
  .body--dark .gp-wip .text-grey-9 { color: #f5e6cc !important; }
  .body--dark .q-expansion-item__toggle-icon { color: #aeb4bd !important; }
}
.body--dark .gp-howto .q-expansion-item__content { color: #e5e7eb; }
.body--dark .q-tooltip { background: #374151; color: #f3f4f6; }
.body--dark .q-table__card, .body--dark .q-table { background: #1f2227; color: #e5e7eb; }
.body--dark .q-uploader { background: #1f2227; }
.body--dark code, .body--dark pre { background: #2a2e35; color: #e5e7eb; }
</style>"""

class StepPanels:
    """Stand-in for a section's step tabs when the steps are stacked dropdowns: ``value`` is the current step,
    ``set_value`` opens that step's dropdown (the others stay as they are)."""

    def __init__(self) -> None:
        self.value: Optional[str] = None
        self.exps: dict = {}

    def set_value(self, key: str) -> None:
        self.value = key
        exp = self.exps.get(key)
        if exp is not None and not exp.value:
            exp.set_value(True)


_fold_of = fold_of


def _plot_height(span: int) -> str:
    """Taller charts when they are wide, smaller ones in narrow cells."""
    return "h-96" if span >= 8 else "h-72" if span >= 4 else "h-60"


def _secs(v) -> str:
    """Seconds as '0.84 s', '12.3 s' or '3 min 05 s' ('-' when unknown)."""
    if v is None:
        return "-"
    v = float(v)
    if v < 10:
        return f"{v:.2f} s"
    if v < 120:
        return f"{v:.1f} s"
    return f"{int(v // 60)} min {int(round(v % 60)):02d} s"


# ---------------------------------------------------------------------------- upstream checks (background thread)
UPSTREAM: dict[str, Optional[dict]] = {}  # snapshot label -> remote_status result (None: nothing to say)
_UPSTREAM_THREAD = None


def start_upstream_checks() -> None:
    """Ask each checkout's upstream for newer commits now and every few hours (Settings > Runs), off the UI thread."""
    global _UPSTREAM_THREAD
    import threading

    if _UPSTREAM_THREAD is not None:
        return

    def loop():
        while True:
            if SETTINGS.check_upstream:
                for snap in updates.SNAPSHOTS:
                    try:
                        UPSTREAM[snap.label] = updates.remote_status(snap)
                    except Exception:  # noqa: BLE001  (offline, no git: stay quiet)
                        UPSTREAM[snap.label] = None
            else:
                UPSTREAM.clear()
            time.sleep(max(0.25, float(SETTINGS.check_upstream_hours)) * 3600)

    _UPSTREAM_THREAD = threading.Thread(target=loop, daemon=True, name="gpplus-gui-upstream")
    _UPSTREAM_THREAD.start()


def can_restart() -> bool:
    """True when the app runs under the gpplus-gui supervisor, which starts it again after a restart."""
    import os

    from .__main__ import CHILD_ENV

    return os.environ.get(CHILD_ENV) == "1"


def restart_app() -> None:
    """Save the session and close the app; the supervisor starts it again with the current code."""
    global RESTART_REQUESTED
    SESSION.save(STATE, force=True)  # even with "restore session" off: the restart reopens it
    RESTART_REQUESTED = True
    ui.notify("Restarting with the current code...", type="info")
    ui.timer(0.3, app.shutdown, once=True)  # let the notice reach the page first


updates.take_snapshots()  # what this process loaded: the "!" on Restart compares the disk with it




__all__ = [n for n in dir() if not n.startswith('__')]  # the page modules import everything
