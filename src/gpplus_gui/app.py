"""The GP+ GUI window.

Layout
------
* Left: the builder, three linked sections, each with its own steps:
  1. Data (load, variables, preprocessing), 2. GP setup (kernel, mean and likelihood,
  initializations and priors), 3. Trainer setup (optimizer, train and export).
* Right top: the views of the same three sections (data, preprocessing | covariance, model
  structure, inits and priors | training). Picking a section or step on one side shows it on the other.
* Right bottom: the console, showing GUI messages and the output of the running script.
* Code drawer (toggle in the header): the single Python script your choices produce.
  You can edit it and run your edited version.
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

from . import (adapter, benchmark, experiment, chartzoom, filepicker, dataviews, hyper, folds, livetrace, metrics, multirun, plotstyle, overlay, runarchive, runenv, study,
               summary, updates,
               synthetic, trainlayout, trainviz, warmup)
from .uiprefs import CHOICES, CODE_WIDTHS, CONSOLE_BAR, TEXT_SIZES, UiPrefs
from . import help as H
from . import shell
from . import figexport
from .history import History
from . import capabilities as caps
from . import kflow
from . import support
from .session import Session
from .benchpage import BenchmarkPage
from .studypage import StudyPage
from .settings import SETTINGS, VERBOSITY, find_bench_repo, is_bench_repo
from .runfile import SUFFIX as RUN_SUFFIX, GPRun, add_json, fold_of, script_runs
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
@media (max-width:1400px){.gp-header .q-btn .q-icon + .block{display:none}}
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
             "Priors, if set, are added. " + kflow.EXPERIMENTAL_NOTE + " " + kflow.VARIANT_NOTE,
    "kflow_mle": "log p(y | θ) − λ·ρ: the marginal likelihood (per point, priors included) with the kernel flow ρ "
                 "as a penalty, like the paper's nll_kf loss. The likelihood sets the scale and noise and keeps the "
                 "uncertainty calibrated; ρ favours kernels that generalize from half the data. "
                 + kflow.EXPERIMENTAL_NOTE,
    "kl": "Not offered: for an exact GP, minimizing KL(data ‖ model) over the training points is maximum likelihood "
          "again (they differ by a constant), so it would only duplicate MLE. A KL term between posterior and prior "
          "belongs to variational / sparse GPs (the ELBO), which GP+'s exact GPR does not have.",
}

DEFAULT_HTML = ' <span style="color:#9e9e9e">(default)</span>'
DEFAULT_PROPS = "options-html display-value-html"  # lets option labels carry the grey "(default)" tag


def with_default(options: dict, default) -> dict:
    """Option labels for a dropdown, with a light grey "(default)" after the GP+ / GUI default."""
    import html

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

class MainPage:
    """Builds the page and wires every control to the shared AppState."""

    def __init__(self, state: AppState, runner: ScriptRunner):
        self.s = state
        self.runner = runner
        self.cov_kernel = None
        self.cov_points: Optional[np.ndarray] = None
        self.preview_var: Optional[str] = None
        self.prep_hidden: set[str] = set()
        self._last_folds: Optional[folds.FoldSpec] = None  # brought back when you switch to folds again
        self.view_sets = dataviews.default_sets()  # Data tab: which rows and plots each set shows
        self._views_df = None  # the data frame the view sets were made for
        self.var_order: Optional[list[str]] = None  # display order of variables (None: outputs first), by dragging
        self._drag_key: Optional[str] = None
        self.run: Optional[GPRun] = None  # the .gprun shown in the Training tab (a MultiRun for several folds)
        self.fold_choice: list[int] = []  # folds shown together in the Training tab
        self.run_started: Optional[float] = None
        self.gen = state.gen
        self.live: Optional[livetrace.LiveRun] = None  # what the running script's restarts wrote so far
        self.live_charts: dict = {}
        self.live_zoom: dict = {}  # live plot key -> the zoom the user set (chartzoom.ranges_from)
        self.live_polled = 0.0
        self.charts: dict[str, dict] = {}  # every chart of the run on show, by key
        self.boxes: dict[str, str] = {}  # summary box label -> value
        self.layout = trainlayout.Layout.load()
        self._layout_drag = None  # (kind, key) being dragged in the Training tab
        self._lp_rows, self._lp_arrows, self._lp_checks, self._lc_items = {}, {}, {}, {}
        self._suspend = False
        self.composer = KernelComposer(lambda: self.s.spec, self.on_kernel_change)
        self.cov_min_eig: Optional[float] = None
        self.cov_max = 1.0
        self.section_tabs = None  # right side: the three sections (built after the left side)
        self._linking = False  # guards the left <-> right section sync against loops
        self.sections_mode = False  # builder as open / close sections (Settings > Layout); set in build_builder
        self.stepper, self.section_exp = None, {}
        self.step_tabs: dict = {}  # section -> its ui.tabs of steps (left)
        self.view_tabs: dict = {}  # section -> its ui.tabs of views (right)
        self.hyper_starts: Optional[dict] = None  # restart starting values per kind, for the plots
        self.hyper_note = ""
        self.last_exit: Optional[int] = None  # exit code of the last run (None: none yet, or one is running)
        self.overlay_rec: Optional[dict] = None  # a run of the Runs menu drawn over the Training view's plots
        self.overlay_charts: dict = {}
        self.overlay_fold: Optional[int] = None

    @property
    def fold_runs(self) -> list[Path]:
        """Run files of the last multi-fold run (kept on the shared state, so they survive a reload).
        Only ``_fold<k>`` files: a session saved before this check may also list the plain run file."""
        return [p for p in self.s.fold_runs if _fold_of(p) is not None]

    @fold_runs.setter
    def fold_runs(self, value: list[Path]) -> None:
        self.s.fold_runs = list(value)

    # ------------------------------------------------------------------ helpers
    def log(self, msg: str) -> None:
        self.console.push(msg)
        self._show_last_line(msg)

    def _show_last_line(self, msg: str) -> None:
        """The folded console shows its newest line."""
        msg = str(msg).strip().splitlines()[-1] if str(msg).strip() else ""
        if msg:
            self._last_line = msg
            if not self.prefs.console_open and self.prefs.console_side != "right":
                self.last_line.text = msg[:400]

    def fail(self, what: str, exc: Exception) -> None:
        NOTICES.append((time.strftime("%H:%M:%S"), "error", f"{what}: {exc}"))
        ui.notify(f"{what}: {exc}", type="negative", multi_line=True,
                  actions=[{"label": "Report", "color": "white",
                            ":handler": "() => emitEvent('gp_report_error')"}])
        self.log(f"[error] {what}: {exc}")
        self.log(traceback.format_exc().strip().splitlines()[-1])
        traceback.print_exc()  # full traceback in the terminal that started the GUI

    # ---- unsaved changes: the builder settings against the last save / open
    def mark_saved(self) -> None:
        from .history import snapshot

        self.s.saved_snapshot = snapshot(self.s.spec)

    def is_dirty(self) -> bool:
        from .history import snapshot

        saved = getattr(self.s, "saved_snapshot", None)
        return saved is not None and snapshot(self.s.spec) != saved

    def confirm_discard(self, action, what: str = "continue") -> None:
        """Run ``action`` now, or after asking when the builder has unsaved changes."""
        if not self.is_dirty():
            out = action()
            if hasattr(out, "__await__"):
                import asyncio

                asyncio.ensure_future(out)
            return
        with ui.dialog() as d, ui.card():
            ui.label("The builder has unsaved changes").classes("font-medium")
            ui.label(f"Save them first, or discard them and {what}?").classes("text-sm text-grey-8")

            def go(save: bool):
                d.close()
                if save:
                    self.save_experiment_dialog()
                    return
                self.mark_saved()
                out = action()
                if hasattr(out, "__await__"):
                    import asyncio

                    asyncio.ensure_future(out)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=d.close).props("flat")
                ui.button("Discard", on_click=lambda: go(False)).props("flat color=negative")
                ui.button("Save as experiment...", icon="save", on_click=lambda: go(True)).props("unelevated")
        d.open()

    def touch(self) -> None:
        """Call after any spec change: refresh everything that depends on it."""
        if not self._suspend:
            self.s.changed()

    # ------------------------------------------------------------------ build
    def build(self) -> None:
        ui.add_head_html(STYLE)
        ui.add_head_html(chartzoom.PAGE_JS + PLOT_GRID_JS)
        self.prefs = UiPrefs.load()
        self._prefs_dirty = False
        p = self.prefs
        ui.add_head_html(DARK_CSS)
        ui.add_head_html(shell.STATUS_CSS)
        ui.add_head_html(figexport.FIG_JS)
        self.dark = ui.dark_mode(bool(p.dark))
        self.shell = shell.Shell()
        if p.density == "compact":
            ui.add_head_html(COMPACT_CSS)
        if p.text_size != 100:
            ui.add_head_html(text_size_css(p.text_size))
        if not p.show_bar:
            ui.add_head_html("<style>:root{--gp-bar:0px}</style>")
        p.console_open = p.console_starts_open()
        with ui.header().classes("items-center no-wrap gap-2 py-0 px-3 bg-slate-800 gp-header"):
            ui.button(icon="view_sidebar", on_click=lambda: self.toggle_explorer()) \
                .props("flat round dense color=white").tooltip("Experiment explorer (Ctrl+B)")
            ui.label("GP+ GUI").classes("text-base font-semibold whitespace-nowrap")
            ui.badge("beta", color="orange").props("rounded").classes("mr-1") \
                .tooltip("Beta: expect rough edges; please use (?) > Report / ask")
            self.mode = ui.toggle({"builder": "Builder", "study": "Studies (in progress)",
                                   "bench": "Benchmarks (in progress)"},
                                  value="builder",
                                  on_change=self.on_mode).props("dense no-caps toggle-color=white toggle-text-color=dark "
                                                                "color=slate-700 text-color=white")
            ui.space()
            with ui.row().classes("items-center no-wrap gap-1") as self.project_actions:
                ui.input(placeholder="Model name").bind_value(self.s.spec, "name") \
                    .props("dense dark standout hide-bottom-space").classes("w-36") \
                    .tooltip("Model name: the script, run files and exports are named after it") \
                    .on("blur", lambda: self.touch())
                ui.button("New", icon="note_add", on_click=self.confirm_new_session) \
                    .props("flat dense no-caps color=white") \
                    .tooltip("Start over with no data and default settings (the last session is restored "
                             "automatically when the app starts)")
                ui.button("Open", icon="folder_open",
                          on_click=lambda: self.confirm_discard(self.open_project_dialog, "open a project")) \
                    .props("flat dense no-caps color=white") \
                    .tooltip("Open a .gpplus.json project: the project folder's projects, recent ones, or Browse...")
                with ui.dropdown_button("Save", icon="save", split=True, auto_close=True, on_click=self.save_project) \
                        .props("flat dense no-caps color=white") as save_btn:
                    ui.item("Save", on_click=self.save_project)
                    ui.item("Save as...", on_click=self.save_project_as)
                    ui.separator()
                    ui.item("Save experiment (setup + data + trained model)...", on_click=self.save_experiment_dialog)
                save_btn.tooltip("Save the project (.gpplus.json) to its file; the arrow: Save as... (pick a folder "
                                 "and a name), or save everything as an experiment (.gpexp)")
                ui.button("Experiments", icon="science", on_click=self.experiments_dialog) \
                    .props("flat dense no-caps color=white") \
                    .tooltip("Experiments: files holding the whole setup, the data and the trained model, so you can "
                             "switch between problems and models and see their results without retraining")
            self.code_btn = ui.button("Code", icon="code", on_click=lambda: self.code_drawer.toggle()) \
                .props("flat dense no-caps color=white").tooltip("Show or hide the generated script")
            self.verbosity_badge = ui.badge(VERBOSITY[SETTINGS.verbosity][0], color="slate-600") \
                .tooltip("GPplus verbosity (Settings)")
            restart_tip = "Restart the app to load code changes (your data and settings come back)"
            with ui.button(icon="restart_alt" if can_restart() else "update",
                           on_click=self.confirm_restart if can_restart() else self.show_update_note) \
                    .props("flat round color=white") as self.restart_btn:
                self.update_badge = ui.badge("!", color="orange").props("floating rounded")
                self.update_tip = ui.tooltip(restart_tip).classes("whitespace-pre-line").style("max-width: 34rem")
            self.update_badge.set_visibility(False)
            self.restart_btn.set_visibility(can_restart())  # without the supervisor: shown only when code changed
            self._restart_tip = restart_tip
            self.dark_btn = ui.button(icon="light_mode" if self.prefs.dark else "dark_mode", on_click=self.toggle_dark) \
                .props("flat round color=white").tooltip("Night mode on / off")
            ui.button(icon="help_outline", on_click=lambda: support.open_dialog()).props("flat round color=white") \
                .tooltip("Help & Support: how to use each page, and a form to report a bug or ask a question")
            ui.button(icon="settings", on_click=self.settings_dialog).props("flat round color=white") \
                .tooltip("Settings: GPplus verbosity, benchmark repository")

        self.build_shell()
        # Wide windows show the script beside the builder; below 1600 px it slides over the views instead of
        # squeezing everything (click outside it to close).
        with ui.right_drawer(value=False).props(f"width={CODE_WIDTHS[self.prefs.code_width]} bordered "
                                                f"breakpoint={self.prefs.code_breakpoint()}") \
                .classes("p-0") as self.code_drawer:
            self.build_code_panel()

        self.early_notice()
        with ui.column().classes("w-full gap-0") as self.builder_area:
            self.build_experiment_bar()
            # Sizes in pixels (remembered): the builder keeps its width and the console its height on any screen.
            with ui.splitter(value=self.prefs.builder_width, limits=(320, 1100),
                             on_change=lambda e: self._remember(builder_width=int(e.value))) \
                    .props("unit=px").classes("w-full") \
                    .style("height: calc(100vh - var(--gp-top) - var(--gp-bar) - var(--gp-foot, 0px))") as split:
                with split.before:
                    with ui.scroll_area().classes("w-full h-full"):
                        self.build_builder()
                with split.after:
                    right = self.prefs.console_side == "right"  # Settings > Layout: console below or beside
                    with ui.splitter(horizontal=not right, reverse=True, limits=(CONSOLE_BAR, 2000),
                                     value=self.prefs.console_height if self.prefs.console_open else CONSOLE_BAR,
                                     on_change=self.on_console_drag) \
                            .props("unit=px").classes("w-full h-full") as self.console_split:
                        with self.console_split.before:
                            self.build_viz()
                        with self.console_split.after:
                            self.build_console()
                    if right:
                        self.console_box.classes("gp-console-right")
        with ui.column().classes("w-full gap-0") as self.bench_area:
            self.bench = BenchmarkPage(BENCH, self.settings_dialog)
            self.bench.build()
        self.bench_area.set_visibility(False)
        with ui.column().classes("w-full gap-0") as self.study_area:
            self.study_page = StudyPage(STUDY, lambda: self.s.spec)
            self.study_page.build()
        self.study_area.set_visibility(False)

        self.s.on_change(self.on_state_change)
        ui.timer(0.25, self.pump_console)
        ui.timer(3.0, self.autosave)
        ui.timer(1.0, self.refresh_bar_status)
        self._update_note, self._update_logged = "", set()
        ui.timer(30.0, self.check_updates)
        ui.timer(2.0, self.check_updates, once=True)
        start_upstream_checks()
        if self.s.df is not None:
            self.s.changed()
        else:
            self.refresh_bar()
        self.restore_run()

    # ------------------------------------------------------------------ experiment bar
    def build_experiment_bar(self) -> None:
        """Always on show above the builder: what is set up (click a part to go to its step), whether it can
        run, Run / Stop, the Results view and the last runs, to change one thing, run again and compare."""
        with ui.row().classes("gp-bar w-full items-center no-wrap gap-2 px-3") as bar:
            self.chip_data = self._bar_chip("table_view", "blue-8", lambda: self.show_view("data"))
            self.chip_model = self._bar_chip("hub", "deep-purple-6", lambda: self.show_view("cov"))
            self.chip_train = self._bar_chip("model_training", "teal-8", lambda: self.goto_step("trainer", "optim"))
            ui.space()
            with ui.row().classes("items-center no-wrap gap-1 min-w-0"):
                self.bar_icon = ui.icon("radio_button_unchecked", size="18px", color="grey-6")
                self.bar_status = ui.label("").classes("gp-status text-grey-9")
                self.bar_status_tip = ui.tooltip("")
            with ui.button("Runs", icon="history").props("flat dense no-caps color=grey-9") \
                    .classes("gp-wide-label") as self.runs_btn:
                with ui.menu().props("anchor='bottom right' self='top right'") as self.runs_menu:
                    self.runs_list()
            self.runs_btn.tooltip("This session's runs and their test scores: compare them, click one to show it")
            ui.button("Results", icon="insights", on_click=lambda: self.show_view("train")) \
                .props("flat dense no-caps color=teal-8").classes("gp-wide-label") \
                .tooltip("The Training view: live plots and the last run")
            self.bar_run = ui.button("Run", icon="play_arrow", color="positive", on_click=self.run_script) \
                .props("dense unelevated no-caps").classes("px-3") \
                .tooltip("Write the script and run it (same as Trainer setup > Train and export)")
            self.bar_stop = ui.button(icon="stop", color="negative", on_click=self.stop_script) \
                .props("dense unelevated").tooltip("Stop the running script")
            self.bar_stop.disable()
        bar.set_visibility(self.prefs.show_bar)

    def _bar_chip(self, icon: str, color: str, on_click) -> tuple:
        with ui.row().classes("gp-chip items-center no-wrap gap-1").on("click", on_click) as chip:
            ui.icon(icon, size="16px", color=color)
            text = ui.label("").classes("gp-chip-text")
            tip = ui.tooltip("")
        text.set_visibility(self.prefs.chips == "full")
        chip.set_visibility(self.prefs.chips != "hidden")
        return text, tip

    def goto_step(self, sec: str, step: str) -> None:
        """Open one builder step (and its view on the right)."""
        self.step_tabs[sec].set_value(step)
        self._open_section(sec)
        if self.sections_mode:
            self.open_editor(sec, step)  # a chip asks for this step: show its view too
        else:
            self.on_step(sec, step, "left")

    def refresh_bar(self) -> None:
        """The three summary chips (called on every spec change)."""
        spec, df = self.s.spec, self.s.df
        source = (Path(spec.data.path).name if spec.data.path else "generated data" if spec.data.generator
                  else "arrays from Python") if df is not None else ""
        data = summary.data_text(spec, len(df) if df is not None else None)
        for (text, tip), value, what in (
                (self.chip_data, data, f"Data{': ' + source if source else ''}. Click to open."),
                (self.chip_model, summary.model_text(spec) if df is not None else "Kernel",
                 "GP setup: the kernel (and the mean when not constant). Click to open."),
                (self.chip_train, summary.trainer_text(spec),
                 "Trainer setup: optimizer, restarts, hardware. Click to open.")):
            text.text = value
            tip.text = f"{value}\n{what}"
        self.refresh_bar_status()

    def refresh_bar_status(self) -> None:
        """Ready / what to fix / running (with the time so far) / how the last run went."""
        import time

        if not hasattr(self, "bar_status"):
            return
        problems = (["Load or generate data (1. Data > Load)."] if self.s.df is None else
                    [p for p in self.s.spec.problems() if self.s.code_override is None])
        tip = ""
        if self.runner.running:
            secs = time.time() - self.run_started if self.run_started else 0
            icon, color, text = "hourglass_top", "teal-8", f"Running · {_secs(secs)}"
            tip = "The script is running; its output is in the console. Stop ends it."
        elif getattr(self, "last_exit", None) not in (None, 0):
            icon, color, text = "error", "negative", f"Last run failed (exit code {self.last_exit})"
            tip = "See the console for the error."
        elif problems:
            icon, color = "warning", "amber-9"
            text = problems[0] if len(problems) == 1 else f"{len(problems)} things to fix before running"
            tip = "\n".join(problems)
        else:
            icon, color, text = "check_circle", "positive", "Ready to run"
            recs = summary.existing(self.s.recent_runs)
            if recs:
                last = recs[0]
                prev = recs[1] if len(recs) > 1 else None
                if last.get("rrmse") is not None:
                    text = f"Last run: RRMSE {last['rrmse']:.4g}"
                    if prev is not None:
                        delta = summary.change_text(last["rrmse"], prev.get("rrmse"))
                        text += f" ({delta} vs previous)" if delta else ""
                    tip = (f"{last['time']}: {last.get('model') or 'edited script'}, {last.get('trainer', '')}"
                           + (f", mean of {last['folds']} folds" if last.get("folds", 1) > 1 else "")
                           + ". Runs lists every run of this session.")
        if self.bar_icon.name != icon:
            self.bar_icon.set_name(icon)
        if self.bar_icon.text_color != color:
            self.bar_icon.set_text_color(color)
        if self.bar_status.text != text:
            self.bar_status.text = text
        self.bar_status_tip.text = tip or text

    @ui.refreshable
    def runs_list(self) -> None:
        """This session's runs, newest first: scores, change vs the run before, and per run: show, overlay, delete."""
        recs = summary.existing(self.s.recent_runs)
        with ui.column().classes("p-3 gap-1"):
            ui.label("Runs in this session").classes("text-sm font-medium")
            if not recs:
                ui.label("No runs yet. Press Run: each run's test scores are listed here, newest first, with the "
                         "change against the run before it.").classes("text-xs text-grey-7 w-80")
                return

            def fmt(v):
                return "-" if v is None else f"{v:.4g}"

            heads = ["Time", "Kernel", "Trainer", "Folds", "Test RRMSE", "vs previous", "Test NIS", ""]
            overlay_on = SETTINGS.allow_overlay
            with ui.grid(columns=len(heads)).classes("gap-x-3 gap-y-0 items-center text-xs") \
                    .style("grid-template-columns: repeat(7, auto) auto"):
                for h in heads:
                    ui.label(h).classes("font-medium text-grey-8 py-1")
                for i, r in enumerate(recs):
                    prev = recs[i + 1] if i + 1 < len(recs) else None
                    gone = summary.overwritten(r)
                    shown = self.s.run_path is not None and str(self.s.run_path) in r.get("paths", [r["path"]])
                    cls = "py-1" + (" text-grey-5" if gone else "") + (" font-medium text-teal-9" if shown else "")
                    ui.label(r.get("time", "") + (" (file replaced)" if gone else "")).classes(cls)
                    ui.label(r.get("model") or "edited script").classes(cls)
                    ui.label(r.get("trainer", "")).classes(cls)
                    ui.label(str(r.get("folds", 1))).classes(cls)
                    ui.label(fmt(r.get("rrmse"))).classes(cls)
                    ui.label(summary.change_text(r.get("rrmse"), prev.get("rrmse")) if prev else "").classes(cls)
                    ui.label(fmt(r.get("nis"))).classes(cls)
                    with ui.row().classes("gap-0 no-wrap"):
                        ui.button(icon="visibility", on_click=lambda r=r: self.open_record(r["path"], r.get("mtime"))) \
                            .props("flat dense round size=sm color=teal-8").tooltip("Show in the Training view") \
                            .set_enabled(not gone)
                        if overlay_on:
                            on = self.overlay_rec is not None and self.overlay_rec.get("path") == r["path"] \
                                and self.overlay_rec.get("mtime") == r.get("mtime")
                            ui.button(icon="layers", on_click=lambda r=r, on=on: self.set_overlay(None if on else r)) \
                                .props(f"flat dense round size=sm color={'grey-10' if on else 'grey-7'}") \
                                .tooltip("Stop drawing it over the plots" if on else
                                         "Draw it over the Training view's plots (black, dashed or hollow)") \
                                .set_enabled(not gone)
                        ui.button(icon="info_outline", on_click=lambda r=r: self.run_info_dialog(r)) \
                            .props("flat dense round size=sm color=grey-7") \
                            .tooltip("Run info: when, which software, which computer").set_enabled(not gone)
                        ui.button(icon="delete_outline", on_click=lambda r=r: self.confirm_delete_run(r)) \
                            .props("flat dense round size=sm color=grey-7").tooltip("Delete this run")
            ui.label("RRMSE and NIS are the means over the folds of a multi-fold run. ▼ is better (lower). "
                     + ("Each run is kept as its own file in runs/<model name>/ (Settings > Runs)."
                        if SETTINGS.archive_runs else
                        "Copies of runs are off (Settings > Runs): runs under one model name share one file, so "
                        "only the newest of them can be shown.")).classes("text-xs text-grey-7 max-w-[44rem]")

    def _record(self, path: str, mtime=None) -> Optional[dict]:
        return next((r for r in self.s.recent_runs if r.get("path") == path and r.get("mtime") == mtime), None)

    def open_record(self, path: str, mtime=None) -> None:
        self.runs_menu.close()
        rec = self._record(path, mtime)
        if rec is None:
            return
        if summary.overwritten(rec):
            ui.notify("A later run with the same model name replaced this run's file, so it cannot be shown. "
                      "Turn on Settings > Runs > Keep a copy of every run to keep them all.", type="warning",
                      multi_line=True)
            return
        try:
            folds_ = [Path(p) for p in rec.get("paths", []) if Path(p).exists()]
            self.fold_runs = folds_ if len(folds_) > 1 else []
            self.fold_choice = [_fold_of(folds_[0])] if self.fold_runs else []
            self.show_run(Path(path))
            self.runs_list.refresh()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not open that run", exc)

    def confirm_delete_run(self, rec: dict) -> None:
        files = [Path(p) for p in rec.get("paths", [rec["path"]]) if Path(p).exists()]
        with ui.dialog() as dialog, ui.card().classes("min-w-[28rem]"):
            ui.label("Delete this run?").classes("text-base font-medium")
            ui.label(f"{rec.get('time', '')} · {rec.get('model') or 'edited script'} · RRMSE "
                     f"{rec.get('rrmse') if rec.get('rrmse') is not None else '-'}").classes("text-sm text-grey-8")
            if files:
                ui.label("These files are deleted (they cannot be brought back):").classes("text-xs text-grey-8")
                with ui.column().classes("gap-0 max-h-40 overflow-auto"):
                    for p in files:
                        ui.label(str(p)).classes("text-xs font-mono")
            if summary.overwritten(rec) or not files:
                ui.label("Its file is gone or belongs to a later run now, so only the entry is removed.") \
                    .classes("text-xs text-grey-7")
                files = []
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Delete", icon="delete", color="negative",
                          on_click=lambda: (dialog.close(), self.delete_run(rec, files)))
        dialog.open()

    def delete_run(self, rec: dict, files: list[Path]) -> None:
        try:
            shown = {str(p) for p in ([self.s.run_path] if self.s.run_path else []) + list(self.fold_runs)}
            gone = runarchive.delete(files)
            self.s.recent_runs = [r for r in self.s.recent_runs if r is not rec]
            if self.overlay_rec is rec:
                self.set_overlay(None)
            if shown & {str(p) for p in gone}:  # the run on show was deleted
                self.run, self.fold_runs, self.s.run_path, self.charts, self.boxes = None, [], None, {}, {}
                self.training_view.refresh()
            self.log(f"Deleted run {rec.get('time', '')}: {len(gone)} file(s)")
            ui.notify(f"Deleted {len(gone)} file(s)")
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not delete the run", exc)
        self.runs_list.refresh()
        self.refresh_bar_status()

    def set_overlay(self, rec: Optional[dict]) -> None:
        """Draw another run over the Training view's plots (None: stop)."""
        self.overlay_rec, self.overlay_charts = rec, {}
        if rec is not None:
            try:
                paths = [Path(p) for p in rec.get("paths", [rec["path"]]) if Path(p).exists()]
                want = self.fold_choice[0] if self.fold_choice else None
                path = next((p for p in paths if want is not None and _fold_of(p) == want), paths[0])
                self.overlay_charts = trainlayout.all_charts(GPRun(path), deployment=self.layout.deployment_view)
                self.overlay_fold = _fold_of(path)
            except Exception as exc:  # noqa: BLE001
                self.overlay_rec = None
                self.fail("Could not read that run for the overlay", exc)
        self.runs_list.refresh()
        if self.run is not None:
            self._show_current()
            self.training_view.refresh()
            self.show_view("train")

    def remember_run(self, paths: list[Path], notify: bool = True) -> None:
        """Add a finished run to the Runs menu and say how it compares with the run before it."""
        try:
            started = self.run_started if notify else Path(paths[0]).stat().st_mtime
            rec = summary.run_record([GPRun(p) for p in paths], self.s.spec if self.s.code_override is None else None,
                                     started)
        except Exception as exc:  # noqa: BLE001  (the list is a convenience; never fail the run for it)
            self.log(f"Could not add the run to the Runs list: {exc}")
            return
        prev = next(iter(summary.existing(self.s.recent_runs)), None)
        self.s.recent_runs = summary.add_record(self.s.recent_runs, rec)
        self.runs_list.refresh()
        self.refresh_bar_status()
        if notify and rec.get("rrmse") is not None:
            delta = summary.change_text(rec["rrmse"], prev.get("rrmse")) if prev else ""
            msg = f"Test RRMSE {rec['rrmse']:.4g}" + (f" ({delta} vs the previous run)" if delta else "")
            if rec.get("nis") is not None:
                msg += f", NIS {rec['nis']:.4g}"
            ui.notify(msg, type="positive", position="top-right", timeout=6000)

    def archive_run(self, fresh: list[Path]) -> list[Path]:
        """Settings > Runs: copy the run into runs/<model>/ under its own time stamp, and keep at most N."""
        if not SETTINGS.archive_runs:
            return fresh
        try:
            copies = runarchive.archive(fresh, self.s.out_dir, self.s.spec.name)
            gone = runarchive.prune(self.s.out_dir, self.s.spec.name, SETTINGS.keep_runs)
            if gone:
                self.log(f"Kept the last {SETTINGS.keep_runs} runs of {self.s.spec.name}: deleted {len(gone)} "
                         "older run file(s) from runs/")
            return copies
        except Exception as exc:  # noqa: BLE001  (the copy is a convenience; never lose the run for it)
            self.log(f"Could not copy the run into runs/: {exc}")
            return fresh

    # ------------------------------------------------------------------ autosave
    def autosave(self) -> None:
        if self._prefs_dirty:
            self.prefs.save()
            self._prefs_dirty = False
        if SETTINGS.restore_session and not self.runner.running:
            SESSION.save(self.s)

    def _remember(self, **changes) -> None:
        """Window layout (panel sizes, folded panels): saved with the next autosave, not on every drag step."""
        for k, v in changes.items():
            if getattr(self.prefs, k) != v:
                setattr(self.prefs, k, v)
                self._prefs_dirty = True

    def restore_run(self) -> None:
        """Show the run file of the last session (or of this session, after a page reload)."""
        if RESTORE_NOTES:
            for note in RESTORE_NOTES:
                self.log(note)
            RESTORE_NOTES.clear()
        path = self.s.run_path
        if path is None or self.run is not None:
            return
        try:
            if Path(path).exists():
                self.show_run(Path(path))
                if not self.s.recent_runs:  # the Runs menu starts with the run the last session showed
                    self.remember_run(self.fold_runs or [Path(path)], notify=False)
        except Exception as exc:  # noqa: BLE001
            self.log(f"Could not show the last run {path}: {exc}")

    def new_session(self) -> None:
        """Forget the saved session and start empty."""
        SESSION.clear()
        s = self.s
        s.df, s.spec, s.code_override = None, ModelSpec(), None
        s.run_path, s.fold_runs, s.recent_runs = None, [], []
        s.gen.__dict__.update(synthetic.GenSpec().__dict__)
        s.saved_snapshot = None  # the empty session counts as saved
        ui.navigate.reload()

    def confirm_restart(self) -> None:
        busy = [name for name, r in (("a training run", RUNNER), ("a benchmark", BENCH), ("a study", STUDY)) if r.running]
        if not busy:
            restart_app()
            return
        with ui.dialog() as dialog, ui.card():
            ui.label("Restart the app?").classes("text-base font-medium")
            ui.label(f"{' and '.join(busy).capitalize()} is still going and will be stopped. "
                     "Your data and builder settings come back after the restart.").classes("text-sm text-grey-8")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Restart", icon="restart_alt", on_click=lambda: (dialog.close(), restart_app()))
        dialog.open()

    def confirm_new_session(self) -> None:
        with ui.dialog() as dialog, ui.card():
            ui.label("Start a new session?").classes("text-base font-medium")
            ui.label("This clears the loaded data, the builder settings and the Training tab. Files already "
                     "in the project folder are not touched.").classes("text-sm text-grey-8")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Start new", icon="note_add", on_click=lambda: (dialog.close(), self.new_session()))
        dialog.open()

    # ------------------------------------------------------------------ verbosity
    def verbose_level(self) -> str:
        return SETTINGS.verbosity if SETTINGS.verbosity in VERBOSE_MENU else "warnings"

    def set_verbose(self, e) -> None:
        """The console's Verbose menu: same setting as in Settings, saved, used by the next run."""
        if not e.value or e.value == SETTINGS.verbosity:
            return
        SETTINGS.verbosity = e.value
        SETTINGS.save()
        self.sync_verbosity()
        self.log(f"GPplus verbosity: {VERBOSITY[e.value][0]} (from the next run on).")

    def sync_verbosity(self) -> None:
        self.verbosity_badge.text = VERBOSITY[SETTINGS.verbosity][0]
        if SETTINGS.verbosity in VERBOSE_MENU and self.verbose_select.value != SETTINGS.verbosity:
            self.verbose_select.value = SETTINGS.verbosity
        if hasattr(self, "bench"):
            self.bench.plan_panel.refresh()

    # ------------------------------------------------------------------ mode and settings
    # ------------------------------------------------------------------ shell: commands, shortcuts, status bar
    def build_shell(self) -> None:
        """Register every command (palette + shortcuts) and draw the status bar (shell.py)."""
        sh, add = self.shell, self.shell.add
        for problem in metrics.register_user_metrics(SETTINGS.custom_metrics):  # Settings > Custom test metrics
            self.log(f"[custom metric] {problem}")
        add("palette", "Command palette", "View", sh.palette, "ctrl+k", global_=True, hint="search commands")
        add("palette2", "Command palette", "View", sh.palette, "ctrl+shift+p", global_=True)
        add("file.new", "New session", "File", self.confirm_new_session, "ctrl+alt+n")
        add("file.open", "Open project...", "File", lambda: self.confirm_discard(self.open_project_dialog, "open a project"),
            "ctrl+o", global_=True)
        add("file.save", "Save project", "File", self.save_project, "ctrl+s", global_=True)
        add("file.saveas", "Save project as...", "File", self.save_project_as, "ctrl+shift+s", global_=True)
        add("exp.save", "Save experiment...", "Experiments", self.save_experiment_dialog, "ctrl+alt+s",
            hint="setup data trained model gpexp")
        add("exp.manager", "Open the experiments manager", "Experiments", self.experiments_dialog, "ctrl+e",
            hint="open rename duplicate delete import")
        add("exp.table", "Table designer...", "Results", lambda: self.open_table_designer(), "ctrl+t",
            hint="latex csv markdown columns")
        add("run.run", "Run (train the model)", "Run", self.run_script, "ctrl+enter", global_=True)
        add("run.stop", "Stop the running script", "Run", self.stop_script, "ctrl+shift+x")
        add("view.builder", "Builder", "Go to", lambda: self.mode.set_value("builder"), "alt+1")
        add("view.study", "Studies", "Go to", lambda: self.mode.set_value("study"), "alt+2")
        add("view.bench", "Benchmarks", "Go to", lambda: self.mode.set_value("bench"), "alt+3")
        for i, (view, (label, _icon)) in enumerate([(v, d) for sec in SECTIONS.values() for v, d in sec["views"].items()]):
            add(f"view.{view}", f"{label} view", "Go to",
                lambda v=view: (self.mode.set_value("builder"), self.show_view(v)), f"ctrl+{i + 1}")
        add("view.code", "Show or hide the script", "View", lambda: self.code_drawer.toggle(), "ctrl+j")
        add("view.dark", "Night mode on / off", "View", self.toggle_dark, "ctrl+alt+d", hint="dark theme light")
        add("view.settings", "Settings", "View", self.settings_dialog, "ctrl+,", hint="preferences options")
        add("help.help", "Help & support", "Help", lambda: support.open_dialog(), "f1", hint="guide report bug")
        add("help.keys", "Keyboard shortcuts", "Help", sh.shortcuts_dialog, "ctrl+/")
        add("data.inspect", "Data inspector", "Data", self.data_inspector, "ctrl+i", hint="table rows columns")
        add("run.predict", "Predict on a new data file...", "Run", self.predict_dialog, "ctrl+shift+e",
            hint="new data csv excel predictions export")
        add("edit.undo", "Undo (builder settings)", "Edit", self.undo, "ctrl+z")
        add("edit.redo", "Redo (builder settings)", "Edit", self.redo, "ctrl+y")
        add("edit.redo2", "Redo (builder settings)", "Edit", self.redo, "ctrl+shift+z")
        self.history = History()
        if getattr(self.s, "saved_snapshot", None) is None:
            self.mark_saved()  # what the app opened with counts as saved
        self._history_df = id(self.s.df)
        self.history.record(self.s.spec)
        ui.timer(0.5, self._record_history)
        add("view.start", "Start page", "View", self.start_page, "ctrl+shift+h", hint="welcome recent examples new")
        add("view.explorer", "Experiment explorer (side panel)", "View", self.toggle_explorer, "ctrl+b",
            hint="experiments sidebar list")
        self.build_explorer()
        sh.install_keys()
        ui.on("gp_report_error", lambda: support.open_dialog("report"))
        add("view.notices", "Notifications (errors and warnings)", "View", self.notices_dialog, "ctrl+shift+m",
            hint="errors warnings messages")
        sh.status_bar([("file", "description", "The project or experiment file this session was opened from / "
                                               "saved to"),
                       ("data", "table_view", "Loaded data"),
                       ("model", "hub", "Kernel"),
                       ("_space", "radio_button_unchecked", "Last run / running"),
                       ("rec", "speed", "Recording (Trainer setup): click to change",
                        lambda: self.show_view("train")),
                       ("notices", "notifications", "Errors and warnings of this session (Ctrl+Shift+M)",
                        lambda: self.notices_dialog()),
                       ("gp", "memory", "GP+ in use (Help > About for details)")])
        try:
            from . import runenv

            sw = runenv.software()
            gp = f"GP+ {sw.get('gpplus') or '?'}" + (f" · {sw['gpplus_git_branch']}" if sw.get("gpplus_git_branch") else "")
        except Exception:  # noqa: BLE001
            gp = "GP+"
        sh.set_status("gp", gp)
        self.update_status()
        ui.timer(1.0, self.update_status)
        if self.prefs.show_start and not getattr(MainPage, "_start_shown", False):
            MainPage._start_shown = True  # once per app start, not on every page reload
            client = ui.context.client

            async def show_start():
                try:
                    await client.connected(timeout=30)  # a dialog opened before the browser connects is lost
                    with client.layout:
                        self.start_page()
                except Exception as exc:  # noqa: BLE001  (the start page is a convenience)
                    print(f"start page: {exc!r}")
            ui.timer(0.5, show_start, once=True)

    def _record_history(self) -> None:
        """Keep an undo step when the builder settings changed (new data starts a new history)."""
        if self._suspend:
            return
        if id(self.s.df) != self._history_df:
            self._history_df = id(self.s.df)
            self.history = History()
        self.history.record(self.s.spec)

    def _after_history(self, what: str, ok: bool) -> None:
        if not ok:
            ui.notify(f"Nothing to {what.lower()}", type="info")
            return
        self._suspend = True
        try:
            self.s.changed()
            self.hyper_editor.refresh()
            self.loss_panel.refresh()
        finally:
            self._suspend = False
        self.log(f"{what}: builder settings")

    def undo(self) -> None:
        self._record_history()  # the latest edit counts as a step first
        self._after_history("Undo", self.history.undo(self.s.spec))

    def redo(self) -> None:
        self._after_history("Redo", self.history.redo(self.s.spec))

    def update_status(self) -> None:
        """Refresh the status bar texts (cheap: plain attributes and the bar's own labels)."""
        sh, s = self.shell, self.s
        f = getattr(s, "experiment_file", None) or s.project_file
        sh.set_status("file", (Path(f).name if f else "unsaved session") + (" •" if self.is_dirty() else ""))
        if s.df is not None:
            sh.set_status("data", f"{s.df.shape[0]} rows × {s.df.shape[1]} columns")
        else:
            sh.set_status("data", "no data")
        try:
            from .summary import kernel_text

            sh.set_status("model", kernel_text(s.spec))
        except Exception:  # noqa: BLE001
            sh.set_status("model", "-")
        sh.set_status("_space", getattr(getattr(self, "bar_status", None), "text", "") or "ready")
        sh.set_status("rec", f"Recording: {RECORDINGS.get(s.spec.train.recording, '?')}")
        n_err = sum(1 for _, kind, _ in NOTICES if kind == "error")
        sh.set_status("notices", f"{n_err} error{'s' if n_err != 1 else ''}" if n_err else "no errors")

    # ------------------------------------------------------------------ experiment explorer (left side panel)
    def build_explorer(self) -> None:
        with ui.left_drawer(value=False, fixed=True, bordered=True).props("overlay width=360").style("align-items: stretch") \
                .classes("p-2 gap-1") as self.explorer:
            with ui.row().classes("w-full items-center no-wrap gap-1"):
                ui.icon("science", size="20px").classes("text-primary")
                ui.label("Experiments").classes("text-sm font-medium grow")
                ui.button(icon="save", on_click=self.save_experiment_dialog).props("flat dense round size=sm") \
                    .tooltip("Save the current setup, data and trained model as an experiment")
                ui.button(icon="refresh", on_click=lambda: self.explorer_list.refresh()) \
                    .props("flat dense round size=sm").tooltip("Refresh")
                ui.button(icon="open_in_full", on_click=self.experiments_dialog).props("flat dense round size=sm") \
                    .tooltip("The experiments manager (rename, import, filter)")
                ui.button(icon="close", on_click=self.toggle_explorer).props("flat dense round size=sm")
            self._explorer_pick: set[str] = set()
            self.explorer_list()

    def toggle_explorer(self) -> None:
        self.explorer.toggle()
        if self.explorer.value:
            self.explorer_list.refresh()

    @ui.refreshable
    def explorer_list(self) -> None:
        store = experiment.ExperimentStore(self.experiments_dir)
        rows = store.rows()
        ui.label(str(store.folder)).classes("text-xs text-grey-6 break-all")
        if not rows:
            ui.label("No experiments yet. Train a model, then save it here (the disk icon) or with Save > Save "
                     "experiment.").classes("text-xs text-grey-7 p-1")
            return
        current = getattr(self.s, "experiment_file", None)
        pick = self._explorer_pick
        with ui.row().classes("w-full items-center gap-1"):
            ui.button("Compare ticked", icon="table_chart", on_click=self.compare_picked) \
                .props("flat dense no-caps size=sm").set_enabled(len(pick) >= 1)
            ui.label(f"{len(pick)} ticked" if pick else "tick experiments to compare them").classes("text-xs text-grey-7")
        for r in rows:
            here = current is not None and Path(r["path"]).resolve() == Path(current).resolve()
            m = r.get("metrics") or {}
            score = f"RRMSE {m['rrmse']:.4g}" if isinstance(m.get("rrmse"), (int, float)) else \
                ("trained" if r.get("trained") else "not trained")
            with ui.row().classes("w-full items-center no-wrap gap-1 px-1 py-1 rounded gp-chip cursor-pointer"
                                  + (" ring-2 ring-primary" if here else "")).style("max-width: none") \
                    .on("dblclick", lambda p=r["path"]: self.open_experiment(p)) as row:
                ui.checkbox(value=r["path"] in pick,
                            on_change=lambda e, p=r["path"]: (pick.add(p) if e.value else pick.discard(p),
                                                              self.explorer_list.refresh())) \
                    .props("dense size=xs").on("dblclick.stop", lambda: None)
                with ui.column().classes("gap-0 grow min-w-0"):
                    ui.label(r["name"]).classes("text-sm font-medium truncate w-full")
                    ui.label(f"{r.get('model', '')} · {score}").classes("text-xs text-grey-7 truncate w-full")
                with ui.button(icon="more_vert").props("flat dense round size=sm"):
                    with ui.menu():
                        ui.menu_item("Open", on_click=lambda p=r["path"]: self.open_experiment(p))
                        ui.menu_item("Draw over the shown run", on_click=lambda p=r["path"]: self.overlay_experiment(p)) \
                            .set_enabled(bool(r.get("trained")))
                        ui.menu_item("Duplicate", on_click=lambda p=r["path"]: (store.duplicate(p),
                                                                                 self.explorer_list.refresh()))
                        ui.menu_item("Delete (to .trash)", on_click=lambda p=r["path"]: (
                            store.delete(p), pick.discard(p), self.explorer_list.refresh()))
            row.tooltip(f"{r['name']}: {r.get('data', '')}. Double-click to open." + (f" Notes: {r['notes']}"
                                                                                      if r.get("notes") else ""))

    def overlay_experiment(self, path) -> None:
        """Draw an experiment's run over the Training view's plots (the Runs menu's overlay)."""
        try:
            from .spec import ModelSpec

            info = experiment.read_info(path)
            shown = (info.get("runs") or {}).get("shown")
            folder = experiment.unpack(path)
            runs = [GPRun(folder / f) for f in ((info.get("runs") or {}).get("folds") or [shown]) if f]
            rec = summary.run_record(runs, ModelSpec.from_dict(dict(info["spec"])), Path(path).stat().st_mtime)
            rec["time"] = Path(path).name[: -len(experiment.SUFFIX)]  # the legend names the experiment
            self.set_overlay(rec)
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not draw that experiment", exc)

    def compare_picked(self) -> None:
        from . import tabledesign, tabledialog

        picked = [p for p in experiment.ExperimentStore(self.experiments_dir).list() if str(p) in self._explorer_pick]
        tabledialog.open_designer({f"{len(picked)} ticked experiments": lambda: tabledesign.experiment_rows(picked)},
                                  self.s.out_dir, self.s.spec.name, log=self.log,
                                  initial=tabledesign.TableDesign(columns=self.table_columns(), row_title="Experiment"))

    WHATS_NEW = [
        "Experiments: one file with the setup, data and trained model; open it to see the results without retraining",
        "Command palette (Ctrl+K), keyboard shortcuts (Ctrl+/), status bar, experiment explorer (Ctrl+B)",
        "Recording: light by default (cheaper logging); full keeps the test curves",
        "Predict on a new data file; export any plot with paper / slide presets; table designer with LaTeX",
        "The GP as matrices (Covariance view), undo / redo, custom test metrics, guided comparison studies",
    ]
    EXAMPLES = [("wing", "Wing weight (10 inputs)", 60), ("borehole", "Borehole (8 inputs)", 60),
                ("sine_1d", "Sine, 1 input (see the fit)", 15)]

    def start_page(self) -> None:
        """Start page: recent experiments and projects, examples to try, and what is new."""
        from . import __version__

        recent_exp = filepicker.RECENT.get("experiment")[:6]
        recent_prj = filepicker.RECENT.get("project")[:6]
        with ui.dialog() as dialog, ui.card().style("width: min(58rem, 95vw); max-width: 95vw; max-height: 90vh"):
            with ui.row().classes("w-full items-center"):
                ui.label("GP+ GUI").classes("text-h5 font-semibold")
                ui.badge(f"{__version__} beta", color="orange").props("rounded")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            ui.label("Build, train and understand Gaussian process models with GP+.").classes("text-sm text-grey-7")
            with ui.row().classes("w-full no-wrap gap-6 items-start"):
                with ui.column().classes("gap-1").style("flex: 1 1 0; min-width: 0"):
                    ui.label("Start").classes("text-subtitle2 font-medium")
                    for icon, text, fn in (("note_add", "New model (load a data file)", self.confirm_new_session),
                                           ("folder_open", "Open a project...", self.open_project_dialog),
                                           ("science", "Experiments...", self.experiments_dialog),
                                           ("menu_book", "Help & guide (F1)", lambda: support.open_dialog())):
                        ui.button(text, icon=icon, on_click=lambda fn=fn: (dialog.close(), fn())) \
                            .props("flat dense no-caps align=left").classes("w-full")
                    ui.label("Examples (generated test problems)").classes("text-subtitle2 font-medium mt-2")
                    for problem, label, n in self.EXAMPLES:
                        if problem in synthetic.PROBLEMS:
                            ui.button(label, icon="auto_awesome",
                                      on_click=lambda p=problem, n=n: (dialog.close(), self.confirm_discard(
                                          lambda: self.load_example(p, n), "load the example"))) \
                                .props("flat dense no-caps align=left").classes("w-full")
                with ui.column().classes("gap-1").style("flex: 1 1 0; min-width: 0"):
                    ui.label("Recent experiments").classes("text-subtitle2 font-medium")
                    if not recent_exp:
                        ui.label("None yet").classes("text-xs text-grey-6")
                    for p in recent_exp:
                        ui.button(p.name, icon="science", on_click=lambda p=p: (dialog.close(), self.open_experiment(p))) \
                            .props("flat dense no-caps align=left").classes("w-full").tooltip(str(p))
                    ui.label("Recent projects").classes("text-subtitle2 font-medium mt-2")
                    if not recent_prj:
                        ui.label("None yet").classes("text-xs text-grey-6")
                    for p in recent_prj:
                        ui.button(p.name, icon="description",
                                  on_click=lambda p=p: (dialog.close(), self.confirm_discard(
                                      lambda: self.open_project_path(str(p)), "open the project"))) \
                            .props("flat dense no-caps align=left").classes("w-full").tooltip(str(p))
                with ui.column().classes("gap-1").style("flex: 1 1 0; min-width: 0"):
                    ui.label("What's new").classes("text-subtitle2 font-medium")
                    for line in self.WHATS_NEW:
                        ui.label("• " + line).classes("text-xs")
                    ui.label("Tip: Ctrl+K finds any command.").classes("text-xs text-grey-7 mt-2")
            ui.checkbox("Show this page when the app opens", value=self.prefs.show_start,
                        on_change=lambda e: self.prefs.update(show_start=bool(e.value))).props("dense") \
                .classes("text-sm")
        dialog.open()

    def load_example(self, problem: str, n_train: int) -> None:
        g = self.gen
        g.problem, g.n_train, g.n_test, g.n_folds = problem, n_train, 200, 1
        self.generate_data()

    def open_project_path(self, path: str) -> None:
        try:
            self._suspend = True
            self.s.open_project(path)
            self.mark_saved()
        except Exception as exc:  # noqa: BLE001
            self._suspend = False
            self.fail("Could not open the project", exc)
            return
        self._suspend = False
        filepicker.RECENT.add("project", path)
        self.s.changed()
        self.log(f"Opened project {path}")
        ui.navigate.reload()

    def predict_dialog(self) -> None:
        """Predict with the shown run on a new file: pick, check, preview, export CSV (predictnew.py)."""
        from . import predictnew

        run = self.run if self.run is not None else (GPRun(self.s.run_path) if self.s.run_path else None)
        if run is None or isinstance(run, multirun.MultiRun):
            ui.notify("Show one trained run first (train, open a run or an experiment; for several folds, pick one "
                      "fold).", type="warning")
            return
        if self.s.df is None:
            ui.notify("Load the run's data in the Builder first.", type="warning")
            return
        state = {"pred": None}
        with ui.dialog() as dialog, ui.card().style("width: min(80rem, 96vw); max-width: 96vw; max-height: 92vh"):
            with ui.row().classes("w-full items-center"):
                ui.icon("online_prediction", size="22px").classes("text-primary")
                ui.label(f"Predict with {Path(run.path).name}").classes("text-base font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            need = self.s.spec.continuous + self.s.spec.categorical + self.s.spec.sources
            ui.label(f"The file needs the input columns {', '.join(need)} (any order; other columns are ignored). If "
                     f"it also has {self.s.spec.output!r}, the test scores are shown too. The same preprocessing as "
                     "for training is applied; predictions are in original units.").classes("text-xs text-grey-7")
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                path = ui.input("New data file (CSV / Excel)").props("dense").classes("grow")
                ui.button(icon="folder_open", on_click=filepicker.browse_into(path, "open", "data")) \
                    .props("flat dense round").tooltip("Pick the file")
                ui.button("Predict", icon="play_arrow", on_click=lambda: go()).props("unelevated dense no-caps")
            msg = ui.label().classes("text-sm")
            box = ui.column().classes("w-full gap-1")

            def go():
                try:
                    from .data import load_table

                    new = load_table(path.value.strip().strip('"'))
                    pred = predictnew.predict_file(new, run, self.s.spec, self.s.design(), self.s.prepared())
                except Exception as exc:  # noqa: BLE001
                    msg.text, state["pred"] = f"Could not predict: {exc}", None
                    msg.classes(replace="text-sm text-negative")
                    box.clear()
                    return
                state["pred"] = pred
                sc = pred.scores
                msg.text = (f"{len(pred.table)} predictions" + (f" ({pred.n_dropped} rows with missing inputs left "
                                                                f"out)" if pred.n_dropped else "")
                            + (f". With the file's {self.s.spec.output}: RRMSE {sc['rrmse']:.4g}, 95% coverage "
                               f"{sc['coverage95']:.0%}" if sc.get("rrmse") is not None else ""))
                msg.classes(replace="text-sm text-positive")
                box.clear()
                with box:
                    df = pred.table.head(500)
                    cols = [{"name": c, "label": c, "field": c, "sortable": True, "align": "right"} for c in df.columns]
                    rows = [{c: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
                             for c, v in zip(df.columns, r)} | {"_i": i} for i, r in enumerate(df.itertuples(index=False))]
                    ui.table(columns=cols, rows=rows, row_key="_i", pagination={"rowsPerPage": 25}) \
                        .props("dense flat").classes("w-full text-xs")
                    with ui.row().classes("items-center gap-2"):
                        ui.button("Export CSV", icon="file_download", on_click=export).props("flat dense no-caps")
                        if len(pred.table) > 500:
                            ui.label(f"Showing the first 500 of {len(pred.table)} rows; the CSV has them all.") \
                                .classes("text-xs text-grey-7")

            def export():
                pred = state["pred"]
                if pred is None:
                    return
                folder = Path(self.s.out_dir) / "predictions"
                folder.mkdir(parents=True, exist_ok=True)
                stem = Path(path.value.strip().strip('"')).stem
                target = folder / f"{self.s.spec.name}_on_{stem}.csv"
                pred.table.to_csv(target, index=False)
                self.log(f"Saved predictions {target}")
                ui.notify(f"Saved {target}", type="positive")
        dialog.open()

    def notices_dialog(self) -> None:
        with ui.dialog() as d, ui.card().style("width: min(44rem, 94vw); max-width: 94vw; max-height: 80vh"):
            with ui.row().classes("w-full items-center"):
                ui.label("Notifications").classes("text-base font-medium")
                ui.space()
                ui.button("Clear", on_click=lambda: (NOTICES.clear(), d.close())).props("flat dense no-caps")
                ui.button("Report a problem", icon="feedback", on_click=lambda: (d.close(), support.open_dialog("report"))) \
                    .props("flat dense no-caps")
                ui.button(icon="close", on_click=d.close).props("flat dense round")
            if not NOTICES:
                ui.label("Nothing went wrong in this session.").classes("text-sm text-grey-7")
            with ui.column().classes("w-full gap-1").style("overflow: auto"):
                for t, kind, text in reversed(NOTICES[-200:]):
                    with ui.row().classes("w-full no-wrap items-start gap-2"):
                        ui.icon("error" if kind == "error" else "warning", size="18px",
                                color="negative" if kind == "error" else "warning")
                        ui.label(t).classes("text-xs text-grey-7 whitespace-nowrap")
                        ui.label(text).classes("text-sm break-all")
            ui.label("The console (bottom) has the full log; the terminal that started the app has tracebacks.") \
                .classes("text-xs text-grey-6")
        d.open()

    def data_inspector(self) -> None:
        """The loaded table: sortable, filterable, with each column's type and range (a variable explorer)."""
        df = self.s.df
        if df is None:
            ui.notify("Load data first (1. Data > Load).", type="warning")
            return
        roles = {v.name: v.role for v in self.s.spec.variables}
        with ui.dialog() as dialog, ui.card().style("width: min(90rem, 96vw); max-width: 96vw; max-height: 92vh"):
            with ui.row().classes("w-full items-center"):
                ui.icon("table_view", size="22px").classes("text-primary")
                ui.label(f"Data inspector: {df.shape[0]} rows × {df.shape[1]} columns").classes("text-base font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            info = []
            for c in df.columns:
                col = df[c]
                num = col.dtype.kind in "fiub"
                info.append({"column": str(c), "role": ROLE_LABELS.get(roles.get(str(c), ""), roles.get(str(c), "-")),
                             "type": str(col.dtype), "missing": int(col.isna().sum()), "unique": int(col.nunique()),
                             "min": f"{col.min():.4g}" if num and col.notna().any() else "",
                             "max": f"{col.max():.4g}" if num and col.notna().any() else "",
                             "mean": f"{col.mean():.4g}" if num and col.notna().any() else ""})
            with ui.tabs().props("dense no-caps align=left").classes("w-full") as tabs:
                t_rows = ui.tab("Rows")
                t_cols = ui.tab("Columns")
            with ui.tab_panels(tabs, value=t_rows).classes("w-full"):
                with ui.tab_panel(t_rows).classes("p-0"):
                    cols = [{"name": "#", "label": "#", "field": "#", "sortable": True, "align": "right"}] + \
                        [{"name": str(c), "label": str(c), "field": str(c), "sortable": True,
                          "align": "right" if df[c].dtype.kind in "fiub" else "left"} for c in df.columns]
                    rows = [{"#": i, **{str(c): (round(float(v), 6) if isinstance(v, float) else v)
                                        for c, v in zip(df.columns, r)}}
                            for i, r in enumerate(df.itertuples(index=False))]
                    t = ui.table(columns=cols, rows=rows, row_key="#", pagination={"rowsPerPage": 50}) \
                        .props("dense flat virtual-scroll").classes("w-full text-xs").style("max-height: 62vh")
                    ui.input(placeholder="Filter rows (any column contains...)").props("dense clearable") \
                        .classes("w-72").bind_value(t, "filter")
                with ui.tab_panel(t_cols).classes("p-0"):
                    keys = ["column", "role", "type", "missing", "unique", "min", "max", "mean"]
                    ui.table(columns=[{"name": k, "label": k.capitalize(), "field": k, "sortable": True,
                                       "align": "left" if k in ("column", "role", "type") else "right"} for k in keys],
                             rows=info, row_key="column").props("dense flat").classes("w-full text-xs")
        dialog.open()

    def on_mode(self, e) -> None:
        bench = e.value != "builder"
        self.builder_area.set_visibility(not bench)
        self.bench_area.set_visibility(e.value == "bench")
        self.study_area.set_visibility(e.value == "study")
        self.code_btn.set_visibility(not bench)
        self.project_actions.set_visibility(e.value != "bench")  # the paper's jobs use no builder project
        if bench and self.code_drawer.value:
            self.code_drawer.hide()

    def toggle_dark(self) -> None:
        """Night mode on / off; remembered. Plots keep a light panel so their colours and exports stay as they are."""
        on = not self.prefs.dark
        self.prefs.update(dark=on)
        self.dark.set_value(on)
        self.dark_btn.props(f"icon={'light_mode' if on else 'dark_mode'}")

    def early_notice(self) -> None:
        """A dismissible early-development notice; dismissing it hides it until the next GUI version."""
        from . import __version__

        if self.prefs.dismissed_notice == __version__ or getattr(self, "shell", None) is not None:
            return  # the status bar carries the notice (and its Report / ask button) when the shell is on
        with ui.row().classes("w-full items-center no-wrap gap-2 px-3 py-1 gp-notice") \
                .style("background:#eef4ff;border-bottom:1px solid #c7d7f5") as bar:
            ui.icon("science", color="primary")
            ui.label("GP+ GUI beta: it is in early development, so some features may have issues or be missing, and Studies "
                     "and Benchmarks are still works in progress. Your feedback helps - report a problem or ask for "
                     "a feature from (?) > Report / ask.") \
                .classes("text-xs text-grey-9 grow")
            ui.button("Report / ask", icon="feedback", on_click=lambda: support.open_dialog("report")) \
                .props("flat dense no-caps size=sm color=primary")

            def dismiss():
                self.prefs.update(dismissed_notice=__version__)
                bar.delete()

            ui.button(icon="close", on_click=dismiss).props("flat round dense size=sm") \
                .tooltip("Hide this until the next version")

    def export_settings(self) -> None:
        from . import settingsio

        target = Path(self.s.project_dir) / f"gpplus_gui_settings_{time.strftime('%Y%m%d')}.zip"
        settingsio.export_zip(target)
        self.log(f"Exported settings to {target}")
        ui.notify(f"Saved {target}", type="positive")

    async def import_settings(self) -> None:
        from . import settingsio

        src = await filepicker.pick("open", "settings_zip", folder=filepicker.start_folder(None, self.s.project_dir))
        if not src:
            return
        try:
            backup = settingsio.import_zip(src)
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not import the settings", exc)
            return
        ui.notify(f"Imported. The old settings are in {backup}. Restart the app to use all of them.", type="positive",
                  multi_line=True)

    def reset_settings(self) -> None:
        from . import settingsio

        with ui.dialog() as d, ui.card():
            ui.label("Reset settings to the defaults?").classes("font-medium")
            ui.label("Settings, layout and the Training view's layout go back to the defaults. Your table designs, "
                     "figure presets and recent files stay. The current files are moved to a backup folder.") \
                .classes("text-sm text-grey-8").style("max-width: 28rem")

            def go():
                backup = settingsio.reset()
                d.close()
                ui.notify(f"Reset. Backup in {backup}. Restart the app to use the defaults everywhere.",
                          multi_line=True)
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=d.close).props("flat")
                ui.button("Reset", on_click=go).props("color=negative")
        d.open()

    def settings_dialog(self) -> None:
        """App-wide settings: GPplus verbosity for every script the GUI starts, and the benchmark setup."""
        draft = {"verbosity": SETTINGS.verbosity, "bench_repo": SETTINGS.bench_repo,
                 "bench_python": SETTINGS.bench_python, "refresh_s": SETTINGS.refresh_s,
                 "timeout_hours": SETTINGS.timeout_hours, "restore_session": SETTINGS.restore_session,
                 "warmup_at_start": SETTINGS.warmup_at_start, "archive_runs": SETTINGS.archive_runs,
                 "keep_runs": SETTINGS.keep_runs, "allow_overlay": SETTINGS.allow_overlay,
                 "include_hostname": SETTINGS.include_hostname, "check_upstream": SETTINGS.check_upstream,
                 "check_upstream_hours": SETTINGS.check_upstream_hours, "support_repo": SETTINGS.support_repo,
                 "custom_metrics": SETTINGS.custom_metrics}
        layout = self.prefs.layout()  # Settings > Layout, edited as a draft too
        with ui.dialog() as dialog, ui.card().classes("w-[44rem] gap-3 gp-settings") \
                .style("max-height: 90vh; overflow: auto"):
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                ui.label("Settings").classes("text-lg font-semibold")
                ui.space()
                ui.input(placeholder="Search settings").props("dense clearable outlined").classes("w-56") \
                    .on("update:model-value", lambda e: ui.run_javascript(
                        "gpFilterSettings(" + json.dumps(str(e.args or "")) + ")"), throttle=0.2)
                with ui.button(icon="more_vert").props("flat dense round"):
                    with ui.menu():
                        ui.menu_item("Export settings...", on_click=lambda: self.export_settings())
                        ui.menu_item("Import settings...", on_click=lambda: self.import_settings())
                        ui.menu_item("Reset to defaults...", on_click=lambda: self.reset_settings())
            ui.label("GPplus verbosity").classes("font-medium")
            ui.label("How much GPplus prints in every script the GUI runs: builder runs and benchmark jobs, the "
                     "main process and each restart's worker. Saved for next time.").classes("text-xs text-grey-7")
            desc = ui.label(VERBOSITY[draft["verbosity"]][1]).classes("text-xs text-grey-8")

            def pick(e):
                draft["verbosity"] = e.value
                desc.text = VERBOSITY[e.value][1]

            ui.toggle({k: v[0] for k, v in VERBOSITY.items()}, value=draft["verbosity"], on_change=pick) \
                .props("no-caps unelevated spread").classes("w-full")
            ui.label("Live training events are written regardless of this level, so the Training and Benchmarks "
                     "views work even when GPplus is silent. Needs a GPplus with gpplus.set_verbosity "
                     "(older versions ignore it).").classes("text-xs text-grey-6")
            ui.separator()
            ui.label("Session").classes("font-medium")
            ui.checkbox(f"Restore the last session when the app starts (saved in {SESSION.dir})",
                        value=draft["restore_session"], on_change=lambda e: draft.update(restore_session=bool(e.value))) \
                .props("dense").classes("text-sm") \
                .tooltip("Data, builder settings, the script and the last training run are saved as you go, "
                         "so closing the app loses nothing. Run files in the temp folder are copied there too.")
            ui.checkbox("Warm up GPplus when the app starts, and before the first benchmark job",
                        value=draft["warmup_at_start"], on_change=lambda e: draft.update(warmup_at_start=bool(e.value))) \
                .props("dense").classes("text-sm") \
                .tooltip("A tiny GP fit in a background process, so torch and GPplus are already loaded from "
                         "disk when you train. The very first run after the computer starts is otherwise slower "
                         "than the ones after it. Benchmark jobs wait for it; it is not part of any job's time.")
            ui.separator()
            ui.label("Custom test metrics").classes("font-medium")
            ui.label("One per line: Label = module:function, optionally followed by lower or higher (which is "
                     "better). The function gets (y_true, mean, std) of the test rows in original units (numpy "
                     "arrays) and returns a number. Each becomes a column of the results table and the table designer "
                     "(group Custom). The module must be importable (e.g. a .py file in the project folder).") \
                .classes("text-xs text-grey-7")
            ui.textarea(value=draft["custom_metrics"], placeholder="MAPE = my_metrics:mape lower",
                        on_change=lambda e: draft.update(custom_metrics=e.value or "")) \
                .props("dense outlined autogrow").classes("w-full font-mono text-xs")
            ui.separator()
            ui.label("Help & Support").classes("font-medium")
            ui.input("GitHub repository for tickets (owner/name)", value=draft["support_repo"],
                     placeholder=f"{support.DEFAULT_REPO} (default)",
                     on_change=lambda e: draft.update(support_repo=(e.value or "").strip())) \
                .props("dense").classes("w-full") \
                .tooltip("Where the (?) > Report / ask form opens its issues. Users need access to file issues "
                         "there: a private repository only accepts issues from its collaborators.")
            ui.separator()
            ui.label("Benchmarks").classes("font-medium")
            repo_state = ui.label("").classes("text-xs")

            def check(_=None):
                ok = is_bench_repo(draft["bench_repo"]) if draft["bench_repo"] else False
                repo_state.text = ("Found experiments_regression/run_all.py." if ok else
                                   "Not a GP-vs-TabPFN-vs-GPyTorch checkout (no experiments_regression/run_all.py).")
                repo_state.classes(replace="text-xs " + ("text-positive" if ok else "text-negative"))

            def set_repo(e):
                draft["bench_repo"] = (e.value or "").strip()
                check()

            def detect():
                found = find_bench_repo()
                if found:
                    repo_input.value = str(found)
                else:
                    ui.notify("No GP-vs-TabPFN-vs-GPyTorch folder found near the GUI, the working folder or ~/Repos.")

            with ui.row().classes("w-full items-center no-wrap gap-2"):
                repo_input = ui.input("Experiments repository folder", value=draft["bench_repo"], on_change=set_repo) \
                    .props("dense outlined").classes("grow")
                ui.button(icon="folder_open", on_click=filepicker.browse_into(repo_input, "folder", "folder")) \
                    .props("flat dense round").tooltip("Choose the folder")
                ui.button("Find", icon="search", on_click=detect).props("flat dense")
            check()
            ui.input("Python for benchmark jobs (blank: the GUI's own Python)", value=draft["bench_python"],
                     on_change=lambda e: draft.update(bench_python=(e.value or "").strip())) \
                .props("dense outlined").classes("w-full") \
                .tooltip("The experiments README asks for its own environment, with that repository's GP+ "
                         "installed. Point this at that environment's python.exe.")
            with ui.row().classes("w-full gap-3"):
                number_field("Timeout per job (hours)", value=draft["timeout_hours"], min=0.01, step=1,
                             on_commit=lambda v: draft.update(timeout_hours=float(v))) \
                    .props("dense outlined").classes("w-48")
                number_field("Live view refresh (s)", value=draft["refresh_s"], min=0.25, max=10, step=0.25,
                             on_commit=lambda v: draft.update(refresh_s=float(v))) \
                    .props("dense outlined").classes("w-48")
            ui.separator()
            self.settings_runs(draft)
            ui.separator()
            self.settings_layout(layout)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")

                def save():
                    for k, v in draft.items():
                        setattr(SETTINGS, k, v)
                    SETTINGS.save()
                    for problem in metrics.register_user_metrics(SETTINGS.custom_metrics):
                        self.log(f"[custom metric] {problem}")
                        ui.notify(problem, type="warning")
                    self.sync_verbosity()
                    self.log(f"Settings saved: GPplus verbosity {SETTINGS.verbosity}.")
                    dialog.close()
                    self.runs_list.refresh()
                    self.apply_layout(layout)

                ui.button("Save", icon="save", on_click=save).props("unelevated")
        dialog.open()

    # ------------------------------------------------------------------ "!" when the code on disk is newer
    def check_updates(self) -> None:
        """Local: the GUI's or GP+'s checkout moved or its files changed since this process started. Remote: the
        branch's upstream has newer commits (read-only check in the background, see start_upstream_checks)."""
        notes, remote = [], []
        for snap in updates.SNAPSHOTS:
            try:
                change = updates.check(snap)
            except Exception:  # noqa: BLE001  (never disturb the app over this)
                change = None
            if change:
                notes.append(updates.describe(change))
        for r in list(UPSTREAM.values()):
            if r:
                remote.append(f"Update available on {r['remote']} for {r['label']} "
                              f"({r['local'][:7]} here, {r['remote_commit'][:7]} there): run git pull, then Restart.")
        lines = notes + remote
        for line in lines:
            if line not in self._update_logged:
                self._update_logged.add(line)
                self.log(f"[update] {line}")
        self._update_note = "\n".join(lines)
        if not lines:
            self.update_badge.set_visibility(False)
            self.update_tip.text = self._restart_tip
            self.restart_btn.set_visibility(can_restart())
            return
        self.update_badge.props(f"color={'orange' if notes else 'light-blue-6'}")
        self.update_badge.text = "!" if notes else "↑"
        self.update_badge.set_visibility(True)
        self.restart_btn.set_visibility(True)
        extra = ("" if not notes else "\nRuns already use the new code on disk (each run starts a new Python); "
                 "restart to update the app itself.")
        self.update_tip.text = ("Newer code than this build:\n" + self._update_note + extra
                                + ("\nClick to restart." if can_restart() else
                                   "\nClose and start gpplus-gui again to load it."))

    def show_update_note(self) -> None:
        ui.notify(self._update_note or "This build is current.", multi_line=True, timeout=10000)

    def settings_runs(self, draft: dict) -> None:
        """Settings > Runs: the copy of every run (so the Runs menu can reopen each) and the run overlay."""
        ui.label("Runs").classes("font-medium")
        ui.checkbox("Keep a copy of every run in the project folder's runs/<model name>/ folder",
                    value=draft["archive_runs"], on_change=lambda e: draft.update(archive_runs=bool(e.value))) \
            .props("dense").classes("text-sm") \
            .tooltip("The script always writes <model>.gprun, so the next run with the same name replaces it. "
                     "With this on, each run is also copied as <model>_<date-time>.gprun, and every run in the "
                     "Runs menu can be reopened, overlaid or deleted.")
        with ui.row().classes("items-center gap-2"):
            number_field("Keep at most this many runs per model (0 = all)", value=draft["keep_runs"], min=0,
                         step=1, format="%d", integer=True,
                         on_commit=lambda v: draft.update(keep_runs=int(v or 0))) \
                .props("dense outlined").classes("w-80") \
                .tooltip("Oldest copies are deleted first, after each run. Only the copies in runs/ are deleted, "
                         "never the script's own files.")
        ui.checkbox("Include the computer's name in each run's Run info",
                    value=draft["include_hostname"], on_change=lambda e: draft.update(include_hostname=bool(e.value))) \
            .props("dense").classes("text-sm") \
            .tooltip("Run info records when a run happened, the software versions and the computer (CPU, cores, "
                     "RAM, GPU). Turn this off to leave the computer's name out, e.g. before sharing run files.")
        ui.checkbox("Check the branch's upstream (e.g. origin/main on GitHub) for updates",
                    value=draft["check_upstream"], on_change=lambda e: draft.update(check_upstream=bool(e.value))) \
            .props("dense").classes("text-sm") \
            .tooltip("Read only: git ls-remote asks the upstream for its newest commit; nothing is fetched, pulled or "
                     "changed. A blue ↑ on the Restart button means run git pull, then Restart. Branches without "
                     "an upstream (a local dev branch) are skipped. Local changes (new commits, edited files) always "
                     "show an orange !.")
        number_field("Check every (hours)", value=draft["check_upstream_hours"], min=0.25, max=168, step=1,
                     on_commit=lambda v: draft.update(check_upstream_hours=float(v))).props("dense outlined") \
            .classes("w-48")
        ui.checkbox("Allow run overlay: draw another run over the Training view's plots (Runs menu)",
                    value=draft["allow_overlay"], on_change=lambda e: draft.update(allow_overlay=bool(e.value))) \
            .props("dense").classes("text-sm")

    def settings_layout(self, layout: dict) -> None:
        """Settings > Layout: every layout choice, defaults = the usual look. Saved in ~/.gpplus_gui/ui.json."""
        with ui.row().classes("w-full items-center"):
            ui.label("Layout").classes("font-medium")
            ui.space()
            ui.button("Reset layout to defaults", icon="restart_alt",
                      on_click=lambda: self.apply_layout(None)).props("flat dense no-caps size=sm") \
                .tooltip("Every choice below and the remembered panel sizes (closes Settings and reloads the page)")
        ui.label("Applied when you press Save: the page reloads (your data, settings and results stay). "
                 "Panel sizes you drag are remembered by themselves.").classes("text-xs text-grey-7")

        def pick(key, label, tip=""):
            el = ui.select(CHOICES[key], label=label, value=layout[key],
                           on_change=lambda e: layout.update({key: e.value})) \
                .props("dense outlined options-dense").classes("w-full")
            if tip:
                el.tooltip(tip)

        with ui.grid(columns=2).classes("w-full gap-2"):
            pick("step_style", "Builder steps", "Vertical sections: the three sections stacked on the left; open "
                 "as many as you like; each one's Open editor shows its view on the right. Vertical stepper: one "
                 "section at a time, and the view on the right follows the step. One row: the sections side by "
                 "side at the top of the builder, steps below them.")
            pick("substep_style", "Sub-sections",
                 "The steps inside each section (Load, Variables, Preprocessing; Kernel, ...): dropdowns stacked "
                 "vertically that open and close on their own, or tabs in one row that show one step at a time.")
            pick("console_side", "Console position")
            pick("console_start", "Console when the app opens",
                 "The console can be folded to one line (click its title). This picks how it starts.")
            pick("chips", "Experiment bar: setup chips")
            pick("code_mode", "Code panel")
            ui.select({k: k for k in CODE_WIDTHS}, label="Code panel width", value=layout["code_width"],
                      on_change=lambda e: layout.update(code_width=e.value)).props("dense outlined options-dense")
            pick("density", "Density")
            ui.select({v: f"{v}%" for v in TEXT_SIZES}, label="Text size", value=layout["text_size"],
                      on_change=lambda e: layout.update(text_size=int(e.value))) \
                .props("dense outlined options-dense")
            number_field("Builder panel width (px)", value=layout["builder_width"], min=320, max=1200, step=20,
                         format="%d", integer=True, on_commit=lambda v: layout.update(builder_width=int(v))) \
                .props("dense outlined")
        with ui.row().classes("gap-4"):
            ui.checkbox("Night mode (also the sun / moon button in the header)", value=layout["dark"],
                        on_change=lambda e: layout.update(dark=bool(e.value))).props("dense")
            ui.checkbox("Show the experiment bar", value=layout["show_bar"],
                        on_change=lambda e: layout.update(show_bar=bool(e.value))).props("dense").classes("text-sm")
            ui.checkbox("Training view: \"Show and order\" panel open", value=layout["show_order_open"],
                        on_change=lambda e: layout.update(show_order_open=bool(e.value))) \
                .props("dense").classes("text-sm")
            ui.checkbox("Colour every fold when showing all folds", value=layout["color_all_folds"],
                        on_change=lambda e: layout.update(color_all_folds=bool(e.value))).props("dense") \
                .classes("text-sm").tooltip("Off: with every fold ticked (4 or more folds), all use the blue / red "
                                            "scheme; 2-3 folds are always coloured apart. On: a colour pair each "
                                            "(more than 10 folds: grey restarts, coloured picks).")
            ui.checkbox("Plot box outlines", value=layout["plot_outlines"],
                        on_change=lambda e: layout.update(plot_outlines=bool(e.value))) \
                .props("dense").classes("text-sm").tooltip("A light grey outline around each plot in the Training view")

    def apply_layout(self, layout: Optional[dict]) -> None:
        """Save the Layout choices (None: reset them and the panel sizes) and rebuild the page with them."""
        if layout is None:
            self.prefs.reset_layout()
        else:
            for k, v in layout.items():
                setattr(self.prefs, k, v)
        changed = layout is None or self.prefs.layout() != UiPrefs.load().layout()
        self.prefs.checked().save()
        self._prefs_dirty = False
        if not changed:
            return
        if self.runner.running:
            ui.notify("Layout saved: it applies when you reload the page after the run (F5).", type="info")
            return
        if SETTINGS.restore_session:
            SESSION.save(self.s)
        ui.navigate.reload()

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
        self.variables_list()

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
        ui.label(kflow.VARIANT_NOTE).classes("text-xs text-grey-7")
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

    # ------------------------------------------------------------------ viz
    def build_viz(self) -> None:
        views = {"data": self.data_view, "prep": self.prep_view, "cov": self.cov_panel, "model": self.model_view,
                 "hyper": self.hyper_view, "train": self.training_view}
        with ui.column().classes("w-full h-full gap-0"):
            with ui.tabs(value="data", on_change=lambda e: self.on_section(e.value, "right")) \
                    .classes("w-full gp-sections").props("dense inline-label no-caps align=left") as self.section_tabs:
                for sec, d in SECTIONS.items():
                    ui.tab(sec, label=d["title"], icon=d["icon"]).classes(f"text-{d['color']}")
            with ui.tab_panels(self.section_tabs, value="data").classes("w-full grow").props("keep-alive") \
                    .style("overflow: hidden"):
                for sec, d in SECTIONS.items():
                    with ui.tab_panel(sec).classes("p-0 h-full"):
                        with ui.column().classes("w-full h-full gap-0"):
                            first = next(iter(d["views"]))
                            with ui.tabs(value=first, on_change=lambda e, sec=sec: self.on_step(sec, e.value, "right")) \
                                    .props(f"dense no-caps inline-label align=left active-color={d['color']} "
                                           f"indicator-color={d['color']}") \
                                    .classes("w-full gp-views text-grey-8 gp-soft") as tabs:
                                for key, (label, icon) in d["views"].items():
                                    ui.tab(key, label=label, icon=icon)
                            if len(d["views"]) == 1:
                                tabs.set_visibility(False)
                            self.view_tabs[sec] = tabs
                            with ui.tab_panels(tabs, value=first).classes("w-full grow") \
                                    .style("overflow: auto").props("keep-alive"):
                                for key in d["views"]:
                                    with ui.tab_panel(key).classes("p-2"):
                                        views[key]()

    def cov_panel(self) -> None:
        self.composer.build()
        with ui.row().classes("w-full items-start gap-4 mt-2"):
            with ui.column().classes("gap-1").style("flex: 1 1 300px; min-width: 300px"):
                self.composer.equation_panel()
            with ui.column().style("flex: 0 0 auto"):
                self.cov_view()

    @ui.refreshable
    def data_view(self) -> None:
        df = self.s.df
        if df is None:
            ui.label("Load data to see each variable here.").classes("text-grey-7")
            return
        ui.label(f"{len(df)} rows x {len(df.columns)} columns. Click a variable's plot to switch it off or on.") \
            .classes("text-sm text-grey-8")
        self.raw_matrix()
        self.view_sets_panel()
        head = df.head(50)
        rows = [{c: (None if v is None or (isinstance(v, float) and v != v) else
                     (float(f"{v:.6g}") if isinstance(v, float) else v)) for c, v in r.items()}
                for r in head.astype(object).to_dict("records")]
        ui.table(rows=[{**r, "id": i} for i, r in enumerate(rows)],
                 columns=[{"name": c, "label": c, "field": c} for c in df.columns],
                 title="First 50 rows").props("dense flat bordered").classes("w-full mt-2")

    @ui.refreshable
    def view_sets_panel(self) -> None:
        """Groups of checkboxes (view sets): which rows (both, train, test, folds) and which plots to show."""
        df, spec = self.s.df, self.s.spec
        if df is None:
            return
        self._sync_views()
        subs = dataviews.subsets(df, spec)
        by_key = {s.key: s for s in subs}
        ui.label("View sets: tick a set to show it. In each set, tick the rows to compare (each one becomes a "
                 "colour on every plot) and the plots to show; drag a plot's checkbox to reorder. Train and test come from the train/test label "
                 "column (or the test set + folds made in the Preprocessing view), or from the random split there.").classes("text-xs text-grey-8 mt-1")
        with ui.row().classes("items-center gap-3"):
            for i, vs in enumerate(self.view_sets):
                ui.checkbox(f"Set {i + 1}", value=vs.enabled,
                            on_change=lambda e, v=vs: self._set_view(v, "enabled", e.value)).props("dense")
            ui.button("Add set", icon="add", on_click=self._add_view_set).props("flat dense no-caps size=sm")
        for i, vs in enumerate(self.view_sets):
            if vs.enabled:
                self._view_set(i, vs, subs, by_key)

    def _sync_views(self) -> None:
        if self._views_df is not self.s.df:  # new data: start again from the defaults
            self._views_df, self.view_sets, self.var_order = self.s.df, dataviews.default_sets(), None

    def _order(self, keys: list[str]) -> list[str]:
        return dataviews.ordered(keys, self.var_order, self.s.spec)

    def _drag_chip(self, key: str, label: str, value: bool, on_change) -> None:
        """A checkbox that can be dragged onto another one to reorder the variables (in both tabs)."""
        chip = ui.row().classes("items-center gap-0 no-wrap rounded pr-1 cursor-move").props('draggable="true"') \
            .style("border: 1px dashed transparent")
        chip.on("dragstart", lambda _, k=key: setattr(self, "_drag_key", k))
        chip.on("dragover.prevent", lambda _: None)
        chip.on("dragenter", lambda _, c=chip: c.style("border-color: #4f6fd9"))
        chip.on("dragleave", lambda _, c=chip: c.style("border-color: transparent"))
        chip.on("drop", lambda _, k=key: self._drop_on(k))
        with chip:
            ui.icon("drag_indicator", size="16px", color="grey-5")
            ui.checkbox(label, value=value, on_change=on_change).props("dense")
        chip.tooltip("Drag onto another variable to change the order")

    def _drop_on(self, target: str) -> None:
        src, self._drag_key = self._drag_key, None
        if src is None or src == target:
            self.view_sets_panel.refresh()
            return
        self.var_order = dataviews.move(self.var_order, self.s.spec, src, target)
        self.view_sets_panel.refresh()
        self.prep_view.refresh()

    def _reset_order(self) -> None:
        self.var_order = None
        self.view_sets_panel.refresh()
        self.prep_view.refresh()

    def _set_view(self, vs, attr: str, value) -> None:
        setattr(vs, attr, value)
        self.view_sets_panel.refresh()

    def _add_view_set(self) -> None:
        self.view_sets.append(dataviews.ViewSet(enabled=True))
        self.view_sets_panel.refresh()

    def _toggle_subset(self, vs, key: str, on: bool) -> None:
        (vs.subsets.add if on else vs.subsets.discard)(key)
        self.view_sets_panel.refresh()

    def _toggle_plot(self, vs, key: str, on: bool) -> None:
        dataviews.toggle_plot(vs, self.s.spec, key, on)
        self.view_sets_panel.refresh()

    def _all_plots(self, vs, on: bool) -> None:
        vs.plots = {k for k, _, _ in dataviews.plot_options(self.s.spec)} if on else set()
        self.view_sets_panel.refresh()

    def _view_set(self, i: int, vs, subs, by_key) -> None:
        df, spec = self.s.df, self.s.spec
        chosen = [s for s in subs if s.key in vs.subsets]
        options = dataviews.plot_options(spec)
        keys = self._order([k for k, _, _ in options])
        labels = {k: label for k, label, _ in options}
        shown = self._order(dataviews.shown_plots(vs, spec))
        with ui.card().props("flat bordered").classes("w-full p-2 mt-2 gap-1"):
            with ui.row().classes("items-center gap-x-3 gap-y-0 w-full"):
                ui.label(f"Set {i + 1}").classes("text-sm font-medium mr-1")
                ui.label("Rows:").classes("text-xs text-grey-8")
                for s in subs:
                    with ui.row().classes("items-center gap-0 no-wrap"):
                        ui.html(f'<span style="display:inline-block;width:10px;height:10px;border-radius:2px;'
                                f'background:{s.colour}"></span>', sanitize=False)
                        ui.checkbox(f"{s.label} ({int(s.mask.sum())})", value=s.key in vs.subsets,
                                    on_change=lambda e, v=vs, k=s.key: self._toggle_subset(v, k, e.value)).props("dense")
                ui.space()
                ui.switch("Share of rows (%)", value=vs.share,
                          on_change=lambda e, v=vs: self._set_view(v, "share", e.value)) \
                    .props("dense").classes("text-xs") \
                    .tooltip("On: each subset's bars add up to 100%, so subsets of different sizes compare fairly. "
                             "Off: row counts.")
            with ui.expansion(f"Plots ({len(shown)} of {len(options)})", value=len(options) <= 12) \
                    .props("dense").classes("w-full text-xs"):
                with ui.row().classes("items-center gap-x-3 gap-y-0"):
                    ui.button("All", on_click=lambda v=vs: self._all_plots(v, True)).props("flat dense no-caps size=sm")
                    ui.button("None", on_click=lambda v=vs: self._all_plots(v, False)).props("flat dense no-caps size=sm")
                    for key in keys:
                        self._drag_chip(key, labels[key], key in shown,
                                        lambda e, v=vs, k=key: self._toggle_plot(v, k, e.value))
                    if self.var_order is not None:
                        ui.button("Reset order", on_click=self._reset_order).props("flat dense no-caps size=sm") \
                            .tooltip("Outputs first, then the data's column order")
            if not chosen and any(k != dataviews.SPLIT_PLOT for k in shown):
                ui.label("Tick at least one set of rows to see the variables.").classes("text-xs text-grey-7")
            roles = {v.name: v.role for v in spec.variables}
            with ui.grid().classes("w-full gap-2").style("grid-template-columns: repeat(auto-fill, minmax(240px, 1fr))"):
                for key in shown[:MAX_CARDS]:
                    if key == dataviews.SPLIT_PLOT:
                        self._split_card(df, spec)
                    elif chosen:
                        self._variable_card(key, roles.get(key, "ignore"), df[key], chosen, vs.share)
            if len(shown) > MAX_CARDS:
                ui.label(f"Showing the first {MAX_CARDS} plots.").classes("text-xs text-grey-7")

    def _variable_card(self, name: str, role: str, col, chosen, share: bool) -> None:
        unused = role == "ignore"
        with ui.card().classes("p-2" + (" gp-soft2" if unused else "")).props("flat bordered"):
            with ui.row().classes("items-center justify-between w-full no-wrap gap-1"):
                ui.label(name).classes("text-sm font-medium truncate"
                                       + (" text-grey-6 line-through" if unused else ""))
                with ui.row().classes("items-center no-wrap gap-0"):
                    self._role_dropdown(name, role)
                    if not unused:
                        ui.button(icon="close", on_click=lambda n=name: self.set_role(n, "ignore")) \
                            .props("flat round dense size=xs color=grey-7") \
                            .classes("ml-1 opacity-30 hover:opacity-100").tooltip("Set to Not used")
            with ui.column().classes("w-full gap-0" + (" opacity-30 grayscale" if unused else "")):
                self._variable_chart(role, col, chosen, share)

    def _role_dropdown(self, name: str, role: str) -> None:
        """The plot card's type badge: a compact dropdown with the same choices as the Variables list."""
        with ui.button(ROLE_LABELS[role], color=ROLE_COLORS[role]) \
                .props("dense unelevated no-caps size=sm icon-right=arrow_drop_down padding='0 2px 0 6px'").classes("text-xs") \
                .tooltip("Change this variable's type"):
            with ui.menu().props("dense"):
                for key, label in ROLE_LABELS.items():
                    ui.menu_item(label, on_click=lambda n=name, k=key: self.set_role(n, k)) \
                        .props("dense").classes("text-sm" + (" text-weight-bold" if key == role else ""))

    def _variable_chart(self, role: str, col, chosen, share: bool) -> None:
        numeric = col.dtype.kind in "fiu" and role not in ("categorical", "source")
        if numeric:
            cats, heights = dataviews.compare_numeric(col.to_numpy(), chosen, share=share)
            cats = [f"{c:.3g}" for c in cats]
        else:
            cats, heights = dataviews.compare_categorical(col.to_numpy(), chosen, share=share)
        _compare_chart(cats, [(s.label, heights.get(s.key, []), s.colour) for s in chosen], share, levels=not numeric)

    def _split_card(self, df, spec) -> None:
        labels, counts = dataviews.split_counts(df, spec)
        colours = split_colours(labels)
        total = max(sum(counts), 1)
        with ui.card().classes("p-2").props("flat bordered"):
            with ui.row().classes("items-center justify-between w-full no-wrap"):
                ui.label(spec.split_column).classes("text-sm font-medium truncate")
                ui.badge("Train/test split", color=ROLE_COLORS["split"]).classes("text-xs")
            ui.echart({
                "grid": {"left": 40, "right": 10, "top": 12, "bottom": 24},
                "tooltip": {"trigger": "axis"},
                "xAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 9}},
                "yAxis": {"type": "value", "axisLabel": {"fontSize": 9}},
                "series": [{"type": "bar", "barCategoryGap": "20%",
                            "data": [{"value": c, "itemStyle": {"color": colours[k]}} for k, c in zip(labels, counts)],
                            "label": {"show": True, "position": "top", "fontSize": 9,
                                      "formatter": "{c}"}}],
                "animation": False,
            }).classes("w-full h-28")
            ui.label("Rows per label: " + ", ".join(f"{k} {100 * c / total:.0f}%" for k, c in zip(labels, counts))) \
                .classes("text-xs text-grey-7")

    def raw_matrix(self) -> None:
        spec, df = self.s.spec, self.s.df
        inputs = [v for v in spec.variables if v.role in ("continuous", "categorical", "source")]
        outputs = [v for v in spec.variables if v.role == "output"]
        if not inputs and not outputs:
            return
        x_cols = [Column(v.name, df[v.name].to_numpy(), v.role) for v in inputs]
        y_cols = [Column(v.name, df[v.name].to_numpy(), "output") for v in outputs]
        split = df[spec.split_column].astype(str).to_numpy() if spec.split_column else None
        with ui.card().props("flat bordered").classes("p-2 mb-2"):
            ui.label("The data the GP will see: each row is a sample. Darker = larger value "
                     "(purple / teal shades = category levels). Hover a cell for its value."
                     + (" The split bar shows how the rows divide into the test set and each training fold." if split is not None else "")).classes("text-xs text-grey-8")
            ui.html(matrix_svg(x_cols, y_cols, split=split), sanitize=False).style("max-width: 100%; overflow-x: auto")

    def scaled_matrix(self, design, prep) -> None:
        kinds = ["continuous"] * len(design.feature_names)
        for group in design.cat_cols:
            for j in group:
                kinds[j] = "categorical"
        for j in design.source_cols:
            kinds[j] = "source"
        x_cols = [Column(name, prep.X_train[:, j], kinds[j]) for j, name in enumerate(design.feature_names)]
        y_cols = [Column(self.s.spec.output, prep.y_train, "output")]
        with ui.card().props("flat bordered").classes("p-2 mb-2"):
            ui.label("Training data after the split, scaling and one-hot encoding: this is exactly the "
                     "X_train and y_train passed to GPR.").classes("text-xs text-grey-8")
            ui.html(matrix_svg(x_cols, y_cols, x_label="X_train", y_label="y_train", x_unit="columns"), sanitize=False) \
                .style("max-width: 100%; overflow-x: auto")

    # ---- train / test split (top of the Preprocessing view)
    def split_panel(self) -> None:
        """Random split, or a fixed test set + nested training folds, or the data's own label column."""
        s, pp = self.s, self.s.spec.preprocess
        n = len(s.df)
        file_col = s.file_split_column
        with ui.card().props("flat bordered").classes("p-2 mb-2 w-full gap-1"):
            with ui.row().classes("items-center gap-2 w-full"):
                ui.icon("call_split", color="brown-6", size="20px")
                ui.label("Train / test split").classes("text-sm font-medium")
                if file_col is None:
                    ui.space()
                    ui.toggle({"random": "Random split", "folds": "Test set + folds"},
                              value="folds" if s.fold_spec is not None else "random",
                              on_change=lambda e: self.set_split_mode(e.value)) \
                        .props("dense no-caps size=sm toggle-color=brown-6")
            if file_col is not None:
                ui.label(f"Comes from the data's '{file_col}' column. To make a test set and folds here instead, "
                         f"set '{file_col}' to 'Not used' under Data > Variables.").classes("text-xs text-brown-8")
            elif s.fold_spec is not None:
                self._fold_fields(s.fold_spec, n)
            else:
                with ui.row().classes("items-center gap-3 w-full"):
                    number_field("Test fraction", bind=(pp, "test_fraction"), min=0, max=0.8, step=0.05, format="%.2f",
                                 on_commit=lambda _: self.touch()).props("dense").classes("w-28")
                    number_field("Seed", bind=(pp, "seed"), min=0, step=1, format="%d", integer=True,
                                 on_commit=lambda _: self.touch()).props("dense").classes("w-24")
                    ui.switch("Shuffle", value=pp.shuffle,
                              on_change=lambda e: (setattr(pp, "shuffle", e.value), self.touch()))
                ui.label("Or pick 'Test set + folds' for one fixed test set and several training sets, "
                         "as in the benchmark experiments.").classes("text-xs text-grey-7")
            if pp.n_folds > 1:
                with ui.row().classes("items-center gap-3 w-full"):
                    number_field("Preview / train fold", bind=(pp, "train_fold"), min=1, step=1, format="%d",
                                 integer=True, clamp=lambda v: min(v, max(1, pp.n_folds)),
                                 on_commit=lambda _: self.touch()).props("dense").classes("w-36")
                    ui.switch("Run every fold (one model each)", value=pp.run_all_folds,
                              on_change=lambda e: (setattr(pp, "run_all_folds", e.value), self.touch()))
                    ui.label(f"{pp.n_folds} folds in the data").classes("text-xs text-grey-7")

    def _fold_fields(self, fs: "folds.FoldSpec", n: int) -> None:
        draft = folds.FoldSpec(**fs.to_dict())
        commit = lambda _: self.apply_folds(draft)  # noqa: E731
        with ui.row().classes("items-center gap-3 w-full"):
            number_field("Test rows", bind=(draft, "n_test"), min=0, max=n - 1, step=10, format="%d", integer=True,
                         on_commit=commit).props("dense").classes("w-28") \
                .tooltip("The fixed test set: the first rows of one seeded shuffle. It does not change with the folds.")
            number_field("Folds", bind=(draft, "n_folds"), min=1, max=1000, step=1, format="%d", integer=True,
                         on_commit=commit).props("dense").classes("w-24") \
                .tooltip("Independent training sets that share the test set. Nested: fold k is the same "
                         "whether you ask for 5 or 20 folds, and no row is used twice.")
            number_field("Training rows per fold", bind=(draft, "n_train"), min=1, step=10, format="%d",
                         integer=True, on_commit=commit).props("dense").classes("w-40")
            number_field("Seed", bind=(draft, "seed"), min=0, step=1, format="%d", integer=True,
                         on_commit=commit).props("dense").classes("w-20")
        with ui.row().classes("items-center gap-2 w-full"):
            ui.label(fs.summary(n) + f" (of {n:,}).").classes("text-xs text-grey-8")
            ui.space()
            ui.button("Suggest sizes", icon="auto_fix_high",
                      on_click=lambda: self.apply_folds(folds.suggest(n, fs.n_folds, fs.seed, fs.column))) \
                .props("flat dense no-caps size=sm") \
                .tooltip(f"Test: 20% of the rows (at most {folds.DEFAULT_TEST_CAP:,}). Each fold: the rest shared "
                         f"evenly (at most {folds.DEFAULT_TRAIN_CAP:,} rows).")
            ui.button("Save table with folds", icon="save", on_click=self.save_folds_table) \
                .props("flat dense no-caps size=sm") \
                .tooltip("Writes a CSV copy of the data with the label column to the project folder. "
                         "Not needed for training or the exported script: they rebuild the same labels.")
        ui.label(f"The '{fs.column}' column is added in memory only; your data file is not changed.") \
            .classes("text-xs text-grey-7")

    def set_split_mode(self, mode: str) -> None:
        try:
            if mode == "folds":
                fs = self._last_folds or folds.suggest(len(self.s.df), seed=self.s.spec.preprocess.seed)
                self.s.set_folds(folds.FoldSpec(**fs.to_dict()))
                self.log(f"Train/test split: {self.s.fold_spec.summary(len(self.s.df))}, seed {fs.seed}")
            else:
                self._last_folds = self.s.fold_spec or self._last_folds
                self.s.set_folds(None)
                self.log("Train/test split: random")
            self.s.code_override = None
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not make the folds", exc)
            self.prep_view.refresh()

    def apply_folds(self, fs: "folds.FoldSpec") -> None:
        try:
            self.s.set_folds(folds.FoldSpec(**fs.to_dict()))
            self.s.code_override = None
            self.log(f"Train/test split: {self.s.fold_spec.summary(len(self.s.df))}, seed {fs.seed}")
        except ValueError as exc:
            ui.notify(str(exc), type="warning", multi_line=True)
            self.prep_view.refresh()  # back to the settings in use

    def save_folds_table(self) -> None:
        fs, s = self.s.fold_spec, self.s
        if fs is None:
            return
        try:
            stem = Path(s.spec.data.path).stem if s.spec.data.path else s.spec.name
            folder = s.out_dir / "data"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{stem}_{fs.column}_test{fs.n_test}_{fs.n_folds}x{fs.n_train}_seed{fs.seed}.csv"
            s.df.to_csv(path, index=False)
            self.log(f"Saved the table with its '{fs.column}' column to {path}")
            ui.notify(f"Saved {path.name}", type="positive")
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not save the table", exc)

    @ui.refreshable
    def prep_view(self) -> None:
        if self.s.df is None:
            ui.label("Load data and pick inputs and an output to preview preprocessing.").classes("text-grey-7")
            return
        self.split_panel()
        if self.s.spec.problems():
            ui.label("Pick inputs and an output to preview preprocessing.").classes("text-grey-7")
            return
        try:
            design, prep = self.s.design(), self.s.prepared()
        except Exception as exc:  # noqa: BLE001
            ui.label(f"Cannot preprocess yet: {exc}").classes("text-negative")
            return
        self.scaled_matrix(design, prep)
        self._sync_views()
        names = self._order(self.s.spec.continuous + [self.s.spec.output])
        with ui.row().classes("items-center gap-1 w-full"):
            ui.label("Show:").classes("text-sm text-grey-8 mr-1")
            for name in names:
                self._drag_chip(name, name, name not in self.prep_hidden,
                                lambda e, n=name: self.toggle_prep_card(n, e.value))
            if self.var_order is not None:
                ui.button("Reset order", on_click=self._reset_order).props("flat dense no-caps size=sm") \
                    .tooltip("Outputs first, then the data's column order")
        ui.label(f"{len(prep.train_idx)} training rows, {len(prep.test_idx)} test rows"
                 + (f", {design.dropped_rows} rows dropped for missing values" if design.dropped_rows else "")
                 + ". Each transform is fit on the training rows only.") \
            .classes("text-xs text-grey-7")
        onehot = self.s.spec.categorical + self.s.spec.sources
        if onehot:
            ui.label(f"Not transformed (one-hot encoded instead): {', '.join(onehot)}.").classes("text-xs text-purple-8")
        self.prep_cards(design, prep)

    def toggle_prep_card(self, name: str, show: bool) -> None:
        (self.prep_hidden.discard if show else self.prep_hidden.add)(name)
        self.prep_cards.refresh()

    @ui.refreshable
    def prep_cards(self, design, prep) -> None:
        spec, pp = self.s.spec, self.s.spec.preprocess
        warnings = categorical_warnings(self.s.df, spec)
        with ui.grid().classes("w-full gap-2").style("grid-template-columns: repeat(auto-fill, minmax(330px, 1fr))"):
            for name in self._order(spec.continuous + [spec.output]):
                if name in self.prep_hidden:
                    continue
                is_out = name == spec.output
                if is_out:
                    train, test = design.y[prep.train_idx], design.y[prep.test_idx]
                    after = prep.y_train
                else:
                    j = spec.continuous.index(name)
                    train, test = design.X[prep.train_idx, j], design.X[prep.test_idx, j]
                    after = prep.X_train[:, j]
                kind, params = pp.transform_for(name, is_output=is_out)
                custom = name in pp.overrides
                options = {k: v["label"] for k, v in TRANSFORMS.items() if v["output"] or not is_out}
                with ui.card().props("flat bordered").classes("p-2 gap-1"):
                    with ui.row().classes("items-center w-full no-wrap gap-2"):
                        ui.label(name).classes("text-sm font-medium truncate")
                        ui.badge("output" if is_out else "input", color="orange" if is_out else "primary")
                        if custom:
                            ui.badge("custom", color="grey-7")
                        ui.space()
                        if custom:
                            ui.button(icon="restart_alt", on_click=lambda n=name: self.reset_transform(n)) \
                                .props("flat dense round size=sm").tooltip("Back to the default transform")
                    if name in warnings:
                        with ui.row().classes("items-start no-wrap gap-1 bg-amber-1 rounded p-1"):
                            ui.icon("warning", color="amber-9", size="16px")
                            ui.label(warnings[name]).classes("text-xs text-amber-10")
                    builtin = PreprocessSpec.y_scaling if is_out else PreprocessSpec.x_scaling
                    ui.select(with_default(options, builtin), value=kind,
                              on_change=lambda e, n=name, tr=train: self.set_transform(n, e.value, tr)) \
                        .props("dense options-dense " + DEFAULT_PROPS).classes("w-full")
                    with ui.row().classes("w-full no-wrap gap-0"):
                        with ui.column().classes("w-1/2"):
                            _bar_chart(*histogram(train), "before", color="#d9485f", height="h-28")
                        with ui.column().classes("w-1/2"):
                            after_chart = _bar_chart(*histogram(after), "after", color="#2f9e6e", height="h-28")
                    err = ui.label("").classes("text-xs text-negative")
                    for pname in TRANSFORMS[kind]["params"]:
                        lo, hi, step = param_range(kind, pname, train)
                        value = float(params.get(pname, lo))
                        lbl = ui.label(f"{pname} = {value:.3g}").classes("text-xs")
                        lbl.tooltip(PARAM_HELP.get(pname, ""))
                        slider = ui.slider(min=lo, max=hi, step=step, value=min(max(value, lo), hi)).props("dense")
                        slider.on("update:model-value",
                                  lambda e, n=name, k=kind, pn=pname, tr=train, te=test, ch=after_chart, lb=lbl, er=err:
                                  self.preview_param(n, k, pn, e.args, tr, te, ch, lb, er), throttle=0.08)
                        slider.on("change", lambda e, n=name, k=kind, pn=pname: self.commit_param(n, k, pn, e.args))

    def _current_params(self, name: str, kind: str) -> dict:
        pk, params = self.s.spec.preprocess.transform_for(name, is_output=(name == self.s.spec.output))
        return params if pk == kind else {}

    def set_transform(self, name: str, kind: str, train) -> None:
        pp = self.s.spec.preprocess
        current, _ = pp.transform_for(name, is_output=(name == self.s.spec.output))
        if kind == current and name in pp.overrides:
            return
        default_kind = pp.y_scaling if name == self.s.spec.output else pp.x_scaling
        params = default_params(kind, train)
        if kind == default_kind and params == default_params(kind):
            pp.overrides.pop(name, None)
        else:
            pp.overrides[name] = {"kind": kind, "params": params}
        self.log(f"{name}: {TRANSFORMS[kind]['label']}")
        self.touch()

    def reset_transform(self, name: str) -> None:
        self.s.spec.preprocess.overrides.pop(name, None)
        self.log(f"{name}: back to the default transform")
        self.touch()

    def preview_param(self, name, kind, pname, value, train, test, chart, lbl, err) -> None:
        params = {**self._current_params(name, kind), pname: float(value)}
        lbl.text = f"{pname} = {float(value):.3g}"
        try:
            tr, _te, _ = transform_column(kind, params, train, test)
            centres, counts = histogram(tr)
            chart.options["xAxis"]["data"] = [f"{c:.3g}" for c in centres]
            chart.options["series"][0]["data"] = counts
            chart.update()
            err.text = ""
        except Exception as exc:  # noqa: BLE001
            err.text = str(exc)

    def commit_param(self, name, kind, pname, value) -> None:
        params = {**self._current_params(name, kind), pname: round(float(value), 6)}
        self.s.spec.preprocess.overrides[name] = {"kind": kind, "params": params}
        self.touch()

    @ui.refreshable
    def cov_view(self) -> None:
        problems = self.s.spec.problems(preview=True) if self.s.df is not None else []
        if self.s.df is None or problems:
            msg = "Pick inputs and an output to see the kernel's covariance matrix."
            if problems and problems[0].startswith("Kernel"):
                msg = "Fix the kernel expression above to see its covariance matrix."
            ui.label(msg).classes("text-grey-7")
            return
        try:
            design, prep = self.s.design(), self.s.prepared()
            if self.cov_kernel is None:
                self.cov_kernel = adapter.build_kernel(self.s.spec, design)
            X = prep.X_train
            if len(X) > MAX_HEATMAP_POINTS:
                X = X[np.linspace(0, len(X) - 1, MAX_HEATMAP_POINTS).astype(int)]
            if design.cont_cols:
                X = X[np.argsort(X[:, design.cont_cols[0]], kind="stable")]
            self.cov_points = X
            hypers = adapter.hyperparameters(self.cov_kernel, self.s.spec)
        except Exception as exc:  # noqa: BLE001
            ui.label(f"Cannot build the kernel: {exc}").classes("text-negative")
            return
        sort_by = self.s.spec.continuous[0] if self.s.spec.continuous else "row order"
        with ui.row().classes("w-full no-wrap gap-4"):
            with ui.column().classes("grow"):
                ui.label(f"Prior covariance K(x, x') on {len(X)} training points, sorted by {sort_by}. "
                         "Move the sliders to see how each hyperparameter shapes it.").classes("text-xs text-grey-8") \
                    .style("max-width: 400px")
                self.heatmap = ui.echart(self._heatmap_options()).style("height: 380px; width: 400px")
                self.psd_label = ui.label("").classes("text-xs").style("max-width: 400px")
                self._show_psd()
            with ui.scroll_area().classes("w-64").style("height: 420px"):
                for h in hypers:
                    with ui.column().classes("gap-0 w-full"):
                        lbl = ui.label(f"{h.label} = {h.value:.2f}").classes("text-xs")
                        ui.tooltip(h.help)
                        ui.slider(min=h.lo, max=h.hi, step=0.05, value=round(h.value, 2)) \
                            .props("dense").on(
                                "update:model-value",
                                lambda e, h=h, lbl=lbl: self.on_hyper(h, e.args, lbl),
                                throttle=0.1)
                ui.button("Reset", icon="restart_alt", on_click=self.reset_cov).props("flat dense")
                trained = self._trained_values()
                ui.button("Use the trained values", icon="model_training", on_click=self.use_trained_values) \
                    .props("flat dense no-caps").set_enabled(bool(trained))
                ui.label("from the run shown in the Training view" if trained else
                         "(train, or open a run, to use its values)").classes("text-xs text-grey-7")
        self.matrix_flow_panel(hypers, prep)

    def _trained_values(self) -> dict:
        """The shown run's selected restart as {(param, index): value} in the units the sliders use (log10 ...)."""
        run = getattr(self, "run", None)
        try:
            if run is None and self.s.run_path and Path(self.s.run_path).exists():
                run = GPRun(self.s.run_path)  # the run the Training view will show
            if run is None or run.selected is None or isinstance(run, multirun.MultiRun):
                return {}
            theta = np.asarray(run["theta_final"])[run.selected]
            return {(h["param"], int(h.get("index", 0))): float(v) for h, v in zip(run.manifest.get("hypers", []), theta)
                    if np.isfinite(v)}
        except Exception:  # noqa: BLE001
            return {}

    def use_trained_values(self) -> None:
        """Put the trained hyperparameters (and noise and mean) into the covariance view and the matrices."""
        vals = self._trained_values()
        if not vals or self.cov_kernel is None:
            return
        done = 0
        for h in adapter.hyperparameters(self.cov_kernel, self.s.spec):
            v = vals.get((f"covar_module.{h.param}", h.index))
            if v is not None:
                adapter.set_hyperparameter(self.cov_kernel, h.param, h.index, v)
                done += 1
        extra = {}
        for (param, _i), v in vals.items():
            if param.endswith("raw_noise"):
                # GP+'s log10 likelihood reports log10 of the noise; gpytorch's own reports the variance itself
                extra["noise"] = v if self.s.spec.kernel.likelihood != "gaussian" else float(np.log10(max(v, 1e-12)))
            elif param.endswith("raw_constant"):
                extra["c"] = v
        self._mf_trained = extra
        self.log(f"Covariance view: {done} trained kernel values from {Path(self.s.run_path).name}"
                 + (", noise and mean too" if extra else ""))
        if not done:
            ui.notify("The shown run's kernel does not match the Builder's kernel any more.", type="warning")
        self.cov_view.refresh()

    def matrix_flow_panel(self, hypers, prep) -> None:
        """The GP as matrices (matrixflow.py): building the model and one prediction, with the slider values."""
        self._mf = {"hypers": hypers, "y": np.asarray(prep.y_train, dtype=float).reshape(-1),
                    "X_test": np.asarray(prep.X_test, dtype=float) if prep.X_test is not None and len(prep.X_test)
                    else np.asarray(prep.X_train, dtype=float)}
        self._mf.update(getattr(self, "_mf_trained", None) or {})  # noise and mean of the shown run, if asked
        with ui.expansion("The GP as matrices: from X to y, and one prediction", icon="grid_view",
                          value="cov.matrix_flow" in set(self.prefs.open_steps.split(","))) \
                .props("dense").classes("w-full gp-substep mt-2") as exp:
            exp.on_value_change(lambda e: self._remember_open("matrix_flow", e.value))
            ui.label("Each block is a matrix with its real size under it (big ones are drawn shrunk). The values are "
                     "your data after preprocessing and the slider values above, so moving a slider changes K, the "
                     "draw of f and the prediction. Colours: light = small, dark = large (ε: red below 0, blue "
                     "above). Multi-output models and the trained values come later.").classes("text-xs text-grey-7")
            with ui.row().classes("items-center gap-4"):
                ui.label("Noise σ²ₙ (log10)").classes("text-xs")
                ui.slider(min=-8, max=1, step=0.1, value=round(float(self._mf.get("noise", -2.0)), 1)).props("dense label") \
                    .classes("w-48").on("update:model-value", lambda e: self._set_mf("noise", float(e.args)),
                                         throttle=0.15)
                n_test = len(self._mf["X_test"])
                ui.label(f"Test input x* (row of the {'test' if prep.X_test is not None and len(prep.X_test) else 'training'} set)") \
                    .classes("text-xs")
                ui.slider(min=0, max=max(n_test - 1, 0), step=1, value=0).props("dense label").classes("w-48") \
                    .on("update:model-value", lambda e: self._set_mf("row", int(e.args)), throttle=0.15)
            ui.label("1. Building the model").classes("text-xs font-medium mt-1")
            self.mf_build = ui.html().classes("w-full").style("overflow-x: auto")
            ui.label("2. One prediction: ŷ = c + k* (K + σ²ₙI)⁻¹ (y − c),  σ*² = k(x*, x*) − k* (K + σ²ₙI)⁻¹ k*ᵀ") \
                .classes("text-xs font-medium mt-1")
            self.mf_pred = ui.html().classes("w-full").style("overflow-x: auto")
        self._mf.setdefault("noise", -2.0)
        self._mf.setdefault("row", 0)
        self._update_matrix_flow()

    def _remember_open(self, key: str, value: bool) -> None:
        now = [x for x in self.prefs.open_steps.split(",") if x and x != f"cov.{key}"] + ([f"cov.{key}"] if value else [])
        self.prefs.update(open_steps=",".join(now))

    def _set_mf(self, key: str, value) -> None:
        self._mf[key] = value
        self._update_matrix_flow()

    def _update_matrix_flow(self) -> None:
        from . import matrixflow

        mf = getattr(self, "_mf", None)
        if not mf or getattr(self, "mf_build", None) is None or self.cov_kernel is None:
            return
        try:
            X = np.asarray(self.cov_points, dtype=float)
            y = mf["y"]
            Xtr = np.asarray(self.s.prepared().X_train, dtype=float)
            if len(X) != len(Xtr):  # the heat map thins big data; the matrices use the same rows
                idx = np.linspace(0, len(Xtr) - 1, len(X)).astype(int)
                y = y[idx]
            K = adapter.covariance(self.cov_kernel, X)
            noise = 10.0 ** float(mf["noise"])
            c = float(mf["c"]) if "c" in mf else (float(np.mean(y)) if len(y) else 0.0)
            self.mf_build.content = matrixflow.build_svg(X, adapter.hyperparameters(self.cov_kernel, self.s.spec),
                                                         K, noise, c)
            row = min(int(mf["row"]), len(mf["X_test"]) - 1)
            xs = mf["X_test"][row]
            Xp = Xtr if len(Xtr) <= 800 else Xtr[np.linspace(0, len(Xtr) - 1, 800).astype(int)]
            yp = mf["y"] if len(Xtr) <= 800 else mf["y"][np.linspace(0, len(Xtr) - 1, 800).astype(int)]

            def kfn(A, B):
                import torch

                with torch.no_grad():
                    return self.cov_kernel(torch.as_tensor(A, dtype=adapter.DTYPE),
                                           torch.as_tensor(B, dtype=adapter.DTYPE)).to_dense().cpu().numpy()
            svg, _, _ = matrixflow.predict_svg(Xp, yp, xs, kfn, noise, c if "c" in mf else float(np.mean(yp)))
            self.mf_pred.content = svg
        except Exception as exc:  # noqa: BLE001
            self.mf_build.content = f"<span class='text-negative text-xs'>Cannot draw the matrices: " \
                                    f"{html.escape(str(exc))}</span>"

    def _show_psd(self) -> None:
        """Say whether K is a valid covariance matrix (no negative eigenvalues)."""
        lam = self.cov_min_eig
        if lam is None:
            self.psd_label.text = ""
            return
        tol = 1e-8 * max(1.0, abs(self.cov_max))
        if lam >= -tol:
            self.psd_label.text = f"Valid covariance: smallest eigenvalue of K is {lam:.2g} (not negative)."
            self.psd_label.classes(replace="text-xs text-positive")
        else:
            self.psd_label.text = (f"Not a valid covariance: K has a negative eigenvalue ({lam:.3g}), so some "
                                   "combinations of points would get a negative variance.")
            self.psd_label.classes(replace="text-xs text-negative")

    def _heatmap_options(self) -> dict:
        K = adapter.covariance(self.cov_kernel, self.cov_points)
        try:
            self.cov_min_eig = float(np.linalg.eigvalsh(0.5 * (K + K.T)).min()) if np.isfinite(K).all() else None
        except np.linalg.LinAlgError:
            self.cov_min_eig = None
        self.cov_max = float(np.nanmax(np.abs(K))) if K.size else 1.0
        n = len(K)
        data = [[j, n - 1 - i, round(float(K[i, j]), 4)] for i in range(n) for j in range(n)]
        return {
            "animation": False,
            "tooltip": {"position": "top"},
            "grid": {"left": 10, "right": 70, "top": 10, "bottom": 10, "containLabel": False},
            "xAxis": {"type": "category", "data": list(range(n)), "show": False},
            "yAxis": {"type": "category", "data": list(range(n)), "show": False},
            "visualMap": {"min": float(min(np.nanmin(K), 0.0)), "max": float(max(np.nanmax(K), 1e-12)),
                          "calculable": True, "orient": "vertical", "right": 0, "top": "middle", "itemHeight": 200,
                          "inRange": {"color": (["#b2182b", "#f4a582"] if np.nanmin(K) < 0 else [])
                                      + ["#f7fcf0", "#ccebc5", "#7bccc4", "#2b8cbe", "#084081"]}},
            "series": [{"type": "heatmap", "data": data, "progressive": 0}],
        }

    def on_hyper(self, h: adapter.Hyper, value, lbl: ui.label) -> None:
        try:
            value = float(value)
            adapter.set_hyperparameter(self.cov_kernel, h.param, h.index, value)
            lbl.text = f"{h.label} = {value:.2f}"
            opts = self._heatmap_options()
            self.heatmap.options["series"] = opts["series"]
            self.heatmap.options["visualMap"] = opts["visualMap"]
            self.heatmap.update()
            self._show_psd()
            self._update_matrix_flow()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not update the kernel", exc)

    def reset_cov(self) -> None:
        self.cov_kernel = None
        self._mf_trained = None
        self.cov_view.refresh()

    @ui.refreshable
    def model_view(self) -> None:
        if self.s.df is None or self.s.spec.problems():
            ui.label("The model structure appears once data and variables are set.").classes("text-grey-7")
            return
        try:
            design, prep = self.s.design(), self.s.prepared()
            model = adapter.build_model(self.s.spec, design, prep.X_train, prep.y_train)
        except Exception as exc:  # noqa: BLE001
            ui.label(f"Cannot build the model: {exc}").classes("text-negative")
            return
        spec = self.s.spec
        lines = [f"Inputs: {len(design.feature_names)} columns in X, output: {spec.output}",
                 f"cont_cols = {design.cont_cols}  ({', '.join(spec.continuous) or 'none'})"]
        if design.cat_cols:
            lines.append(f"cat_cols = {design.cat_cols}  ({', '.join(spec.categorical)})")
        if design.source_cols:
            lines.append(f"source_cols = {design.source_cols}  ({', '.join(spec.sources)})")
        for name, levels in design.levels.items():
            lines.append(f"  {name} levels: {levels}")
        n_params = sum(p.numel() for p in model.parameters())
        lines.append(f"Trainable parameters: {n_params}")
        ui.code("\n".join(lines), language="text").classes("w-full text-xs")
        ui.code(str(model), language="text").classes("w-full text-xs")

    @ui.refreshable
    def hyper_view(self) -> None:
        spec, hy = self.s.spec, self.s.spec.hyper
        kinds = [k for k in hyper.relevant_kinds(spec) if k != "projection_matrix"]
        t = spec.train
        if self.hyper_starts is None and self.s.df is not None and not spec.problems(preview=True):
            try:
                design, prep = self.s.design(), self.s.prepared()
                model = adapter.build_model(spec, design, prep.X_train, prep.y_train)
                self.hyper_starts = hyper.starting_values(model, hy, t.num_inits, t.seed)
                self.hyper_note = ""
            except Exception as exc:  # noqa: BLE001
                self.hyper_starts, self.hyper_note = {}, f"Could not draw the restarts' starting values: {exc}"
        starts = self.hyper_starts or {}
        priors_on = spec.uses_priors
        with ui.row().classes("w-full items-center gap-3"):
            ui.label("Where the restarts start" + (", and the priors" if priors_on else "")) \
                .classes("text-sm font-medium")
            legend = [("init", "initializer density")] + ([("prior", "prior density")] if priors_on else []) \
                + [("start", f"start of each of the {t.num_inits} restarts (train seed {t.seed})")]
            for key, label in legend:
                with ui.row().classes("items-center gap-1"):
                    ui.element("div").style(f"width:12px;height:3px;background:{HYPER_COLORS[key]}")
                    ui.label(label).classes("text-xs text-grey-8")
        if not priors_on:
            ui.label(f"The loss is {OBJECTIVE_SHORT[t.objective]}, which uses no priors, so none are drawn. Pick MAP "
                     "(Loss, at the top of the settings on the left, or Trainer setup > Loss) to set priors and see "
                     "them here as red curves.").classes("text-xs text-grey-7")
        if self.s.df is None:
            ui.label("Load data to see the restarts' starting values; the densities are shown already.") \
                .classes("text-xs text-grey-7")
        if self.hyper_note:
            ui.label(self.hyper_note).classes("text-xs text-negative")
        ui.label("Grey bands: outside the hyperparameter's constraint (GP+'s default, or yours from the "
                 "settings on the left).").classes("text-xs text-grey-6")
        with ui.element("div").classes("w-full grid gap-2").style(
                "grid-template-columns: repeat(auto-fill, minmax(340px, 1fr))"):
            for kind in kinds:
                with ui.card().props("flat bordered").classes("p-1"):
                    ui.echart(chartzoom.add_zoom(self._hyper_chart(kind, starts.get(kind, [])),
                                                  {"right": 4, "itemSize": 10, "itemGap": 6})).classes("w-full h-56")
        if "projection_matrix" in hyper.relevant_kinds(spec):
            cfg = hyper.init_for(hy, "projection_matrix")
            params = ", ".join(f"{p} {cfg[p]:g}" for p, _, _ in hyper.INIT_METHODS[cfg["method"]][1])
            ui.label(f"Latent maps (MVMF): {hyper.INIT_METHODS[cfg['method']][0].lower()} start, {params}. "
                     "Each restart draws them with its own seed.").classes("text-xs text-grey-8 mt-2")

    def _hyper_chart(self, kind: str, starts: list) -> dict:
        hy, info = self.s.spec.hyper, hyper.KINDS[kind]
        cfg, prior = hyper.init_for(hy, kind), hyper.prior_for(hy, kind)
        if not self.s.spec.uses_priors:
            prior = {"kind": "none"}  # MLE: no prior curve, and the x range follows the initializer alone
        lo, hi = hyper.plot_range(kind, cfg, prior)
        flat = [v for run in starts for v in run]
        if flat:
            lo, hi = min(lo, min(flat) - 0.1), max(hi, max(flat) + 0.1)
        lo, hi = math.floor(lo * 2) / 2, math.ceil(hi * 2) / 2
        n = 241
        xs = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        series = []
        dens = hyper.init_density(cfg, xs)
        top = 1.0
        if dens is not None:
            top = max(dens) or 1.0
            series.append({"type": "line", "name": "initializer", "data": [[x, y] for x, y in zip(xs, dens)],
                           "showSymbol": False, "lineStyle": {"color": HYPER_COLORS["init"], "width": 2},
                           "areaStyle": {"color": HYPER_COLORS["init"], "opacity": 0.12}, "z": 2})
        elif cfg["method"] == "constant":
            series.append({"type": "line", "name": "initializer", "showSymbol": False,
                           "data": [[cfg["value"], 0], [cfg["value"], 1]],
                           "lineStyle": {"color": HYPER_COLORS["init"], "width": 2}})
        pd_ = hyper.prior_density(prior, xs)
        if pd_ is not None:
            top = max(top, max(pd_))
            series.append({"type": "line", "name": "prior", "data": [[x, y] for x, y in zip(xs, pd_)],
                           "showSymbol": False, "lineStyle": {"color": HYPER_COLORS["prior"], "width": 2,
                                                               "type": "dashed"}, "z": 3})
        if flat:
            pts = [[v, top * (0.04 + 0.05 * (j % 4))] for run in starts for j, v in enumerate(run)]
            series.append({"type": "scatter", "name": "restart starts", "data": pts, "symbolSize": 6,
                           "itemStyle": {"color": HYPER_COLORS["start"], "opacity": 0.7}, "z": 4})
        c_lo, c_hi = hyper.constraint_bounds(hyper.constraint_for(hy, kind, self.s.spec.kernel.likelihood))
        bands = ([[{"xAxis": lo}, {"xAxis": c_lo}]] if math.isfinite(c_lo) and c_lo > lo else []) + \
                ([[{"xAxis": c_hi}, {"xAxis": hi}]] if math.isfinite(c_hi) and c_hi < hi else [])
        if bands and series:
            series[0]["markArea"] = {"silent": True, "itemStyle": {"color": "rgba(0,0,0,0.06)"}, "data": bands}
        sub = ("ARD: dots of all inputs together" if kind == "raw_lengthscale" and flat and len(starts[0]) > 1
               else "")
        return {
            "title": {"text": info["label"], "subtext": sub, "left": 8, "top": 2,
                      "textStyle": {"fontSize": 12, "fontWeight": "normal"}, "subtextStyle": {"fontSize": 10}},
            "grid": {"left": 44, "right": 12, "top": 44 if sub else 32, "bottom": 26},
            "tooltip": {"trigger": "item"},
            "xAxis": {"type": "value", "min": math.floor(lo * 2) / 2, "max": math.ceil(hi * 2) / 2,
                      "axisLabel": {"fontSize": 10}},
            "yAxis": {"type": "value", "min": 0, "axisLabel": {"fontSize": 10}},
            "series": series,
            "animation": False,
        }

    # ------------------------------------------------------------------ console
    def build_console(self) -> None:
        """The console under the views. Fold it to a one-line bar (showing the last line) to give the views the
        height; drag its top edge to resize. Both are remembered."""
        with ui.column().classes("w-full h-full gap-0 px-2 pb-1") as self.console_box:
            with ui.row().classes("gp-console-head items-center w-full no-wrap gap-2"):
                self.console_toggle = ui.button(icon="expand_more", on_click=self.toggle_console) \
                    .props("flat dense round size=sm").tooltip("Fold or unfold the console")
                with ui.row().classes("items-center no-wrap gap-1 cursor-pointer").on("click", self.toggle_console):
                    ui.icon("terminal", size="18px")
                    ui.label("Console").classes("font-medium text-sm")
                self.run_status = ui.label("").classes("text-xs text-grey-7 shrink-0")
                self.last_line = ui.label("").classes("gp-last-line text-grey-7 grow min-w-0")
                ui.label("Verbose").classes("text-xs text-grey-7 shrink-0")
                self.verbose_select = ui.select(VERBOSE_MENU, value=self.verbose_level(), on_change=self.set_verbose) \
                    .props("dense outlined options-dense").classes("w-48 text-xs shrink-0") \
                    .tooltip("How much GPplus prints in the scripts the GUI runs. All five levels are in Settings.")
                self.follow = ui.switch("Follow", value=True).props("dense").classes("text-xs shrink-0") \
                    .tooltip("Keep scrolling to the newest output")
                ui.button(icon="delete_sweep", on_click=lambda: self.console.clear()).props("flat dense round size=sm") \
                    .tooltip("Clear")
            self.console = ui.log(max_lines=5000).classes("w-full text-xs gp-soft").style("flex: 1 1 0; min-height: 0")
        self._last_line = ""
        self._sync_console_head()
        self.log(f"GP+ GUI ready. GPplus {adapter.gpplus_version()}. Project folder: {self.s.project_dir}")

    @property
    def console_open(self) -> bool:
        return self.prefs.console_open

    def toggle_console(self) -> None:
        self.set_console_open(not self.console_open)

    def set_console_open(self, on: bool) -> None:
        self.console_split.value = self.prefs.console_height if on else CONSOLE_BAR
        self._remember(console_open=on)
        self._sync_console_head()

    def on_console_drag(self, e) -> None:
        """Dragging the console's top edge: taller than its title bar opens it (and sets its height)."""
        v = int(e.value or CONSOLE_BAR)
        on = v > CONSOLE_BAR + 24
        if on:
            self._remember(console_height=v)
        if on != self.prefs.console_open:
            self._remember(console_open=on)
            self._sync_console_head()

    def _sync_console_head(self) -> None:
        on, right = self.prefs.console_open, self.prefs.console_side == "right"
        icon = ("chevron_right" if on else "chevron_left") if right else ("expand_more" if on else "expand_less")
        self.console_toggle.props(f"icon={icon}")
        self.last_line.text = "" if on or right else self._last_line[:400]
        if right and not on:  # folded at the right: a thin strip with only the unfold button
            self.console_box.classes(add="gp-console-thin")
        elif right:
            self.console_box.classes(remove="gp-console-thin")

    def pump_console(self) -> None:
        lines = self.runner.drain()
        for line in lines:
            self.console.push(line)
        if lines:
            self._show_last_line(lines[-1])
        if lines and self.follow.value:
            ui.run_javascript(f'getElement({self.console.id}).$refs.qRef.setScrollPosition("vertical", 1e9)')
        running = self.runner.running
        if running:
            self.run_status.text = "running..."
            self.poll_live()
        elif self.run_status.text == "running...":
            self.run_status.text = f"finished (exit code {self.runner.return_code})"
            self.last_exit = self.runner.return_code
            self.end_live()
            self.after_run()
            if self.last_exit not in (None, 0) and not self.console_open:
                self.set_console_open(True)  # the error is in the console
            self.refresh_bar_status()
        if hasattr(self, "run_button"):
            self.run_button.set_enabled(not running)
            self.stop_button.set_enabled(running)
        if self.bar_run.enabled == running:
            self.bar_run.set_enabled(not running)
            self.bar_stop.set_enabled(running)

    # ------------------------------------------------------------------ code panel
    def build_code_panel(self) -> None:
        with ui.column().classes("w-full h-full gap-1 p-2"):
            with ui.row().classes("items-center w-full"):
                ui.label("Generated script").classes("font-medium")
                self.code_badge = ui.badge("generated", color="positive")
                ui.space()
                ui.button("Reset to choices", icon="restart_alt", on_click=self.reset_code).props("flat dense no-caps")
                ui.button("Run", icon="play_arrow", on_click=self.run_script).props("flat dense no-caps color=positive")
                ui.toggle({k: k for k in CODE_WIDTHS}, value=self.prefs.code_width, on_change=self.set_code_width) \
                    .props("dense no-caps unelevated size=sm toggle-color=grey-8").tooltip("Panel width")
                ui.button(icon="close", on_click=lambda: self.code_drawer.hide()).props("flat dense round size=sm") \
                    .tooltip("Hide the script")
            ui.label("This is the script the Run button executes. Edit it freely; your edits are kept "
                     "until you press Reset.").classes("text-xs text-grey-7")
            self.code = ui.codemirror("", language="Python", on_change=self.on_code_edit).classes("w-full grow text-xs")

    def set_code_width(self, e) -> None:
        if e.value in CODE_WIDTHS:
            self.code_drawer.props(f"width={CODE_WIDTHS[e.value]}")
            self._remember(code_width=e.value)

    def on_code_edit(self, e) -> None:
        if self._suspend:
            return
        try:
            generated = self.s.generated_script()
        except Exception:  # noqa: BLE001
            generated = None
        if e.value != generated:
            self.s.code_override = e.value
            self.code_badge.text, self.code_badge.props["color"] = "edited by you", "warning"
            self.code_badge.update()

    def reset_code(self) -> None:
        self.s.code_override = None
        self.refresh_code()

    def refresh_code(self) -> None:
        if self.s.code_override is not None:
            return
        try:
            text = self.s.generated_script()
        except Exception as exc:  # noqa: BLE001
            text = f"# The script is not ready yet:\n# {exc}\n"
        self._suspend = True
        try:
            self.code.value = text
        finally:
            self._suspend = False
        self.code_badge.text, self.code_badge.props["color"] = "generated", "positive"
        self.code_badge.update()

    # ------------------------------------------------------------------ actions
    def on_state_change(self) -> None:
        if self.s.df is not None:
            self.data_info.text = (f"{len(self.s.df)} rows x {len(self.s.df.columns)} columns"
                                   + (f" from {Path(self.s.spec.data.path).name}" if self.s.spec.data.path else
                                      " (generated, kept in memory)" if self.s.spec.data.generator else
                                      " from Python arrays"))
            if self.s.spec.data.path and not self.path_input.value:
                self.path_input.value = self.s.spec.data.path
        self.mvmf_note.text = ("Categorical or source variables are in use, so the kernel is wrapped in GPplus's "
                               "MVMF kernel automatically." if self.s.spec.uses_mvmf else "")
        self.zdim_input.set_visibility(self.s.spec.uses_mvmf)
        self.kernel_simple_box.set_visibility(not self.s.spec.kernel.custom)
        self.ard_switch.set_visibility(not self.s.spec.kernel.custom)
        self.scale_switch.set_visibility(not self.s.spec.kernel.custom)
        self.kernel_step_equation.refresh()
        self.composer.maybe_refresh()
        self.cov_kernel = None
        self.variables_list.refresh()
        self.advice_box.refresh()
        self.data_view.refresh()
        self.prep_view.refresh()
        self.cov_view.refresh()
        self.model_view.refresh()
        self.hyper_starts = None
        if (hyper.relevant_kinds(self.s.spec) != getattr(self, "_hyper_kinds", None)
                or self.s.spec.kernel.likelihood != getattr(self, "_hyper_lik", None)
                or self.s.spec.uses_priors != getattr(self, "_hyper_priors_on", None)):
            self.hyper_editor.refresh()  # only when the model gained or lost a kind (or the noise's constraint
            # changed meaning with the likelihood, or the loss turned the priors on or off): keeps the focus while typing
            self.loss_panel.refresh()
        if self.section_tabs.value == "gp" and self.view_tabs["gp"].value == "hyper":
            self.hyper_view.refresh()
        self.refresh_code()
        self.refresh_bar()

    def run_script(self) -> None:
        if self.runner.running:
            ui.notify("A run is already in progress.", type="warning")
            return
        problems = self.s.spec.problems()
        if problems and self.s.code_override is None:
            ui.notify(" ".join(problems), type="warning")
            return
        try:
            path = self.s.write_script()
            self.log(f"$ python {path}")
            import time

            self.run_started = time.time()
            env = self.start_live() if self.s.spec.train.record and self.s.code_override is None else {}
            env.update(SETTINGS.script_env())
            self.runner.start(path, cwd=self.s.out_dir, env=env)
            self.run_status.text = "running..."
            self.last_exit = None
            self.refresh_bar_status()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not start the script", exc)

    # ------------------------------------------------------------------ live training view
    def start_live(self) -> dict:
        """A fresh folder the restarts write their history to while they train."""
        self.end_live()
        folder = livetrace.new_live_dir()
        self.live = livetrace.LiveRun(folder)
        self.live_charts, self.live_zoom = {}, {}
        self.training_view.refresh()
        self.show_view("train")
        return {livetrace.ENV: str(folder)}

    def poll_live(self) -> None:
        import time

        if self.live is None or time.time() - self.live_polled < 1.0:
            return
        self.live_polled = time.time()
        try:
            if not self.live.poll():
                return
            self.live_status.text = self.live.status()
            keys = self.live_keys()
            if set(keys) - set(self.layout_keys_seen()):
                self.layout.merge([], keys)
            want = self.layout.visible("plots", keys)
            if list(self.live_charts) != want:
                self.live_plots.refresh()
            for key, el in self.live_charts.items():
                opt = trainlayout.chart(self.live, key)
                if opt is not None:
                    opt = plotstyle.apply(opt, self.plot_style(key))
                    if len(opt.get("series", [])) == len(el.options.get("series", [])):
                        opt = chartzoom.without_zoom_state(opt)  # merged into the chart: its zoom stays
                    else:  # new series: ECharts redraws the chart from scratch, so put the user's zoom back
                        chartzoom.with_zoom_range(opt, self.live_zoom.get(key))
                    el.options.clear()
                    el.options.update(opt)
                    el.update()
        except Exception as exc:  # noqa: BLE001  (watching must never stop the run)
            self.log(f"Live view: {exc}")

    async def _remember_zoom(self, key: str, el) -> None:
        """Keep a live chart's zoom, to put back when a new restart's lines make ECharts redraw it from scratch."""
        try:
            rows = await ui.run_javascript(chartzoom.read_zoom_js(el.id), timeout=2.0)
        except Exception:  # noqa: BLE001  (page gone or slow: keep the last zoom)
            return
        self.live_zoom[key] = chartzoom.ranges_from(rows)

    def live_keys(self) -> list[str]:
        """Plots the live view can draw: loss, test scores vs iteration (not in deployment view), trajectories."""
        test = [] if self.layout.deployment_view or "test_curve_offsets" not in self.live \
            else ["rrmse_vs_iter", "nis_vs_iter"]
        kf = ["kflow"] if "kflow_curve_offsets" in self.live and caps.KERNEL_FLOWS else []  # training data only: deployment view too
        return ["loss"] + kf + test + [trainlayout.HYPER + h for h in self.live.hyper_labels]

    def layout_keys_seen(self) -> list[str]:
        return [k for k, _ in self.layout.plots]

    def end_live(self) -> None:
        import shutil

        if self.live is not None:
            shutil.rmtree(self.live.folder, ignore_errors=True)
        self.live, self.live_charts = None, {}

    @ui.refreshable
    def live_plots(self) -> None:
        self.live_charts = {}
        if self.live is None:
            return
        keys = self.live_keys()
        with ui.element("div").classes("gp-plot-grid" + (" gp-outlines" if self.prefs.plot_outlines else "")):
            for key in self.layout.visible("plots", keys):
                opt = trainlayout.chart(self.live, key) if self.live.n_restarts else None
                if opt is not None:
                    span = self.layout.span(key)
                    with ui.element("div").classes("gp-plot-cell").style(f"grid-column: span {span}") as cell:
                        st = self.plot_style(key)
                        el = ui.echart(chartzoom.with_zoom_range(plotstyle.apply(opt, st), self.live_zoom.get(key))) \
                            .classes("w-full gp-chart").style(f"height: {plotstyle.height_px(st, span)}px")
                        self._resize_handles(cell, key, self.live_plots.refresh)
                        el.on("chart:datazoom", lambda _, key=key, el=el: self._remember_zoom(key, el), [],
                              throttle=0.3)
                        self.live_charts[key] = el

    def live_section(self) -> None:
        with ui.row().classes("w-full items-center gap-2"):
            ui.spinner(size="sm")
            ui.label("Training now. Restarts send their history every half second; recording time is "
                     "measured separately and not counted as training time.").classes("text-xs text-grey-7")
        self.live_status = ui.label("waiting for the first restart...").classes("text-sm")
        self.live_plots()

    # ------------------------------------------------------------------ training results
    def after_run(self) -> None:
        """Show the run file the script just wrote (if it wrote one)."""
        if self.s.temp_data and self.s.temp_dir is not None:
            self.ask_keep_temp()
        fresh = script_runs(self.s.out_dir, self.s.spec.name, since=self.run_started)
        if not fresh:
            return
        try:
            if self.s.code_override is None:  # the GUI spec describes these models exactly
                for p in fresh:
                    spec = self.s.spec.to_dict()
                    if _fold_of(p):
                        spec["preprocess"]["train_fold"] = _fold_of(p)
                    add_json(p, "spec.json", spec)
            fresh = self.archive_run(fresh)  # its own copy, so later runs with this name do not replace it
            self.fold_runs = fresh if len(fresh) > 1 else []
            self.fold_choice = [_fold_of(fresh[0])] if self.fold_runs else []
            self.show_run(fresh[0])
            self.remember_run(fresh)
            if SETTINGS.restore_session:
                SESSION.save(self.s)
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not read the training history", exc)

    def show_run(self, path) -> None:
        self.run = GPRun(path)
        self.s.run_path = Path(path)
        self.fold_choice = multirun.shown_folds(self.fold_choice, self.fold_runs, path)  # ticks match the view
        self._show_current()
        self.log(f"Loaded {path.name}: {self.run!r}")
        self.training_view.refresh()
        self.show_view("train")

    def _show_current(self) -> None:
        self.charts = self._with_overlay(trainlayout.all_charts(self.run, deployment=self.layout.deployment_view,
                                                                settings=self.layout.plot_settings))
        self.boxes = dict(self.run.summary_rows(self.layout.box_aggs) if isinstance(self.run, multirun.MultiRun)
                          else trainviz.summary_rows(self.run))
        self.layout.merge(list(self.boxes), list(self.charts))
        self.layout.save()

    def _with_overlay(self, charts: dict) -> dict:
        if self.overlay_rec is None or not self.overlay_charts or not SETTINGS.allow_overlay:
            return charts
        this = "this run" + (f" (folds {', '.join(map(str, self.fold_choice))}: fold colours)"
                             if len(self.fold_choice) > 1 else "")
        return overlay.apply(charts, self.overlay_charts, overlay.label(self.overlay_rec) + (
            f", fold {self.overlay_fold}" if self.overlay_fold else ""), this=this)

    def show_folds(self, chosen: list[int]) -> None:
        """Show any combination of the last run's folds together (one fold: its own full view)."""
        by_fold = {_fold_of(p): p for p in self.fold_runs}
        chosen = [f for f in sorted(set(chosen)) if f in by_fold]
        if not chosen:  # nothing ticked: the table stays, the views below go until a fold is ticked
            self.fold_choice, self.run, self.charts, self.boxes = [], None, {}, {}
            self.training_view.refresh()
            return
        try:
            self.fold_choice = chosen
            self.run = multirun.combine([by_fold[f] for f in chosen], chosen, self.fold_pairs(chosen))
            if isinstance(self.run, GPRun):
                self.s.run_path = self.run.path
            self._show_current()
            self.training_view.refresh()
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not show those folds", exc)

    def fold_pairs(self, chosen: list[int]) -> list[tuple[str, str]]:
        """Each ticked fold's (main, highlight) colours: Settings > Layout and the fold swatches decide."""
        all_folds = [f for f in (_fold_of(p) for p in self.fold_runs) if f is not None]
        return multirun.fold_pairs(chosen, all_folds, self.layout.fold_colors, self.prefs.color_all_folds)

    def fold_color_dialog(self, fold: int) -> None:
        """Pick a fold's main colour (its other restarts) and highlight colour (its chosen restart)."""
        chosen = list(self.fold_choice)
        if fold not in chosen:
            return
        main, hi = self.fold_pairs(chosen)[chosen.index(fold)]
        draft = {"main": main, "hi": hi}
        with ui.dialog() as dialog, ui.card().classes("w-96 gap-2"):
            ui.label(f"Colours of fold {fold}").classes("font-medium")
            for key, label in (("main", "Main: the fold's other restarts"), ("hi", "Highlight: the fold's chosen restart")):
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    chip = ui.element("div").style(f"width:28px;height:28px;border-radius:4px;flex:none;"
                                                   f"border:1px solid #ccc;background:{draft[key]}")

                    def changed(e, key=key, chip=chip):
                        draft[key] = e.value
                        chip.style(f"background:{e.value}")

                    ui.color_input(label, value=draft[key], on_change=changed).classes("grow")
            with ui.row().classes("w-full justify-end gap-2"):
                def reset():
                    self.layout.fold_colors.pop(str(fold), None)
                    self.layout.save()
                    dialog.close()
                    self.show_folds(self.fold_choice)

                def save():
                    self.layout.fold_colors[str(fold)] = [draft["main"], draft["hi"]]
                    self.layout.save()
                    dialog.close()
                    self.show_folds(self.fold_choice)

                ui.button("Default", on_click=reset).props("flat no-caps")
                ui.button("Save", icon="save", on_click=save).props("unelevated no-caps")
        dialog.open()

    def _fold_swatch(self, fold: int) -> None:
        """The ticked fold's colours (a main-colour square crossed by its highlight); click to change them."""
        if fold not in self.fold_choice:
            return
        main, hi = self.fold_pairs(self.fold_choice)[self.fold_choice.index(fold)]
        ui.element("div").style(
            f"width:16px;height:12px;border-radius:2px;cursor:pointer;background:linear-gradient(to bottom, {main} 0 40%,"
            f" {hi} 40% 60%, {main} 60% 100%)").on("click", lambda f=fold: self.fold_color_dialog(f)) \
            .tooltip(f"Fold {fold}: main colour (other restarts) with its highlight (chosen restart). Click to change.")

    def open_run(self, value: str) -> None:
        """Open a run file. A fold's file (``<name>_fold<k>.gprun``) brings its sibling folds along, as after a
        run in the GUI: the fold table and the fold ticks (runs made by scripts outside the GUI, e.g. studies)."""
        try:
            path = Path(value.strip().strip('"')).expanduser()
            k = _fold_of(path)
            if k is not None:
                sibs = script_runs(path.parent, path.name[: -len(f"_fold{k}{RUN_SUFFIX}")])
                self.fold_runs = sibs if len(sibs) > 1 else []
                self.fold_choice = [k] if self.fold_runs else []
            self.show_run(path)
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not open the run file", exc)

    # The panel's rows and the shown boxes / plots are kept as elements and moved or hidden in place
    # (no refresh), so ticking, the arrows and dragging leave the page where it is scrolled to.
    def _layout_keys(self, kind: str) -> list[str]:
        return list(self.boxes) if kind == "boxes" else list(self.charts)

    def toggle_item(self, kind: str, key: str, shown: bool) -> None:
        self.layout.toggle(kind, key, shown)
        check = self._lp_checks.get((kind, key))
        if check is not None and check.value != bool(shown):
            check.value = bool(shown)  # the plot's ✕ unticks its row
        self._apply_layout(kind)

    def move_item(self, kind: str, key: str, step: int) -> None:
        self.layout.move(kind, key, step, self._layout_keys(kind))
        self._apply_layout(kind)

    def _apply_layout(self, kind: str) -> None:
        """Put the panel rows and the boxes / plots in the layout's order and show the ticked ones."""
        items = self.layout.ordered(kind, self._layout_keys(kind))
        for i, (key, on) in enumerate(items):
            row = self._lp_rows.get((kind, key))
            if row is not None:
                row.move(target_index=i)
                row.style("border-color: transparent")
                up, down = self._lp_arrows[(kind, key)]
                up.set_enabled(i > 0)
                down.set_enabled(i < len(items) - 1)
            item = self._lc_items.get((kind, key))
            if item is not None:
                item.move(target_index=i)
                item.set_visibility(on)
                item.style("outline-color: transparent")

    def _drag_start(self, kind: str, key: str) -> None:
        self._layout_drag = (kind, key)

    def _drag_drop(self, kind: str, target: str) -> None:
        src, self._layout_drag = self._layout_drag, None
        if src is not None and src[0] == kind:
            self.layout.move_to(kind, src[1], target)
        self._apply_layout(kind)  # also clears the drop highlight

    def _draggable(self, el, kind: str, key: str, highlight: str) -> None:
        """HTML drag and drop onto another item of the same kind (``highlight``: the CSS property lit)."""
        el.props('draggable="true"')
        el.on("dragstart", lambda _, k=kind, n=key: self._drag_start(k, n))
        el.on("dragover.prevent", lambda _: None)
        el.on("dragenter", lambda _, e=el: e.style(f"{highlight}: #4f6fd9"))
        el.on("dragleave", lambda _, e=el: e.style(f"{highlight}: transparent"))
        el.on("drop.prevent", lambda _, k=kind, n=key: self._drag_drop(k, n))
        el.on("dragend", lambda _, k=kind: self._apply_layout(k))

    def set_deployment_view(self, on: bool) -> None:
        self.layout.deployment_view = bool(on)
        self.layout.save()
        if self.overlay_rec is not None:
            self.set_overlay(self.overlay_rec)  # its plots follow the deployment view too
        if self.run is not None:
            self.charts = self._with_overlay(trainlayout.all_charts(self.run, deployment=self.layout.deployment_view,
                                                                settings=self.layout.plot_settings))
            self.layout.merge(list(self.boxes), list(self.charts))
        self.layout_panel.refresh()
        self.training_content.refresh()

    def reset_layout(self) -> None:
        self.layout.reset(list(self.boxes), list(self.charts))
        self.layout_panel.refresh()
        self.training_content.refresh()

    @ui.refreshable
    def layout_panel(self) -> None:
        """Tick what to show; drag a row (or use the arrows) to reorder. Kept between runs and sessions."""
        self._lp_rows, self._lp_arrows, self._lp_checks = {}, {}, {}
        ui.switch("Deployment view", value=self.layout.deployment_view,
                  on_change=lambda e: self.set_deployment_view(e.value)).props("dense").classes("text-xs") \
            .tooltip("Show only what you would see in deployment, where there is no test data while "
                     "training: the test RRMSE / NIS vs iteration and vs training loss plots are hidden. "
                     "The saved file keeps them.")
        self._columns_picker()
        if isinstance(self.run, multirun.MultiRun):
            with ui.expansion("Summary boxes of several folds: mean / median ± std", icon="functions") \
                    .props("dense").classes("w-full text-xs"):
                self._agg_grid("boxes")
        for kind, title, keys, label in (("boxes", "Summary boxes", list(self.boxes), lambda k: k),
                                         ("plots", "Plots", list(self.charts), trainlayout.plot_label)):
            ui.checkbox(title, value=self.layout.sections.get(kind, True),
                        on_change=lambda e, kind=kind: self.set_section(kind, e.value)) \
                .props("dense size=xs").classes("text-xs font-medium text-grey-9 mt-1") \
                .tooltip(f"Show or hide all {title.lower()} (the ticks below are kept)")
            items = self.layout.ordered(kind, keys)
            with ui.column().classes("w-full gap-0"):
                for n, (key, on) in enumerate(items):
                    row = ui.row().classes("w-full items-center no-wrap gap-0 rounded cursor-move") \
                        .style("border: 1px dashed transparent")
                    self._draggable(row, kind, key, "border-color")
                    with row:
                        ui.icon("drag_indicator", size="14px", color="grey-5")
                        check = ui.checkbox(label(key), value=on,
                                            on_change=lambda e, kind=kind, key=key: self.toggle_item(kind, key, e.value)) \
                            .props("dense size=xs").classes("text-xs grow")
                        if kind == "plots":
                            self._width_menu(key)
                        up = ui.button(icon="arrow_upward",
                                       on_click=lambda kind=kind, key=key: self.move_item(kind, key, -1)) \
                            .props("flat dense round size=xs color=grey-7")
                        down = ui.button(icon="arrow_downward",
                                         on_click=lambda kind=kind, key=key: self.move_item(kind, key, 1)) \
                            .props("flat dense round size=xs color=grey-7")
                        up.set_enabled(n > 0)
                        down.set_enabled(n < len(items) - 1)
                    row.tooltip("Drag up or down to reorder")
                    self._lp_rows[(kind, key)], self._lp_arrows[(kind, key)] = row, (up, down)
                    self._lp_checks[(kind, key)] = check
        with ui.row().classes("gap-1 mt-1"):
            ui.button("Reset", icon="restart_alt", on_click=self.reset_layout).props("flat dense size=sm") \
                .tooltip("Back to the default order, ticks and plot sizes")
            ui.button("Reset plot sizes", icon="aspect_ratio", on_click=lambda: self.reset_plot_sizes()) \
                .props("flat dense size=sm").tooltip("Every plot back to its default width and height "
                                                     "(the sizes picked in its ⤢ menu or dragged at its edges)")

    @ui.refreshable
    def training_content(self) -> None:
        self._lc_items = {}
        run = self.run
        if run is None:
            return
        with ui.row().classes("w-full gap-2") as boxes_row:
            for label, on in self.layout.ordered("boxes", list(self.boxes)):
                card = ui.card().tight().classes("px-3 py-1 cursor-move").style("outline: 2px dashed transparent")
                self._draggable(card, "boxes", label, "outline-color")
                with card:
                    ui.label(label).classes("text-xs text-grey-7")
                    ui.label(self.boxes[label]).classes("text-sm font-medium")
                card.set_visibility(on)
                self._lc_items[("boxes", label)] = card
        with ui.element("div").classes("gp-plot-grid" + (" gp-outlines" if self.prefs.plot_outlines else "")) as plots_grid:
            for key, on in self.layout.ordered("plots", list(self.charts)):
                span = self.layout.span(key)
                cell = ui.element("div").classes("gp-plot-cell relative w-full cursor-move rounded") \
                    .style(f"outline: 2px dashed transparent; grid-column: span {span}")
                self._draggable(cell, "plots", key, "outline-color")
                with cell:
                    st = self.plot_style(key)
                    chart_el = ui.echart(plotstyle.apply(self.charts[key], st)).classes("w-full gp-chart") \
                        .style(f"height: {plotstyle.height_px(st, span)}px")
                    self._resize_handles(cell, key, self.training_content.refresh)
                    with ui.row().classes("absolute top-0 right-0 gap-0 no-wrap opacity-30 hover:opacity-100") \
                            .style("z-index: 1"):
                        self._plot_gear(key)
                        ui.button(icon="file_download",
                                  on_click=lambda c=chart_el, key=key: figexport.export_dialog(
                                      c, f"{self.s.spec.name}_{trainlayout.plot_label(key)}", self.s.out_dir, self.log)) \
                            .props("flat round dense size=xs color=grey-7") \
                            .tooltip("Export this figure: paper / slide presets, size, DPI, font size, PNG or SVG")
                        self._width_menu(key, compact=True)
                        ui.button(icon="close", on_click=lambda key=key: self.toggle_item("plots", key, False)) \
                            .props("flat round dense size=xs color=grey-7") \
                            .tooltip("Hide this plot (tick it again in Show and order)")
                cell.set_visibility(on)
                self._lc_items[("plots", key)] = cell
        boxes_row.set_visibility(self.layout.sections.get("boxes", True))
        plots_grid.set_visibility(self.layout.sections.get("plots", True))
        self._section_els = {"boxes": boxes_row, "plots": plots_grid}

    def _resize_handles(self, cell, key: str, refresh) -> None:
        """Drag handles on a plot's right edge (width) and bottom edge (height); see PLOT_GRID_JS."""
        cell._props["data-plot-key"] = key  # the plot beside it gives or takes the columns it gains or loses
        ui.element("div").classes("gp-rs gp-rs-x").props('data-axis="x"') \
            .tooltip("Drag to change the width (the plot beside it changes too). Double-click: default width")
        ui.element("div").classes("gp-rs gp-rs-y").props('data-axis="y"') \
            .tooltip("Drag to change the height. Double-click: default height")
        cell.on("gp-resize", lambda e, key=key: self.on_plot_resize(key, e.args, refresh), ["detail"])

    def on_plot_resize(self, key: str, args, refresh) -> None:
        """A plot's edge was dragged (or double-clicked): save its new width or height and redraw the plots."""
        d = args.get("detail", args) if isinstance(args, dict) else {}
        if not isinstance(d, dict):
            return
        try:
            if d.get("axis") == "x":
                if d.get("reset"):
                    self.layout.set_width(key, "auto")
                else:
                    self.layout.set_span(key, int(d["span"]))
                    if d.get("next_key") and d.get("next_span"):
                        self.layout.set_span(str(d["next_key"]), int(d["next_span"]))
            elif d.get("axis") == "y":
                self.layout.set_height(key, None if d.get("reset") else int(d["height"]))
            else:
                return
        except (KeyError, TypeError, ValueError):
            return
        refresh()

    def reset_plot_sizes(self, key: Optional[str] = None) -> None:
        """Default width and height for one plot (``key``) or every plot."""
        self.layout.reset_sizes(None if key is None else [key])
        self.training_view.refresh()

    def set_section(self, kind: str, shown: bool) -> None:
        """Show or hide a whole section of the Training view (summary boxes or plots); item ticks are kept."""
        self.layout.set_section(kind, shown)
        el = getattr(self, "_section_els", {}).get(kind)
        if el is not None:
            el.set_visibility(bool(shown))

    def _columns_picker(self) -> None:
        """Columns of the Training view's plot grid (1 to 4); a plot with its own width keeps it."""
        with ui.row().classes("items-center gap-1 no-wrap"):
            ui.icon("view_column", size="16px", color="grey-7")
            ui.toggle({n: str(n) for n in trainlayout.COLUMN_CHOICES}, value=self.layout.columns,
                      on_change=lambda e: self.set_columns(e.value)) \
                .props("dense unelevated no-caps size=sm toggle-color=teal-8").classes("text-xs") \
                .tooltip("Plots per row. A plot with its own width (its ⤢ menu) keeps it; Auto follows this.")

    def set_columns(self, n) -> None:
        if n is None or int(n) == self.layout.columns:
            return
        self.layout.set_columns(int(n))
        self.training_view.refresh()

    def _width_menu(self, key: str, compact: bool = False) -> None:
        """A plot's width: Auto (Columns), Full, 3/4, 2/3, 1/2, 1/3 or 1/4 of the row."""
        current = self.layout.widths.get(key, "auto")
        label = trainlayout.width_label(current)
        with ui.button(icon="open_in_full" if compact else None,
                       text="" if compact else (label if current != "auto" else "Auto")) \
                .props("flat dense no-caps size=xs color=grey-7").classes("text-xs" if not compact else "") as btn:
            with ui.menu():
                for w, (lbl, _) in trainlayout.WIDTHS.items():
                    ui.menu_item(("✓ " if w == current else "   ") + (lbl if w != "auto"
                                                                         else f"Auto ({self.layout.columns} per row)"),
                                 on_click=lambda w=w: self.set_plot_width(key, w))
                if current not in trainlayout.WIDTHS:
                    ui.menu_item(f"✓ {label} (dragged)")
                ui.separator()
                ui.menu_item("Reset size (width and height)", on_click=lambda: self.reset_plot_sizes(key))
        btn.tooltip(f"Width: {label}" + (f" (follows Columns = {self.layout.columns})" if current == "auto" else "")
                    + ". Or drag the plot's right or bottom edge")

    def _plot_gear(self, key: str) -> None:
        """A plot's own settings (trainlayout.PLOT_SETTINGS), applied at once and saved."""
        cur = trainlayout.settings_for(key, self.layout.plot_settings.get(key))
        with ui.button(icon="settings").props("flat round dense size=xs color=grey-7") as btn:
            with ui.menu().props("max-height=80vh"):
                with ui.column().classes("p-2 gap-1"):
                    if key in trainlayout.PLOT_SETTINGS:
                        ui.label("Plot settings").classes("text-xs font-medium")
                    for name, label, choices, _ in trainlayout.PLOT_SETTINGS.get(key, []):
                        if choices is bool:
                            ui.checkbox(label, value=cur[name],
                                        on_change=lambda e, n=name: self.set_plot_setting(key, n, bool(e.value))) \
                                .props("dense").classes("text-xs")
                        else:
                            ui.select(choices, label=label, value=cur[name],
                                      on_change=lambda e, n=name: self.set_plot_setting(key, n, e.value)) \
                                .props("dense options-dense").classes("w-64 text-xs")
                    ui.label("Style of this plot (Default = the master style)").classes("text-xs font-medium mt-1")
                    self._style_fields(self.layout.plot_styles.get(key, {}),
                                       lambda n, v: self.set_plot_style(key, n, v), allow_default=True)
                    ui.button("Reset this plot's style", icon="restart_alt",
                              on_click=lambda: self.reset_plot_style(key)).props("flat dense no-caps size=sm")
        btn.tooltip("Plot settings and style")

    def plot_style(self, key: str) -> dict:
        return plotstyle.effective(self.layout.style_defaults, self.layout.plot_styles.get(key))

    def _style_fields(self, values: dict, setter, allow_default: bool) -> None:
        """Selects for each style field (allow_default: a "Default" choice that uses the master style)."""
        for name, (label, choices, default) in plotstyle.FIELDS.items():
            cur = values.get(name, "" if allow_default else default)
            if choices is None:  # colours
                with ui.row().classes("items-center no-wrap gap-1"):
                    ui.color_input(label, value=cur or "",
                                   on_change=lambda e, n=name: setter(n, e.value or "")).classes("w-56 text-xs")
                    ui.button(icon="backspace", on_click=lambda n=name: setter(n, "")) \
                        .props("flat dense round size=xs").tooltip("Default colour")
                continue
            opts = ({"": "Default"} if allow_default else {}) | {k: v for k, v in choices.items()}
            if name == "height" and isinstance(cur, int) and not isinstance(cur, bool):
                opts[cur] = f"{cur} px (dragged)"
            ui.select(opts, label=label, value=cur if cur in opts else ("" if allow_default else default),
                      on_change=lambda e, n=name: setter(n, e.value)).props("dense options-dense").classes("w-56 text-xs")

    def set_plot_style(self, key: str, name: str, value) -> None:
        st = dict(self.layout.plot_styles.get(key, {}))
        st[name] = value
        st = {k: v for k, v in plotstyle.clean(st, allow_default=True).items() if v != ""}
        if st:
            self.layout.plot_styles[key] = st
        else:
            self.layout.plot_styles.pop(key, None)
        self.layout.save()
        self.training_content.refresh()

    def reset_plot_style(self, key: str) -> None:
        self.layout.plot_styles.pop(key, None)
        self.layout.save()
        self.training_content.refresh()

    def set_master_style(self, name: str, value) -> None:
        st = dict(self.layout.style_defaults)
        st[name] = value
        self.layout.style_defaults = {k: v for k, v in plotstyle.clean(st).items() if v != plotstyle.defaults()[k]}
        self.layout.save()
        self.training_content.refresh()

    def reset_master_style(self) -> None:
        self.layout.style_defaults = {}
        self.layout.save()
        self.training_view.refresh()

    def _master_style_menu(self) -> None:
        with ui.button("Plot style", icon="palette").props("flat dense no-caps size=sm color=grey-8"):
            with ui.menu().props("max-height=80vh"):
                with ui.column().classes("p-2 gap-1"):
                    ui.label("Plot style defaults (every plot; a plot's gear can override)") \
                        .classes("text-xs font-medium w-64")
                    self._style_fields(plotstyle.effective(self.layout.style_defaults, None), self.set_master_style,
                                       allow_default=False)
                    ui.button("Reset to the built-in style", icon="restart_alt", on_click=self.reset_master_style) \
                        .props("flat dense no-caps size=sm")

    def set_plot_setting(self, key: str, name: str, value) -> None:
        self.layout.set_plot_setting(key, name, value)
        if self.run is not None:
            self._show_current()
        self.training_content.refresh()

    def set_plot_width(self, key: str, width: str) -> None:
        self.layout.set_width(key, width)
        self.training_view.refresh()

    @ui.refreshable
    def training_view(self) -> None:
        with ui.row().classes("w-full items-center gap-2"):
            default = str((self.run.path if self.run is not None else
                           self.s.out_dir / f"{self.s.spec.name}{RUN_SUFFIX}"))
            path = ui.input("Run file (.gprun)", value=default).props("dense").classes("grow")
            ui.button("Browse...", icon="search",
                      on_click=filepicker.browse_into(path, "open", "run", start=lambda: self.s.out_dir,
                                                      after=lambda: self.open_run(path.value))) \
                .props("flat dense no-caps").tooltip("Pick a run file: the output folder's runs, recent ones, or "
                                                     "the Windows file dialog")
            ui.button("Open", icon="folder_open", on_click=lambda: self.open_run(path.value)).props("flat dense")
        H.how_to("training")
        if self.live is not None:
            self.live_section()
            return
        if self.fold_runs:
            self.fold_table()
        run = self.run
        if run is None and self.fold_runs:
            ui.label("No fold ticked: tick one or more folds above to see their training.") \
                .classes("text-sm text-grey-7")
            return
        if run is None:
            ui.label("Run the script with \"Save training history\" on (Trainer setup > Train and export), or open a .gprun file. "
                     "You will see how every restart's loss and hyperparameters moved during training, how "
                     "much the restarts disagree, and how the selected model does on the test rows.") \
                .classes("text-sm text-grey-7")
            return
        with ui.row().classes("w-full items-center no-wrap gap-2"):
            ui.label(f"{run.path.name}  ·  {run.manifest.get('created', '')}  ·  GPplus "
                     f"{run.manifest.get('gpplus_version', '?')}").classes("text-xs text-grey-7 min-w-0")
            ui.space()
            self._columns_picker()
            self._master_style_menu()
            ui.button("Predict", icon="online_prediction", on_click=self.predict_dialog) \
                .props("flat dense no-caps size=sm color=grey-8") \
                .tooltip("Predict with this trained model on a new CSV / Excel file (same input columns); export the "
                         "predictions with their 95% intervals")
            ui.button("Table", icon="table_chart", on_click=lambda: self.open_table_designer()) \
                .props("flat dense no-caps size=sm color=grey-8") \
                .tooltip("Table designer: this run, its folds or your experiments as a table; pick the metric "
                         "columns and their order; export CSV, Markdown or LaTeX")
            order_btn = ui.button("Show and order", icon="tune").props("flat dense no-caps size=sm color=grey-8") \
                .tooltip("Pick which summary boxes and plots to show, and their order (kept between runs)")
        self.run_info_panel(run)
        if trainviz.light_recording(run) and not self.layout.deployment_view:
            with ui.row().classes("w-full items-center no-wrap gap-2 px-2 py-1 rounded gp-soft text-xs"):
                ui.icon("speed", size="18px").classes("text-grey-7")
                ui.label("Light recording: every 5th iteration and no test RRMSE / NIS along the restarts (those two "
                         "plots show a note). Full recording keeps them but logging can take longer than training.") \
                    .classes("grow")
                ui.button("Use full recording for the next run", icon="playlist_add_check",
                          on_click=lambda: (self.set_recording("full"), ui.notify("Recording: Full (next run)"))) \
                    .props("flat dense no-caps size=sm").set_visibility(self.s.spec.train.recording != "full")
        if self.overlay_rec is not None and SETTINGS.allow_overlay:
            with ui.row().classes("w-full items-center no-wrap gap-2 px-2 py-1 rounded") \
                    .classes("gp-soft2").style(f"border: 1px solid {overlay.COLOR}"):
                ui.icon("layers", size="18px").style(f"color: {overlay.COLOR}")
                fold = f", fold {self.overlay_fold}" if self.overlay_fold else ""
                ui.label(f"Drawn over the plots (black, dashed or hollow): {overlay.label(self.overlay_rec)}{fold}, "
                         f"test RRMSE {self.overlay_rec.get('rrmse') or 0:.4g}").classes("text-xs")
                ui.space()
                ui.button("Stop overlay", icon="close", on_click=lambda: self.set_overlay(None)) \
                    .props("flat dense no-caps size=sm")
        test = run.manifest.get("test", {})
        if test.get("n") and not test.get("per_restart"):
            ui.label("Deployment mode: only the selected restart was scored on the test data, so the "
                     "per-restart test charts are hidden.").classes("text-xs text-grey-7")
        with ui.row().classes("w-full no-wrap items-start gap-3"):
            with ui.card().classes("w-64 shrink-0 gap-0 p-2").props("flat bordered") as order_panel:
                with ui.row().classes("w-full items-center no-wrap"):
                    ui.icon("tune", size="18px", color="grey-8")
                    ui.label("Show and order").classes("text-sm font-medium grow")
                    ui.button(icon="close", on_click=lambda: self.set_order_panel(False)) \
                        .props("flat dense round size=xs color=grey-7").tooltip("Hide this panel")
                self.layout_panel()
            with ui.column().classes("grow min-w-0 gap-2"):
                self.training_content()
        self._order_panel, self._order_btn = order_panel, order_btn
        order_btn.on("click", lambda: self.set_order_panel(not self.prefs.show_order_open))
        self.set_order_panel(self.prefs.show_order_open)
        ui.label("Load this file in Python with  from gpplus_gui.runfile import load_run;  run = load_run(path)") \
            .classes("text-xs text-grey-7")

    def run_info_panel(self, run, expanded: bool = False) -> None:
        """When the run happened, with which software, on which computer: folded under a one-line summary."""
        env = getattr(run, "environment", None)
        if not env:
            ui.label("No run info in this file.").classes("text-xs text-grey-6")
            return
        s, c, g, t = (env.get(k) or {} for k in ("software", "computer", "gpu", "threads"))
        bits = [env.get("started") or "", f"{env['duration_s']:.1f} s" if env.get("duration_s") is not None else "",
                c.get("hostname") or "", c.get("cpu") or "",
                f"{c['cpu_physical_cores']} cores / {c['cpu_logical_cores']} threads" if c.get("cpu_logical_cores") else "",
                f"{c['ram_total_gb']} GB RAM" if c.get("ram_total_gb") else "",
                ("GPU " + ", ".join(d.get("name", "?") for d in g.get("devices", [])) + (" (used)" if g.get("used")
                                                                                       else " (not used)"))
                if g.get("devices") else "",
                f"GP+ {s.get('gpplus')}" + (f" @ {s['gpplus_git_commit']}" if s.get("gpplus_git_commit") else ""),
                f"gpytorch {s['gpytorch']}" if s.get("gpytorch") else "", f"torch {s['torch']}" if s.get("torch") else ""]
        line = "  ·  ".join(b for b in bits if b)
        with ui.expansion(value=expanded).props("dense").classes("w-full text-xs") as box:
            with box.add_slot("header"):
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    ui.icon("computer", size="18px", color="grey-8")
                    ui.label("Run info").classes("text-sm font-medium shrink-0")
                    ui.label(line).classes("text-xs text-grey-7 min-w-0").style(
                        "white-space: nowrap; overflow: hidden; text-overflow: ellipsis")
            if env.get("partial"):
                ui.label("Saved before run files kept the full record: only the time and versions are known.") \
                    .classes("text-xs text-grey-7")
            with ui.row().classes("gap-2"):
                ui.button("Copy", icon="content_copy",
                          on_click=lambda: (ui.clipboard.write(runenv.text(env)), ui.notify("Run info copied"))) \
                    .props("flat dense no-caps size=sm")
                if hasattr(run, "script_text") and run.script_text():
                    ui.button("Script of this run", icon="description",
                              on_click=lambda: self.show_run_script(run)).props("flat dense no-caps size=sm") \
                        .tooltip("The exact script that made this run (kept in the run file)")
            rows = [{"key": f"{i}", "group": gr, "name": k, "value": v} for i, (gr, k, v) in enumerate(runenv.rows(env))]
            cols = [{"name": n, "label": n.capitalize(), "field": n, "align": "left"} for n in ("group", "name", "value")]
            ui.table(columns=cols, rows=rows, row_key="key").props("dense flat hide-bottom virtual-scroll") \
                .classes("w-full text-xs").style("max-height: 360px").props(":pagination=\"{rowsPerPage: 0}\"")

    def show_run_script(self, run) -> None:
        with ui.dialog() as dialog, ui.card().classes("w-[60rem] max-w-[95vw]"):
            with ui.row().classes("w-full items-center"):
                ui.label(f"Script of {run.path.name}").classes("font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            ui.code(run.script_text() or "", language="python").classes("w-full text-xs") \
                .style("max-height: 70vh; overflow: auto")
        dialog.open()

    def run_info_dialog(self, rec: dict) -> None:
        try:
            run = GPRun(rec["path"])
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not read that run", exc)
            return
        with ui.dialog() as dialog, ui.card().classes("w-[52rem] max-w-[95vw]"):
            with ui.row().classes("w-full items-center"):
                ui.label(f"Run {rec.get('time', '')} · {rec.get('model') or 'edited script'}").classes("font-medium")
                ui.space()
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            self.run_info_panel(run, expanded=True)
        dialog.open()

    def set_order_panel(self, on: bool) -> None:
        """The Training view's "Show and order" panel: folded away by default so the plots get the width."""
        self._remember(show_order_open=bool(on))
        if getattr(self, "_order_panel", None) is not None:
            self._order_panel.set_visibility(bool(on))
            self._order_btn.props(f"color={'teal-8' if on else 'grey-8'}")

    def table_aggs(self) -> dict:
        return metrics.clean_aggs(metrics.DEFAULT_TABLE_AGGS if self.layout.table_aggs is None else self.layout.table_aggs)

    def box_aggs(self) -> dict:
        return metrics.clean_aggs(metrics.DEFAULT_BOX_AGGS if self.layout.box_aggs is None else self.layout.box_aggs)

    def set_agg(self, where: str, key: str, flag: str, on: bool) -> None:
        """Tick a mean / median (± std) of one metric, in the table ("table") or the summary boxes ("boxes")."""
        cur = self.table_aggs() if where == "table" else self.box_aggs()
        f = dict(cur.get(key, {}))
        f[flag] = bool(on)
        if flag in ("mean", "median") and not on:
            f[f"{flag}_std"] = False
        cur[key] = f
        setattr(self.layout, "table_aggs" if where == "table" else "box_aggs", metrics.clean_aggs(cur))
        self.layout.save()
        if where == "boxes" and isinstance(self.run, multirun.MultiRun):
            self._show_current()
        self.training_view.refresh()

    def _agg_grid(self, where: str) -> None:
        """Per metric: mean [± std], median [± std] over the folds."""
        aggs = self.table_aggs() if where == "table" else self.box_aggs()
        with ui.grid(columns=5).classes("gap-x-2 gap-y-0 items-center text-xs") \
                .style("grid-template-columns: auto repeat(4, auto)"):
            for h in ("Metric", "Mean", "± std", "Median", "± std"):
                ui.label(h).classes("font-medium text-grey-8")
            for m in metrics.METRICS:
                if m.fmt == "text" and m.key not in ("iterations", "restarts", "n_train", "n_test"):
                    continue  # words, not numbers
                f = aggs.get(m.key, {})
                ui.label(m.label)
                for flag in metrics.AGG_KEYS:
                    ui.checkbox(value=bool(f.get(flag)),
                                on_change=lambda e, k=m.key, fl=flag: self.set_agg(where, k, fl, e.value)) \
                        .props("dense size=xs")

    def table_columns(self) -> list[str]:
        cols = [k for k in (self.layout.table_columns or metrics.DEFAULT_COLUMNS) if k in metrics.BY_KEY]
        return cols or list(metrics.DEFAULT_COLUMNS)

    def set_table_column(self, key: str, on: bool) -> None:
        cols = self.table_columns()
        cols = [k for k in cols if k != key] + ([key] if on else [])  # a newly ticked column goes last
        self.layout.table_columns = cols
        self.layout.save()
        self.training_view.refresh()

    def reset_table_columns(self) -> None:
        self.layout.table_columns = None
        self.layout.save()
        self.training_view.refresh()

    def _table_menu(self) -> None:
        """Pick the table's columns (ticking adds one at the end), and export the table."""
        cols = set(self.table_columns())
        with ui.button("Columns", icon="view_week").props("flat dense no-caps size=sm color=grey-8"):
            with ui.menu().props("max-height=70vh"):
                with ui.column().classes("p-2 gap-0"):
                    for group in dict.fromkeys(m.group for m in metrics.METRICS):
                        ui.label(group).classes("text-xs font-medium text-grey-8 mt-1")
                        for m in [m for m in metrics.METRICS if m.group == group]:
                            ui.checkbox(m.label, value=m.key in cols,
                                        on_change=lambda e, k=m.key: self.set_table_column(k, e.value)) \
                                .props("dense size=xs").classes("text-xs").tooltip(m.help or m.label)
                    ui.button("Default columns", icon="restart_alt", on_click=self.reset_table_columns) \
                        .props("flat dense no-caps size=sm").classes("mt-1")
        with ui.button("Mean / median", icon="functions").props("flat dense no-caps size=sm color=grey-8"):
            with ui.menu().props("max-height=70vh"):
                with ui.column().classes("p-2 gap-1"):
                    ui.label("Rows under the table: mean / median over the folds, each with or without ± std "
                             "(for the shown columns)").classes("text-xs text-grey-7 w-80")
                    self._agg_grid("table")
                    ui.label("Your own metrics: Settings > Custom test metrics").classes("text-xs text-grey-7 mt-1")
        with ui.button("Export", icon="ios_share").props("flat dense no-caps size=sm color=grey-8"):
            with ui.menu():
                ui.menu_item("Download CSV", on_click=lambda: self.export_table("csv"))
                ui.menu_item("Copy as Markdown", on_click=lambda: self.export_table("md"))
                ui.menu_item("Copy as LaTeX", on_click=lambda: self.export_table("tex"))
                ui.menu_item("Table designer (columns, order, LaTeX options)...",
                             on_click=lambda: self.open_table_designer("folds"))

    def export_table(self, kind: str) -> None:
        rows = metrics.values(metrics.fold_rows(self.fold_runs), self.table_columns())
        cols = self.table_columns()
        if kind == "csv":
            text = metrics.to_csv(rows, cols)
            path = self.s.out_dir / f"{self.s.spec.name}_folds_table.csv"
            try:
                path.write_text(text, encoding="utf-8")
                self.log(f"Saved {path}")
                ui.notify(f"Saved {path}", type="positive")
                if app.native.main_window is None:
                    ui.download.content(text, path.name)
            except OSError as exc:
                self.fail("Could not save the table", exc)
            return
        text = metrics.to_markdown(rows, cols) if kind == "md" else metrics.to_latex(rows, cols)
        ui.clipboard.write(text)
        ui.notify("Table copied as " + ("Markdown" if kind == "md" else "LaTeX"))

    def open_table_designer(self, prefer: str | None = None) -> None:
        """The table designer with the rows this session can offer: folds, the shown run, the experiments."""
        from . import tabledesign, tabledialog

        sources = {}
        if self.fold_runs:
            sources["Folds of the shown run"] = lambda: metrics.fold_rows(self.fold_runs)
        if self.s.run_path and Path(self.s.run_path).exists():
            sources["The shown run"] = lambda: metrics.model_rows([self.s.run_path], [self.s.spec.name])
        store = experiment.ExperimentStore(self.experiments_dir)
        sources["Experiments in the project folder (one row each)"] = \
            lambda: tabledesign.experiment_rows(store.list())
        if prefer == "experiments":
            sources = dict(sorted(sources.items(), key=lambda kv: not kv[0].startswith("Experiments")))
        initial = tabledesign.TableDesign(columns=self.table_columns(), aggs=self.table_aggs(),
                                          row_title="Fold" if self.fold_runs and prefer != "experiments" else "Model")
        tabledialog.open_designer(sources, self.s.out_dir, self.s.spec.name, log=self.log, initial=initial)

    def fold_table(self) -> None:
        """Every fold of the last run as a row, the chosen metrics as columns (metrics.py); a picker for the folds
        shown below. The rows come from metrics.fold_rows: a later mode can list different models instead."""
        source = metrics.fold_rows(self.fold_runs)
        if not source:
            return
        cols = self.table_columns()
        vals = metrics.values(source, cols)
        base = metrics.values(source, ["rrmse", "nis", "time", "per_restart"])
        rr = np.array([r["rrmse"] for r in base if r["rrmse"] is not None])
        ni = np.array([r["nis"] for r in base if r["nis"] is not None])
        with ui.card().classes("w-full p-2"):
            with ui.row().classes("items-center gap-4 w-full"):
                with ui.row().classes("items-center gap-1"):
                    ui.label(f"{len(source)} folds").classes("font-medium")
                    ui.icon("help_outline", size="16px", color="grey-6").tooltip(
                        "Tick any folds to see their restarts together, each fold in its own colours; click a row "
                        "to see one fold. Train time is the wall clock of the whole training (restarts may run in "
                        "parallel); the average per restart is each restart's own time, a fairer cost per "
                        "optimization. Columns picks what the table shows; Export saves or copies it.")
                if rr.size:
                    ui.label(f"RRMSE mean {rr.mean():.4f}, median {np.median(rr):.4f}, std {rr.std():.4f}")
                if ni.size:
                    ui.label(f"NIS mean {ni.mean():.4f}, median {np.median(ni):.4f}")
                tt = [r["time"] for r in base if r["time"] is not None]
                pr = [r["per_restart"] for r in base if r["per_restart"] is not None]
                if tt:
                    ui.label(f"Training {_secs(sum(tt))} in all" + (f", {_secs(float(np.mean(pr)))} per restart on average"
                                                                     if pr else ""))
                ui.space()
                self._table_menu()
            table_cols = [{"name": "row", "label": "Fold", "field": "row", "align": "left"}] + [
                {"name": k, "label": metrics.BY_KEY[k].label, "field": k, "align": "left"} for k in cols]
            table_rows = [{"row": v["row"], "fold": fold, **{k: metrics.fmt(v.get(k), metrics.BY_KEY[k].fmt)
                                                              for k in cols}}
                          for v, (_, _, fold) in zip(vals, source)]
            table_rows += [{**r, "fold": None} for r in metrics.aggregate_rows(vals, cols, self.table_aggs())]
            table = ui.table(columns=table_cols, rows=table_rows, row_key="row").props("dense flat") \
                .classes("w-full text-xs")
            table.on("rowClick", lambda e: self.show_folds([e.args[1]["fold"]]) if e.args[1].get("fold") else None)
            folds_all = [fold for _, _, fold in source]
            chosen = set(self.fold_choice)
            with ui.row().classes("items-center gap-1 mt-1"):
                ui.label("Show folds:").classes("text-xs text-grey-8")
                ui.checkbox("All", value=chosen >= set(folds_all),
                            on_change=lambda e: self.show_folds(folds_all if e.value else [])) \
                    .props("dense size=xs").classes("text-xs")
                for f in folds_all:
                    with ui.row().classes("items-center no-wrap gap-1 px-1 rounded") \
                            .style("border: 1px solid #e0e0e0; min-height: 24px"):  # one fold = one chip
                        ui.checkbox(str(f), value=f in chosen,
                                    on_change=lambda e, f=f: self.show_folds(
                                        sorted(set(self.fold_choice) | {f}) if e.value
                                        else [x for x in self.fold_choice if x != f])) \
                            .props("dense size=xs").classes("text-xs")
                        self._fold_swatch(f)
                ui.button("Clear", on_click=lambda: self.show_folds([])).props("flat dense size=sm") \
                    .tooltip("Untick every fold")

    def stop_script(self) -> None:
        self.runner.stop()
        self.log("[stopped by user]")

    def export(self, kind: str) -> None:
        from . import codegen

        try:
            self.s.project_dir.mkdir(parents=True, exist_ok=True)
            if kind == "py":
                path = self.s.write_script()
            else:
                path = self.s.project_dir / f"{self.s.spec.name}.ipynb"
                path.write_text(codegen.generate_notebook(self.s.spec, data_path=self.s.data_path_for_script()),
                                encoding="utf-8")
            self.log(f"Saved {path}")
            ui.notify(f"Saved {path}", type="positive")
            if app.native.main_window is None:
                ui.download.file(path)
        except Exception as exc:  # noqa: BLE001
            self.fail("Export failed", exc)

    async def save_project(self) -> None:
        """Save to the project's file; a project never saved (or whose file is gone) asks where (Save as)."""
        pf = self.s.project_file
        if pf is None or not Path(pf).parent.is_dir():
            await self.save_project_as()
            return
        self._write_project(Path(pf))

    async def save_project_as(self) -> None:
        """Pick a folder and a file name, save there, and make it the project's file."""
        pf = self.s.project_file
        start = filepicker.start_folder(pf.parent if pf else None, self.s.project_dir)
        name = pf.name if pf else f"{self.s.spec.name}.gpplus.json"
        path = await filepicker.pick("save", "project", folder=start, filename=name)
        if path is not None:
            self._write_project(path)

    def _write_project(self, path: Path) -> None:
        try:
            self.s.data_path_for_script()  # arrays from Python get saved so the project can reopen
            if not self.s.spec.data.path:
                self.s.spec.data.path = str(path.parent / f"{self.s.spec.name}_data.csv")
            dp = self.s.spec.data.path
            if dp and experiment.is_unpacked(dp) and self.s.df is not None:
                # opened from an experiment: the data lives in the unpacked copy, which a project must not point at
                copy = path.parent / f"{Path(path).name.split('.')[0]}_data.csv"
                self.s.df.to_csv(copy, index=False)
                self.s.spec.data.path, self.s.spec.data.sheet, self.s.spec.data.header_row = str(copy), None, 0
                self.log(f"Copied the experiment's data to {copy} for the project")
            path = self.s.spec.save(path)
            self.s.project_file = path.resolve()
            filepicker.RECENT.add("project", path)
            self.mark_saved()
            self.log(f"Saved project {path}")
            ui.notify(f"Saved {path}", type="positive")
        except Exception as exc:  # noqa: BLE001
            self.fail("Could not save the project", exc)

    # ------------------------------------------------------------------ experiments (.gpexp)
    @property
    def experiments_dir(self) -> Path:
        return Path(self.s.project_dir) / "experiments"

    def save_experiment_dialog(self) -> None:
        """Name (and notes) for an experiment file of the current setup, data and shown run(s)."""
        store = experiment.ExperimentStore(self.experiments_dir)
        cur = getattr(self.s, "experiment_file", None)
        default = cur.name[: -len(experiment.SUFFIX)] if cur else self.s.spec.name
        trained = self.s.run_path is not None and Path(self.s.run_path).exists()
        with ui.dialog() as dialog, ui.card().classes("w-[34rem] max-w-[95vw]"):
            ui.label("Save experiment").classes("text-base font-medium")
            ui.label("One file with the data setup, the GP model, the trainer settings, a copy of the data and "
                     + ("the trained model shown in the Training view (with every fold's run after a multi-fold run)."
                        if trained else "no trained model yet (train first to include it; it can be saved again).")
                     ).classes("text-sm text-grey-8")
            name = ui.input("Name", value=default).classes("w-full")
            notes = ui.textarea("Notes (optional)").props("autogrow").classes("w-full")
            where = ui.label().classes("text-xs text-grey-7 break-all")

            def show_where():
                try:
                    target = store.path_for(name.value)
                    where.text = f"{target}" + ("  (exists: it will be replaced)" if target.exists() else "")
                except ValueError as exc:
                    where.text = str(exc)
            name.on_value_change(lambda _: show_where())
            show_where()

            def save():
                try:
                    target = store.path_for(name.value)
                    path = experiment.save_experiment(target, self.s, notes=notes.value or "", name=name.value)
                    self.s.experiment_file = path.resolve()
                    self.mark_saved()
                    filepicker.RECENT.add("experiment", path)
                    self.log(f"Saved experiment {path}")
                    ui.notify(f"Saved {path.name}", type="positive")
                    dialog.close()
                except Exception as exc:  # noqa: BLE001
                    self.fail("Could not save the experiment", exc)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Save", icon="save", on_click=save)
        dialog.open()

    def open_experiment(self, path, force: bool = False) -> None:
        if not force and self.is_dirty():
            self.confirm_discard(lambda: self.open_experiment(path, force=True), "open the experiment")
            return
        try:
            self._suspend = True
            notes = experiment.open_experiment(path, self.s)
            self.mark_saved()
        except Exception as exc:  # noqa: BLE001
            self._suspend = False
            self.fail("Could not open the experiment", exc)
            return
        self._suspend = False
        filepicker.RECENT.add("experiment", path)
        RESTORE_NOTES.extend(f"Experiment {Path(path).name}: {n}" for n in notes)
        RESTORE_NOTES.append(f"Opened experiment {path}")
        self.run = None
        self.s.changed()
        ui.navigate.reload()

    def experiments_dialog(self) -> None:
        """The experiments manager: the project folder's experiments, with open / rename / duplicate / delete."""
        store = experiment.ExperimentStore(self.experiments_dir)
        with ui.dialog() as dialog, \
                ui.card().style("width: min(72rem, 94vw); max-width: 94vw; max-height: 90vh"):
            with ui.row().classes("w-full items-center"):
                ui.icon("science", size="22px").classes("text-primary")
                ui.label("Experiments").classes("text-base font-medium")
                ui.space()
                ui.button("Save current...", icon="save",
                          on_click=lambda: (dialog.close(), self.save_experiment_dialog())).props("flat dense no-caps")
                ui.button("Compare in a table...", icon="table_chart",
                          on_click=lambda: (dialog.close(), self.open_table_designer("experiments"))) \
                    .props("flat dense no-caps").tooltip("Every trained experiment as a row of a metrics table: pick "
                                                         "the columns and their order, export CSV, Markdown or LaTeX")
                ui.button("Import...", icon="file_download", on_click=lambda: do_import()).props("flat dense no-caps") \
                    .tooltip("Copy an experiment file (.gpexp) from elsewhere into this folder")
                ui.button(icon="close", on_click=dialog.close).props("flat dense round")
            ui.label(f"Folder: {store.folder}  ·  An experiment holds the setup, a copy of the data and the trained "
                     "model, so opening one shows its results without retraining. Delete moves the file to the "
                     "folder's .trash.").classes("text-xs text-grey-7 break-all")
            filter_in = ui.input(placeholder="Filter by name, model or notes").props("dense clearable") \
                .classes("w-80")
            body = ui.column().classes("w-full gap-1").style("overflow: auto; max-height: 64vh")
            current = getattr(self.s, "experiment_file", None)

            def metric_text(m: dict) -> str:
                keys = [("rrmse", "RRMSE"), ("nis", "NIS"), ("coverage", "cov."), ("r2", "R²")]
                bits = [f"{lab} {m[k]:.4g}" for k, lab in keys if isinstance(m.get(k), (int, float))]
                return " · ".join(bits) or "-"

            def refresh():
                body.clear()
                rows = store.rows()
                q = (filter_in.value or "").lower()
                if q:
                    rows = [r for r in rows if q in " ".join(str(r.get(k, "")) for k in
                                                             ("name", "model", "notes", "data")).lower()]
                with body:
                    if not rows:
                        ui.label("No experiments here yet. Build and train a model, then Save current... (or "
                                 "Save > Save experiment).").classes("text-sm text-grey-7 p-2")
                        return
                    grid = ui.grid().classes("w-full items-center gap-x-3 gap-y-1 text-xs") \
                        .style("grid-template-columns: minmax(10rem, 2fr) minmax(8rem, 1.5fr) minmax(7rem, 1fr) "
                               "minmax(10rem, 2fr) 8rem auto")
                    with grid:
                        for lab in ("Name", "Model", "Data", "Test scores", "Saved", ""):
                            ui.label(lab).classes("text-grey-7 font-medium")
                        for r in rows:
                            here = current is not None and Path(r["path"]).resolve() == Path(current).resolve()
                            with ui.column().classes("gap-0 min-w-0"):
                                ui.label(r["name"] + ("  (open)" if here else "")) \
                                    .classes("text-sm font-medium truncate w-full").tooltip(r["path"])
                                if r.get("notes"):
                                    ui.label(r["notes"]).classes("text-grey-7 truncate w-full").tooltip(r["notes"])
                            if r.get("error"):
                                ui.label(r["error"]).classes("text-negative").style("grid-column: span 4")
                            else:
                                ui.label(r.get("model", "")).classes("truncate").tooltip(r.get("trainer", ""))
                                ui.label(r.get("data", ""))
                                ui.label((metric_text(r.get("metrics") or {})
                                          + (f" ({r['n_folds']} folds)" if r.get("n_folds") else ""))
                                         if r.get("trained") else "not trained") \
                                    .classes("" if r.get("trained") else "text-grey-6")
                                ui.label(r["modified"])
                            p = r["path"]
                            with ui.row().classes("no-wrap gap-0 items-center"):
                                ui.button("Open", icon="folder_open", on_click=lambda p=p: (dialog.close(),
                                                                                           self.open_experiment(p))) \
                                    .props("flat dense no-caps").set_enabled(not r.get("error"))
                                ui.button(icon="edit", on_click=lambda p=p: rename(p)).props("flat dense round") \
                                    .tooltip("Rename")
                                ui.button(icon="content_copy", on_click=lambda p=p: dup(p)) \
                                    .props("flat dense round").tooltip("Duplicate")
                                ui.button(icon="delete", on_click=lambda p=p: delete(p)).props("flat dense round") \
                                    .tooltip("Delete (moves it to the folder's .trash)")

            def rename(p):
                with ui.dialog() as d2, ui.card():
                    name = ui.input("New name", value=Path(p).name[: -len(experiment.SUFFIX)]).classes("w-80")

                    def go():
                        try:
                            new = store.rename(p, name.value)
                            if current is not None and Path(p).resolve() == Path(current).resolve():
                                self.s.experiment_file = new.resolve()
                            d2.close()
                            refresh()
                        except Exception as exc:  # noqa: BLE001
                            ui.notify(str(exc), type="negative")
                    with ui.row().classes("w-full justify-end"):
                        ui.button("Cancel", on_click=d2.close).props("flat")
                        ui.button("Rename", on_click=go)
                d2.open()

            def dup(p):
                try:
                    store.duplicate(p)
                    refresh()
                except Exception as exc:  # noqa: BLE001
                    ui.notify(str(exc), type="negative")

            def delete(p):
                with ui.dialog() as d2, ui.card():
                    ui.label(f"Delete {Path(p).name}?").classes("font-medium")
                    ui.label("It is moved to the experiments folder's .trash subfolder, so you can get it back "
                             "from there.").classes("text-sm text-grey-8")
                    def go():
                        try:
                            where = store.delete(p)
                            self.log(f"Moved {Path(p).name} to {where}")
                            d2.close()
                            refresh()
                        except Exception as exc:  # noqa: BLE001
                            ui.notify(str(exc), type="negative")
                    with ui.row().classes("w-full justify-end"):
                        ui.button("Cancel", on_click=d2.close).props("flat")
                        ui.button("Delete", icon="delete", on_click=go).props("color=negative")
                d2.open()

            async def do_import():
                src = await filepicker.pick("open", "experiment", folder=filepicker.start_folder(None, store.folder))
                if not src:
                    return
                try:
                    new = store.import_(src)
                    ui.notify(f"Imported as {new.name}", type="positive")
                    refresh()
                except Exception as exc:  # noqa: BLE001
                    ui.notify(f"Could not import: {exc}", type="negative")

            filter_in.on_value_change(lambda _: refresh())
            refresh()
        dialog.open()

    async def open_project_dialog(self) -> None:
        pf = self.s.project_file
        result = await filepicker.pick("open", "project", folder=filepicker.start_folder(
            pf.parent if pf else None, self.s.project_dir))
        if result:
            result = str(result)
            try:
                self._suspend = True
                self.s.open_project(result.strip().strip('"'))
                self.mark_saved()
            except Exception as exc:  # noqa: BLE001
                self._suspend = False
                self.fail("Could not open the project", exc)
                return
            self._suspend = False
            filepicker.RECENT.add("project", result)
            self.s.changed()
            self.log(f"Opened project {result}")
            ui.navigate.reload()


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
    import time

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


def _root() -> None:
    ui.page_title("GP+ GUI (beta)")
    MainPage(STATE, RUNNER).build()


def _tolerate_closed_websockets() -> None:
    """Let the server shut down when a browser's websocket is already closed.

    NiceGUI runs uvicorn with the wsproto websocket backend. When a page has just dropped its
    connection (a Restart, a closed tab), uvicorn's shutdown still tries to send it a close frame;
    wsproto refuses with LocalProtocolError, the error escapes ``ui.run`` and the app exits with a
    traceback instead of finishing its shutdown (and its restart). Close such a connection quietly.
    """
    try:
        from uvicorn.protocols.websockets.wsproto_impl import WSProtocol
        from wsproto.utilities import LocalProtocolError
    except ImportError:  # another backend or uvicorn layout: nothing to patch
        return
    if getattr(WSProtocol.shutdown, "_gpplus_safe", False):
        return
    original = WSProtocol.shutdown

    def shutdown(self) -> None:
        try:
            original(self)
        except LocalProtocolError:  # the peer is gone already: just drop the transport
            self.transport.close()

    shutdown._gpplus_safe = True
    WSProtocol.shutdown = shutdown


def run_app(native: bool = True, port: Optional[int] = None, show: bool = True) -> None:
    """Start the GUI (blocks until the window is closed)."""
    _tolerate_closed_websockets()
    if native:
        try:
            import webview  # noqa: F401
        except ImportError:
            print("pywebview is not installed, opening in the browser instead (pip install pywebview).")
            native = False
    kwargs = dict(root=_root, title="GP+ GUI (beta)", reload=False, native=native, show=show,
                  favicon="📈", dark=False)
    if native:
        kwargs["window_size"] = (1500, 950)
    if port:
        kwargs["port"] = port
    if SETTINGS.warmup_at_start:
        try:
            warm = warmup.start(env=SETTINGS.script_env())  # background, low priority; nothing is shown or timed
            app.on_shutdown(lambda: warmup.stop(warm))
        except Exception:  # noqa: BLE001  (the warm-up is optional; never block the app)
            pass
    app.on_shutdown(RUNNER.stop)
    app.on_shutdown(BENCH.stop)
    app.on_shutdown(STUDY.stop)
    app.on_shutdown(lambda: SESSION.save(STATE) if SETTINGS.restore_session else None)  # before the temp folder goes
    app.on_shutdown(STATE.cleanup_temp)
    try:  # live traces and temp data left by an app that was closed mid-run or crashed
        livetrace.remove_stale()  # live folders untouched for a day
        livetrace.remove_stale(7 * 24 * 3600, prefixes=("gpplus_gui_",))  # temp data untouched for a week
    except Exception:  # noqa: BLE001  (tidying up must never stop the app)
        pass
    ui.run(**kwargs)
