"""Which summary boxes and plots the Training tab shows, and in what order.

The choice is kept per user in ``~/.gpplus_gui/training_layout.json``, so it carries over between runs
and app sessions. Items a run cannot show (a 1D fit for a 3D model, per-restart test charts in deployment
mode) keep their place in the order and simply are not listed for that run.

Deployment view hides every chart that scores the restarts on the test data (test RRMSE / NIS against
iteration and against training loss): while a model is being trained there is no test data yet.
"""

from __future__ import annotations

import json
from pathlib import Path

from .paths import CONFIG_DIR
from typing import Callable, Optional

from . import capabilities as caps
from . import trainviz
from .runfile import GPRun

LAYOUT_FILE = CONFIG_DIR / "training_layout.json"
LAYOUT_VERSION = 3  # 2: trajectories kept together after the other plots; 3: plots put in DEFAULT_ORDER once
MAX_DEFAULT_TRAJECTORIES = 4  # with more hyperparameters, only the first few trajectories start ticked

# Plots that are not per-hyperparameter: key -> (label in the panel, chart builder).
FIXED_PLOTS: dict[str, tuple[str, Callable[[GPRun], Optional[dict]]]] = {
    "loss": ("Training loss vs iteration", trainviz.loss_chart),
    "rrmse_vs_iter": ("Test RRMSE vs iteration", lambda r: trainviz.test_curve_chart(r, "rrmse")),
    "nis_vs_iter": ("Test NIS vs iteration", lambda r: trainviz.test_curve_chart(r, "nis")),
    "kflow": ("Kernel flow ρ vs iteration", trainviz.kflow_chart),
    "fit1d": ("1D fit", trainviz.fit_1d_chart),
    "rrmse_vs_loss": ("Test RRMSE vs training loss", lambda r: trainviz.restart_test_chart(r, "rrmse")),
    "nis_vs_loss": ("Test NIS vs training loss", lambda r: trainviz.restart_test_chart(r, "nis")),
    "parity": ("Predicted vs true (test)", trainviz.parity_chart),
    "zscore": ("Test z-scores", trainviz.zscore_chart),
    "finals": ("Final values of every restart", lambda r, **kw: trainviz.finals_chart(r, **kw)),
}
# Per-plot settings behind each plot's gear: key -> [(name, label, choices or bool, default)]. A plot listed here
# gets a gear; its builder takes the settings as keyword arguments.
PLOT_SETTINGS: dict[str, list[tuple]] = {
    "finals": [
        ("show", "Show", {"all": "All restarts", "chosen": "Chosen only (each fold's selected restart)"}, "all"),
        ("style", "Plot style", trainviz.FINALS_STYLES, "strip"),
        ("outliers", "Show outliers", bool, True),
        ("yaxis", "Y axis", {"shared": "Shared", "per": "Per hyperparameter (each scaled to its min-max)"}, "shared"),
    ],
}


def settings_for(key: str, saved: Optional[dict]) -> dict:
    """A plot's settings: the saved values over the defaults, unknown or stale ones dropped."""
    out = {}
    for name, _, choices, default in PLOT_SETTINGS.get(key, []):
        v = (saved or {}).get(name, default)
        ok = isinstance(v, bool) if choices is bool else v in choices
        out[name] = v if ok else default
    return out
WIDE = {"finals"}  # spans both columns
if not caps.KERNEL_FLOWS:  # hidden in this build: old run files' rho curves are not drawn
    FIXED_PLOTS.pop("kflow", None)
FOLD_LEGEND = {"loss", "rrmse_vs_iter", "nis_vs_iter", "kflow", "rrmse_vs_loss", "nis_vs_loss", "finals"}
# Deployment view: what you would see if no model had met the test data while training. Test scores
# along the iterations need test data during training, and test scores against the final training
# loss compare every restart on it, so both kinds are hidden.
DEPLOYMENT_HIDDEN = {"rrmse_vs_iter", "nis_vs_iter", "rrmse_vs_loss", "nis_vs_loss"}
# Light recording skips the test scores along the restarts; these plots then show a note instead.
LIGHT_SKIPS = {"rrmse_vs_iter", "nis_vs_iter"}
LIGHT_NOTE = ("Not recorded: this run used light recording. Pick Recording: Full in Trainer setup (or the button "
              "above the plots) and run again to get the test scores along every restart.")
HYPER = "hyper:"  # plot key prefix for a hyperparameter trajectory, followed by its label
# The order a new (or reset) layout lists the plots in. Plots not named here follow, in the order
# all_charts gives them: the other fixed plots (1D fit), then the other trajectories.
DEFAULT_ORDER = [
    "loss", "parity", "rrmse_vs_loss", "nis_vs_loss", "nis_vs_iter", "rrmse_vs_iter", "zscore", "finals",
    "kflow", HYPER + "Noise (log10)", HYPER + "Mean constant", HYPER + "Output scale (log10)",
]
DEFAULT_HIDDEN = {"kflow"}  # listed (tick to show) but not shown in a new layout: Kernel flow rho is experimental
if not caps.KERNEL_FLOWS:
    DEFAULT_ORDER.remove("kflow")


def default_rank(key: str) -> int:
    """Where ``key`` goes in the default order (ties keep their given order)."""
    if key in DEFAULT_ORDER:
        return DEFAULT_ORDER.index(key)
    if not key.startswith(HYPER):
        fixed = list(FIXED_PLOTS)
        return len(DEFAULT_ORDER) + (fixed.index(key) if key in fixed else len(fixed))
    return len(DEFAULT_ORDER) + len(FIXED_PLOTS) + 1


def default_order(keys: list[str]) -> list[str]:
    return sorted(keys, key=default_rank)


def all_charts(run: GPRun, deployment: bool = False, settings: Optional[dict] = None) -> dict[str, dict]:
    """Every chart this run can show, by key, in default order (charts a run cannot draw are left out).

    ``deployment``: leave out the per-restart test charts (``DEPLOYMENT_HIDDEN``).
    """
    out: dict[str, dict] = {}
    keys = list(FIXED_PLOTS) + [HYPER + h for h in run.hyper_labels]  # trajectories together, last
    for k in keys:
        if k == "finals" and not run.hypers or deployment and k in DEPLOYMENT_HIDDEN:
            continue
        opt = chart(run, k, settings_for(k, (settings or {}).get(k)) if k in PLOT_SETTINGS else None)
        if opt is None and k in LIGHT_SKIPS and trainviz.light_recording(run):
            opt = trainviz.note_chart(FIXED_PLOTS[k][0], LIGHT_NOTE)  # keeps its place: the plot is not gone
        if opt is not None:
            out[k] = trainviz.fold_legend(opt, run) if k in FOLD_LEGEND or k.startswith(HYPER) else opt
    return out


def plot_label(key: str) -> str:
    return f"Trajectory: {key[len(HYPER):]}" if key.startswith(HYPER) else FIXED_PLOTS[key][0]


def chart(run: GPRun, key: str, settings: Optional[dict] = None) -> Optional[dict]:
    if key.startswith(HYPER):
        return trainviz.trajectory_chart(run, run.hyper_labels.index(key[len(HYPER):]))
    return FIXED_PLOTS[key][1](run, **(settings or {}))


# Plot widths on a 12-unit grid. "auto" follows the Columns setting (wide plots such as "finals": full width).
WIDTHS = {"auto": ("Auto", None), "full": ("Full", 12), "3/4": ("3/4", 9), "2/3": ("2/3", 8), "1/2": ("1/2", 6),
          "1/3": ("1/3", 4), "1/4": ("1/4", 3)}
COLUMN_CHOICES = (1, 2, 3, 4)
MIN_HEIGHT, MAX_HEIGHT = 120, 1600  # px a plot's height can be dragged to


def custom_span(width) -> Optional[int]:
    """Grid units of a dragged width ("5/12", from dragging a plot's edge), else None."""
    if isinstance(width, str) and width.endswith("/12") and width[:-3].isdigit() and 1 <= int(width[:-3]) <= 12:
        return int(width[:-3])
    return None


def width_label(width: str) -> str:
    return WIDTHS[width][0] if width in WIDTHS else width


class Layout:
    """Ordered [key, shown] lists for the summary boxes and the plots, the plot grid's columns and each plot's width."""

    def __init__(self, boxes: Optional[list] = None, plots: Optional[list] = None, path: Optional[Path] = None,
                 deployment_view: bool = False, columns: int = 2, widths: Optional[dict] = None):
        self.boxes: list[list] = [list(x) for x in boxes or []]
        self.plots: list[list] = [list(x) for x in plots or []]
        self.path = path
        self.deployment_view = bool(deployment_view)  # show only what the selected model would show
        self.columns = int(columns) if int(columns) in COLUMN_CHOICES else 2
        self.widths: dict[str, str] = {k: v for k, v in (widths or {}).items()
                                       if (v in WIDTHS or custom_span(v)) and v != "auto"}
        self.sections: dict[str, bool] = {"boxes": True, "plots": True}  # whole sections on / off
        self.fold_colors: dict[str, list] = {}  # fold number -> [main, highlight] chosen by the user
        self.table_columns: Optional[list] = None  # metrics.METRICS keys of the results table (None: defaults)
        self.plot_settings: dict[str, dict] = {}  # plot key -> its gear settings (PLOT_SETTINGS)
        self.table_aggs: Optional[dict] = None  # metric -> mean / median (± std) rows of the results table
        self.box_aggs: Optional[dict] = None  # metric -> mean / median (± std) summary boxes of several folds
        self.style_defaults: dict = {}  # plotstyle master defaults (empty: the built-in look)
        self.plot_styles: dict[str, dict] = {}  # plot key -> its style overrides ("" = use the master default)

    def set_plot_setting(self, key: str, name: str, value) -> None:
        self.plot_settings.setdefault(key, {})[name] = value
        self.plot_settings[key] = settings_for(key, self.plot_settings[key])
        self.save()

    def set_section(self, kind: str, shown: bool) -> None:
        if kind in self.sections:
            self.sections[kind] = bool(shown)
            self.save()
    def span(self, key: str) -> int:
        """Grid units (of 12) a plot takes: its own width, else 12 / columns (wide plots: the full row)."""
        w = self.widths.get(key, "auto")
        if custom_span(w):
            return custom_span(w)
        if w != "auto":
            return WIDTHS[w][1]
        return 12 if key in WIDE else 12 // self.columns

    def set_columns(self, n: int) -> None:
        if int(n) in COLUMN_CHOICES:
            self.columns = int(n)
            self.save()

    def set_width(self, key: str, width: str) -> None:
        if width not in WIDTHS:
            return
        if width == "auto":
            self.widths.pop(key, None)
        else:
            self.widths[key] = width
        self.save()

    def set_span(self, key: str, span: int) -> None:
        """A plot's width in grid units (1 to 12, from dragging its edge): a named width where one fits."""
        span = max(1, min(12, int(span)))
        named = [w for w, (_, n) in WIDTHS.items() if n == span]
        if named:
            self.set_width(key, named[0])
        else:
            self.widths[key] = f"{span}/12"
            self.save()

    def set_height(self, key: str, px: Optional[int]) -> None:
        """A plot's height in pixels (from dragging its bottom edge); None: back to its style's height."""
        st = dict(self.plot_styles.get(key, {}))
        if px is None:
            st.pop("height", None)
        else:
            st["height"] = max(MIN_HEIGHT, min(MAX_HEIGHT, int(px)))
        if st:
            self.plot_styles[key] = st
        else:
            self.plot_styles.pop(key, None)
        self.save()

    def reset_sizes(self, keys: Optional[list[str]] = None) -> None:
        """Default widths and heights (dragged or picked) for ``keys`` (None: every plot)."""
        for key in list(self.widths) if keys is None else keys:
            self.widths.pop(key, None)
        for key in list(self.plot_styles) if keys is None else keys:
            st = {k: v for k, v in self.plot_styles.get(key, {}).items() if k != "height"}
            if st:
                self.plot_styles[key] = st
            else:
                self.plot_styles.pop(key, None)
        self.save()

    @classmethod
    def load(cls, path: Path = LAYOUT_FILE) -> "Layout":
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            lay = cls(d.get("boxes"), d.get("plots"), path, d.get("deployment_view", False), d.get("columns", 2),
                      d.get("widths"))
            lay.sections.update({k: bool(v) for k, v in (d.get("sections") or {}).items() if k in lay.sections})
            lay.plot_settings = {k: settings_for(k, v) for k, v in (d.get("plot_settings") or {}).items()
                                 if k in PLOT_SETTINGS and isinstance(v, dict)}
            for name in ("style_defaults", "plot_styles"):
                if isinstance(d.get(name), dict):
                    setattr(lay, name, d[name])
            for name in ("table_aggs", "box_aggs"):
                if isinstance(d.get(name), dict):
                    setattr(lay, name, d[name])
            if isinstance(d.get("table_columns"), list):
                lay.table_columns = [str(k) for k in d["table_columns"]]
            lay.fold_colors = {str(k): list(v)[:2] for k, v in (d.get("fold_colors") or {}).items()
                               if isinstance(v, (list, tuple)) and len(v) >= 2}
            if int(d.get("version", 1)) < 3:  # older files: plots once into the new default order (ticks kept)
                lay.plots = sorted(lay.plots, key=lambda x: default_rank(x[0]))
            return lay
        except Exception:  # noqa: BLE001  (missing or broken file: start fresh)
            return cls(path=path)

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"version": LAYOUT_VERSION, "boxes": self.boxes, "plots": self.plots,
                                             "deployment_view": self.deployment_view, "columns": self.columns,
                                             "widths": self.widths, "sections": self.sections,
                                             "fold_colors": self.fold_colors,
                                             "table_columns": self.table_columns,
                                             "plot_settings": self.plot_settings,
                                             "table_aggs": self.table_aggs, "box_aggs": self.box_aggs,
                                             "style_defaults": self.style_defaults,
                                             "plot_styles": self.plot_styles}, indent=1),
                                 encoding="utf-8")
        except OSError:
            pass

    def _list(self, kind: str) -> list[list]:
        return self.boxes if kind == "boxes" else self.plots

    def merge(self, box_keys: list[str], plot_keys: list[str]) -> None:
        """Add items not seen before. A new plot goes after the last plot that comes before it in
        DEFAULT_ORDER, so a fresh layout is in the default order and other trajectories stay together."""
        known = {k for k, _ in self.boxes}
        self.boxes += [[k, True] for k in box_keys if k not in known]
        known = {k for k, _ in self.plots}
        shown_now = {k for k, on in self.plots if on}
        n_hyper = sum(1 for k in plot_keys if k.startswith(HYPER) and k in shown_now)
        for k in default_order([k for k in plot_keys if k not in known]):
            shown = k not in DEFAULT_HIDDEN
            if k.startswith(HYPER):
                shown = n_hyper < MAX_DEFAULT_TRAJECTORIES
                n_hyper += 1
            rank = default_rank(k)
            after = max((i for i, (key, _) in enumerate(self.plots) if default_rank(key) <= rank), default=-1)
            self.plots.insert(after + 1, [k, shown])

    def visible(self, kind: str, keys: list[str]) -> list[str]:
        """The shown items among ``keys`` (what this run has), in layout order."""
        have = set(keys)
        return [k for k, on in self._list(kind) if on and k in have]

    def ordered(self, kind: str, keys: list[str]) -> list[tuple[str, bool]]:
        have = set(keys)
        return [(k, on) for k, on in self._list(kind) if k in have]

    def toggle(self, kind: str, key: str, shown: bool) -> None:
        for item in self._list(kind):
            if item[0] == key:
                item[1] = bool(shown)
        self.save()

    def move(self, kind: str, key: str, step: int, among: Optional[list[str]] = None) -> None:
        """Move ``key`` up (-1) or down (+1), past the next item this run shows (``among``)."""
        items = self._list(kind)
        idx = [i for i, (k, _) in enumerate(items) if among is None or k in among]
        pos = [i for i in idx if items[i][0] == key]
        if not pos:
            return
        j = idx.index(pos[0]) + step
        if 0 <= j < len(idx):
            a, b = pos[0], idx[j]
            items[a], items[b] = items[b], items[a]
            self.save()

    def move_to(self, kind: str, key: str, target: str) -> bool:
        """Put ``key`` where ``target`` is (dragged onto it): before it moving up, after it moving down."""
        items = self._list(kind)
        keys = [k for k, _ in items]
        if key == target or key not in keys or target not in keys:
            return False
        item = items.pop(keys.index(key))
        items.insert(keys.index(target), item)
        self.save()
        return True

    def reset(self, box_keys: list[str], plot_keys: list[str]) -> None:
        self.boxes, self.plots, self.widths, self.columns = [], [], {}, 2
        self.merge(box_keys, plot_keys)
        self.reset_sizes()  # dragged heights too (saves)
