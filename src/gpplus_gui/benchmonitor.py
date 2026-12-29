"""Read the live events GPplus writes while it trains (``gpplus.monitor``).

A job started with ``GPPLUS_MONITOR_DIR=<folder>`` gets one ``<pid>.jsonl`` file per
process there (the experiment's main process and each restart's worker). ``JobMonitor``
reads only the bytes added since the last poll and keeps:

* ``fits``: every model fit in order of ``fit_start``, each with its restarts' loss
  traces and final results, and the fit summary (``fit_end``),
* ``evals``: test metrics of each fitted model, in the order they finished (one per run
  of the experiment, or two when GP and TabPFN run together),
* ``logs``: GPplus warnings and other log messages.

Numpy and the standard library only, so it can be tested without GPplus.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

MAX_POINTS = 300  # per restart in the live loss chart


@dataclass
class Restart:
    index: int
    iters: list = field(default_factory=list)
    losses: list = field(default_factory=list)
    end: Optional[dict] = None

    @property
    def done(self) -> bool:
        return self.end is not None

    @property
    def loss(self) -> Optional[float]:
        if self.end is not None:
            return self.end.get("loss")
        return self.losses[-1] if self.losses else None


@dataclass
class Fit:
    id: str
    start: dict
    restarts: dict = field(default_factory=dict)  # index -> Restart
    end: Optional[dict] = None
    eval: Optional[dict] = None
    number: int = 0  # 1-based, in order of fit_start

    @property
    def num_inits(self) -> int:
        return int(self.start.get("num_inits") or len(self.restarts) or 0)

    def restart(self, i: int) -> Restart:
        if i not in self.restarts:
            self.restarts[i] = Restart(i)
        return self.restarts[i]

    @property
    def n_done(self) -> int:
        return sum(r.done for r in self.restarts.values())

    def best(self) -> Optional[int]:
        vals = [(r.loss, i) for i, r in self.restarts.items() if r.loss is not None and np.isfinite(r.loss)]
        return min(vals)[1] if vals else None

    def trace(self, i: int):
        r = self.restarts[i]
        n = min(len(r.iters), len(r.losses))
        it, loss = np.asarray(r.iters[:n], dtype=float), np.asarray(r.losses[:n], dtype=float)
        if n > MAX_POINTS:
            keep = np.unique(np.r_[np.linspace(0, n - 1, MAX_POINTS).astype(int), n - 1])
            it, loss = it[keep], loss[keep]
        return it, loss


class _File:
    def __init__(self):
        self.offset = 0
        self.partial = ""


class JobMonitor:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.fits: dict[str, Fit] = {}
        self.evals: list[dict] = []
        self.logs: list[dict] = []
        self._files: dict[str, _File] = {}
        self._pending: list[dict] = []  # restart events that arrived before their fit_start

    # ------------------------------------------------------------------ reading
    def poll(self) -> bool:
        if not self.folder.is_dir():
            return False
        rows = []
        for p in sorted(self.folder.glob("*.jsonl")):
            st = self._files.setdefault(p.name, _File())
            try:
                with open(p, "r", encoding="utf-8") as f:
                    f.seek(st.offset)
                    chunk = f.read()
                    st.offset = f.tell()
            except OSError:
                continue
            if not chunk:
                continue
            lines = (st.partial + chunk).split("\n")
            st.partial = lines.pop()
            for line in lines:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
        if not rows:
            return False
        rows = self._pending + rows
        self._pending = []
        rows.sort(key=lambda r: (r.get("kind") != "fit_start", r.get("t", 0)))
        for row in rows:
            self._apply(row)
        return True

    def _apply(self, row: dict) -> None:
        kind = row.get("kind")
        fid = row.get("fit")
        if kind == "fit_start":
            if fid not in self.fits:
                self.fits[fid] = Fit(fid, row, number=len(self.fits) + 1)
            return
        if kind in ("iter", "restart_start", "restart_end"):
            fit = self.fits.get(fid)
            if fit is None:
                self._pending.append(row)
                return
            r = fit.restart(int(row.get("restart") or 0))
            if kind == "iter":
                r.iters.append(row.get("it"))
                r.losses.append(row.get("loss") if row.get("loss") is not None else np.nan)
            elif kind == "restart_end":
                r.end = row
            return
        if kind == "fit_end" and fid in self.fits:
            self.fits[fid].end = row
            return
        if kind == "eval":
            self.evals.append(row)
            if fid in self.fits:
                self.fits[fid].eval = row
            return
        if kind in ("log", "note"):
            self.logs.append(row)

    # ------------------------------------------------------------------ views
    @property
    def current(self) -> Optional[Fit]:
        return list(self.fits.values())[-1] if self.fits else None

    def evals_for(self, model: str) -> list[dict]:
        return [e for e in self.evals if e.get("model") == model]

    def metric_series(self, model: str, metric: str) -> list[Optional[float]]:
        return [e.get("metrics", {}).get(metric) for e in self.evals_for(model)]

    def warnings(self) -> list[dict]:
        return [r for r in self.logs if r.get("level") in ("warning", "error", "critical")]

    def status(self) -> str:
        fit = self.current
        if fit is None:
            if self.evals:
                return (f"{len(self.evals)} fits finished. This model reports only its test scores "
                        "(no per-restart training events).")
            return "waiting for the first fit..."
        parts = [f"fit {fit.number}: {fit.n_done} of {fit.num_inits} restarts done"]
        running = [r for r in fit.restarts.values() if not r.done and r.iters]
        if running:
            parts.append("running " + ", ".join(f"#{r.index} at iteration {r.iters[-1]}" for r in running[:4]))
        best = fit.best()
        if best is not None:
            parts.append(f"best loss {fit.restarts[best].loss:.5g} (restart {best})")
        return "  ·  ".join(parts)


# ---------------------------------------------------------------------------
# Charts (ECharts option dicts)
# ---------------------------------------------------------------------------
GREY, RED = "#9aa5b1", "#d64545"


def fit_loss_chart(fit: Fit, title: Optional[str] = None) -> dict:
    """Loss minus the lowest loss so far, log scale, for every restart of one fit; the current best is red.

    Subtracting the best loss puts every restart on one log axis, so the first iterations
    (often orders of magnitude higher) do not flatten the end, where restarts part ways.
    """
    best = fit.best()
    floor = min((float(np.nanmin(r.losses)) for r in fit.restarts.values()
                 if r.losses and np.isfinite(np.nanmin(r.losses))), default=0.0)
    eps = 1e-6 * max(1.0, abs(floor))
    series = []
    for i in sorted(fit.restarts):
        it, loss = fit.trace(i)
        if not len(it):
            continue
        is_best = i == best
        series.append({
            "name": f"restart {i}", "type": "line", "showSymbol": False, "z": 3 if is_best else 2,
            "data": [[float(a), float(b - floor + eps)] for a, b in zip(it, loss) if np.isfinite(b)],
            "lineStyle": {"width": 2.2 if is_best else 1, "color": RED if is_best else GREY,
                          "opacity": 1 if is_best else 0.7},
            "itemStyle": {"color": RED if is_best else GREY},
        })
    return {
        "title": {"text": title or f"Fit {fit.number}: training loss of each restart",
                  "textStyle": {"fontSize": 12, "fontWeight": "normal"}, "left": "center"},
        "tooltip": {"trigger": "item", "formatter": "{a}: {c}"},
        "grid": {"left": 60, "right": 16, "top": 32, "bottom": 36},
        "xAxis": {"type": "value", "name": "iteration", "nameLocation": "middle", "nameGap": 22,
                  "axisLabel": {"fontSize": 9}},
        "yAxis": {"type": "log", "name": f"loss − ({floor:.5g})", "axisLabel": {"fontSize": 9}},
        "series": series,
        "animation": False,
    }


def final_loss_chart(fit: Fit) -> dict:
    """Final (or current) loss of each restart; restarts within 1e-3 of the best are red."""
    rows = [(i, r.loss, r.done) for i, r in sorted(fit.restarts.items()) if r.loss is not None]
    best = min((l for _, l, _ in rows), default=None)
    tol = 1e-3 * max(1.0, abs(best)) if best is not None else 0
    data = []
    for i, loss, done in rows:
        near = best is not None and loss - best <= tol
        data.append({"value": [i, loss], "itemStyle": {"color": RED if near else GREY,
                                                        "opacity": 1 if done else 0.45}})
    return {
        "title": {"text": "Final loss by restart (red: reached the best)",
                  "textStyle": {"fontSize": 12, "fontWeight": "normal"}, "left": "center"},
        "tooltip": {"trigger": "item"},
        "grid": {"left": 60, "right": 16, "top": 32, "bottom": 36},
        "xAxis": {"type": "value", "name": "restart", "nameLocation": "middle", "nameGap": 22, "minInterval": 1,
                  "axisLabel": {"fontSize": 9}},
        "yAxis": {"type": "value", "name": "loss", "scale": True, "axisLabel": {"fontSize": 9}},
        "series": [{"type": "scatter", "symbolSize": 9, "data": data}],
        "animation": False,
    }


def run_metric_chart(metric: str, series: dict[str, list], log_y: bool = True) -> dict:
    """One point per run of the experiment, for each source (e.g. "this run" and "paper archive")."""
    colors = {"this run": "#2f6fd6", "paper archive": "#e0a33a"}
    out = []
    for name, values in series.items():
        pts = [[i + 1, v] for i, v in enumerate(values) if v is not None and np.isfinite(v) and (v > 0 or not log_y)]
        this = name == "this run"
        out.append({"name": name, "type": "line", "data": pts, "symbolSize": 10 if this else 8, "z": 3 if this else 2,
                    "symbol": "circle" if this else "emptyDiamond",
                    "lineStyle": {"width": 1.2, "type": "dashed" if name != "this run" else "solid"},
                    "itemStyle": {"color": colors.get(name)}})
    return {
        "title": {"text": f"{metric} per run", "textStyle": {"fontSize": 12, "fontWeight": "normal"},
                  "left": "center"},
        "legend": {"bottom": 0, "textStyle": {"fontSize": 10}},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 60, "right": 16, "top": 32, "bottom": 58},
        "xAxis": {"type": "value", "name": "run", "minInterval": 1, "nameLocation": "middle", "nameGap": 20,
                  "axisLabel": {"fontSize": 9}},
        "yAxis": {"type": "log" if log_y else "value", "scale": True, "axisLabel": {"fontSize": 9}},
        "series": out,
        "animation": False,
    }
