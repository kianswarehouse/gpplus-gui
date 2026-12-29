"""Several folds' run files shown as one: every restart of every chosen fold.

``MultiRun`` behaves like ``runfile.GPRun`` for the charts that compare restarts (loss, test
scores along training, trajectories, final values), with each fold's selected restart
highlighted in that fold's colour. Charts of one model (predicted vs true, z-scores, 1D fit)
need a single fold. Numpy only.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .runfile import GPRun

# Colour pairs of the folds shown together: (main, highlight) = (the fold's other restarts, its chosen restart).
# The first pair is the one-run look (blue / red); the rest follow in the order of the ticked folds. Main colours are
# cool / muted and highlights warm / saturated so the chosen restart stands out in every pair (and none is the run
# overlay's near-black).
FOLD_PAIRS = [("#4f6fd9", "#d9534f"),  # blue / red (the one-run look)
              ("#2ca02c", "#ff7f0e"),  # green / orange
              ("#9467bd", "#e6b800"),  # purple / gold
              ("#17becf", "#e377c2"),  # teal / pink
              ("#8c564b", "#7fdc00"),  # brown / lime
              ("#708090", "#ff4500"),  # slate grey / orange-red
              ("#bcbd22", "#3f51b5"),  # olive / indigo
              ("#1f3a93", "#ffd700"),  # navy / yellow
              ("#006d2c", "#ff69b4"),  # dark green / hot pink
              ("#800000", "#56b4e9")]  # maroon / sky blue
FOLD_COLORS = [c for pair in FOLD_PAIRS for c in pair]
GREY = "#b0b0b0"  # other restarts when more than len(FOLD_PAIRS) folds are coloured
UNIFORM_FROM = 4  # all folds ticked and at least this many: one colour scheme (Settings > Layout can colour each)


def fold_pairs(chosen: list[int], all_folds: list[int], custom: Optional[dict] = None,
               color_all: bool = False) -> list[tuple[str, str]]:
    """The (main, highlight) colours of each chosen fold, in order.

    Several folds (not all): a pair each, in tick order, unless ``custom`` (fold -> [main, highlight]) sets one.
    All folds ticked (when there are at least UNIFORM_FROM of them): one blue / red scheme for every fold, unless
    ``color_all``; with two or three folds they are always told apart. More folds than pairs: grey for the other
    restarts and a colour only for each fold's chosen restart."""
    custom = {int(k): tuple(v) for k, v in (custom or {}).items()}
    n = len(chosen)
    if n >= UNIFORM_FROM and set(chosen) >= set(all_folds) and not color_all:
        return [FOLD_PAIRS[0]] * n
    if n > len(FOLD_PAIRS):
        return [custom.get(f, (GREY, FOLD_PAIRS[j % len(FOLD_PAIRS)][1])) for j, f in enumerate(chosen)]
    return [custom.get(f, FOLD_PAIRS[j]) for j, f in enumerate(chosen)]


class MultiRun:
    def __init__(self, runs: list[GPRun], folds: list[int], pairs: Optional[list] = None):
        if not runs:
            raise ValueError("No runs to combine.")
        self.runs, self.folds = list(runs), list(folds)
        self.pairs = [tuple(p) for p in (pairs or fold_pairs(self.folds, self.folds + [-1]))]  # colours per fold
        self._where: list[tuple[int, int]] = [(i, r) for i, run in enumerate(self.runs) for r in range(run.n_restarts)]
        self.selected = None  # no single selected restart; see selected_set
        self.selected_set = {k for k, (i, r) in enumerate(self._where) if r == self.runs[i].selected}
        labels = [tuple(run.hyper_labels) for run in self.runs]
        self._same_hypers = all(lbl == labels[0] for lbl in labels)
        self.manifest = {**self.runs[0].manifest, "folds": self.folds}
        self._restarts = [{**r, "fold": self.folds[i]} for i, run in enumerate(self.runs) for r in run.restarts]
        self.path = self.runs[0].path

    @property
    def environment(self):
        """The first shown fold's run environment (the folds of one run share computer and software)."""
        return self.runs[0].environment

    # ---- GPRun interface ---------------------------------------------------
    @property
    def n_restarts(self) -> int:
        return len(self._where)

    @property
    def hypers(self) -> list[dict]:
        return self.runs[0].hypers if self._same_hypers else []

    @property
    def hyper_labels(self) -> list[str]:
        return [h["label"] for h in self.hypers]

    @property
    def restarts(self) -> list[dict]:
        return self._restarts

    def fold_of(self, k: int) -> int:
        return self.folds[self._where[k][0]]

    def highlight_color(self, k: int) -> str:
        """The chosen restart's colour of restart ``k``'s fold."""
        return self.pairs[self._where[k][0] % len(self.pairs)][1]

    def main_color(self, k: int) -> str:
        """The other restarts' colour of restart ``k``'s fold."""
        return self.pairs[self._where[k][0] % len(self.pairs)][0]

    @property
    def distinct_folds(self) -> bool:
        """True when the folds are told apart by colour (a legend is worth showing)."""
        return len(set(self.pairs)) > 1

    def best_loss(self, k: int) -> float:
        run = self.runs[self._where[k][0]]
        losses = [r.get("loss") for r in run.restarts if r.get("loss") is not None]
        return float(min(losses)) if losses else 0.0

    def trace(self, k: int):
        i, r = self._where[k]
        return self.runs[i].trace(r)

    def test_curve(self, k: int, metric: str = "rrmse"):
        i, r = self._where[k]
        return self.runs[i].test_curve(r, metric)

    def kflow_curve(self, k: int):
        i, r = self._where[k]
        return self.runs[i].kflow_curve(r)

    def __contains__(self, name: str) -> bool:
        if name in ("theta_init", "theta_final"):
            return self._same_hypers and all(name in run for run in self.runs)
        if name.startswith("test_curve_") or name.startswith("kflow_curve_"):
            return all(name in run for run in self.runs)
        return False  # per-model arrays (predictions, grids): pick a single fold

    def __getitem__(self, name: str) -> np.ndarray:
        if name in ("theta_init", "theta_final") and name in self:
            return np.concatenate([np.asarray(run[name], dtype=float) for run in self.runs], axis=0)
        raise KeyError(name)

    def get(self, name: str, default=None):
        return self[name] if name in self else default

    @property
    def test_metrics(self) -> dict:
        return {}

    # ---- across folds --------------------------------------------------------
    def summary_rows(self, aggs: Optional[dict] = None) -> list[tuple[str, str]]:
        """Summary boxes: the folds shown, each asked mean / median (± std) of each metric, the total train time."""
        from .metrics import summary_boxes

        rows = [("Folds shown", ", ".join(str(f) for f in self.folds))]
        rows += summary_boxes(self.runs, aggs)
        times = [run.train_time_s for run in self.runs if run.train_time_s]
        if times:
            rows.append(("Train time (all folds shown)", f"{sum(times):.1f} s"))
        return rows

    def __repr__(self) -> str:
        return f"MultiRun(folds {self.folds}: {self.n_restarts} restarts)"


def combine(paths, folds: list[int], pairs: Optional[list] = None) -> "GPRun | MultiRun":
    """One fold: its GPRun. Several: a MultiRun (``pairs``: each fold's main / highlight colours)."""
    runs = [GPRun(p) for p in paths]
    return runs[0] if len(runs) == 1 else MultiRun(runs, folds, pairs)


def shown_folds(choice: list[int], fold_runs, run_path) -> list[int]:
    """The folds ticked in the Training view's fold table, made to agree with the run file on show.

    The ticks belong to the page while the fold files and the run on show come back with the session, so
    after a restart (or a reload) the table used to show fold 1 with no box ticked: ticking fold 2 then
    replaced fold 1 instead of adding to it, and "show folds 1 and 2" showed fold 2 alone. When the run on
    show is one of the folds and the ticks do not include it, the ticks become that fold.
    """
    from pathlib import Path

    from .runfile import fold_of

    if run_path is None:
        return list(choice)
    shown = Path(run_path)
    paths = [Path(p) for p in fold_runs]
    if not any(p == shown for p in paths):
        return list(choice)
    k = fold_of(shown)
    if k is None or k in choice:
        return list(choice)
    return [k]
