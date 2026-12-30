"""One-line summaries of the experiment, for the bar above the builder.

The bar shows at a glance what is set up (data, kernel, trainer), whether it can run, and how the
last runs scored, so you can change one thing, run again and compare without going through every step.
Plain functions of the spec and the state, kept apart from the page so they are easy to test.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from .kernel_expr import LEAF_KINDS, OP_SYMBOL
from .spec import DEVICES, MEANS, OBJECTIVE_SHORT, OPTIMIZERS, ModelSpec

MAX_RECENT = 12  # runs kept in the Runs menu


def kernel_text(spec: ModelSpec) -> str:
    """The kernel on the continuous inputs as short text, e.g. 'σ² × RBF' or 'σ² × RBF + σ² × Periodic'."""
    try:
        tokens = spec.kernel.tokens()
    except Exception:  # noqa: BLE001  (a half-built composer expression)
        return "?"
    out = []
    for t in tokens:
        kind = t.get("t")
        if kind == "k":
            info = LEAF_KINDS.get(t.get("kind"), {})
            out.append(info.get("short", str(t.get("kind"))))
        elif kind == "op":
            out.append(OP_SYMBOL.get(t.get("v"), str(t.get("v"))))
        elif kind == "s":
            out.append("σ²")
        else:
            out.append(str(kind))
    text = " ".join(out).replace("( ", "(").replace(" )", ")")
    if spec.uses_mvmf:
        text = f"MVMF[{text}]" if text else "MVMF"
    return text or "-"


def data_text(spec: ModelSpec, n_rows: Optional[int], source: str = "") -> str:
    """'260 rows · 1 input → y · 3 folds' (or a hint when nothing is loaded)."""
    if n_rows is None:
        return "No data yet"
    n_in = len(spec.continuous) + len(spec.categorical) + len(spec.sources)
    parts = [f"{n_rows:,} rows", f"{n_in} input{'s' if n_in != 1 else ''} → {', '.join(spec.outputs) or '?'}"]
    pp = spec.preprocess
    if pp.n_folds:
        parts.append(f"{pp.n_folds} folds" if pp.run_all_folds else f"fold {pp.train_fold} of {pp.n_folds}")
    elif spec.split_column is None:
        parts.append(f"{pp.test_fraction:.0%} test")
    if source:
        parts.insert(0, source)
    return " · ".join(parts)


def model_text(spec: ModelSpec) -> str:
    """'σ² × RBF · constant mean' (kernel plus the mean when it is not GP+'s default)."""
    text = kernel_text(spec)
    if spec.is_multi_output:
        text = f"B ⊗ ({text}) · {len(spec.outputs)} outputs, rank {int(spec.kernel.task_rank)}"
    if spec.kernel.mean != "constant":
        text += f" · {MEANS.get(spec.kernel.mean, spec.kernel.mean).lower()} mean"
    return text


def trainer_text(spec: ModelSpec) -> str:
    """'L-BFGS · 16 restarts · CPU parallel'."""
    t = spec.train
    opt = OPTIMIZERS.get(t.optimizer, t.optimizer).split(" (")[0]
    parts = [opt, OBJECTIVE_SHORT.get(t.objective, t.objective), f"{t.num_inits} restart{'s' if t.num_inits != 1 else ''}"]
    where = DEVICES.get(t.device, t.device).split(" (")[0]
    parts.append(where + (" parallel" if t.parallel and t.num_inits > 1 else ""))
    if t.dtype != "float64":
        parts.append(t.dtype)
    return " · ".join(parts)


def run_record(run, spec: Optional[ModelSpec], started: Optional[float] = None) -> dict:
    """What the Runs menu keeps of one finished run: when, what was set up, and its test scores.

    ``run`` is a GPRun, a MultiRun or a list of GPRuns (several folds: the scores are the folds' means).
    ``spec`` describes the model when the run file holds none (None: an edited script, described as such)."""
    runs = list(run) if isinstance(run, (list, tuple)) else list(getattr(run, "runs", [run]))
    saved = getattr(runs[0], "spec", None) if runs else None
    if isinstance(saved, dict):  # the GUI stores the exact spec in each run file it made: trust that first
        try:
            spec = ModelSpec.from_dict(saved)
        except Exception:  # noqa: BLE001
            pass
    paths = [r.path for r in runs]
    rr, ni = [], []
    for r in runs:
        m = r.test_metrics
        if m.get("rrmse") is not None:
            rr.append(float(m["rrmse"]))
        if m.get("nis") is not None:
            ni.append(float(m["nis"]))
    first = Path(paths[0])
    return {
        "time": time.strftime("%H:%M:%S", time.localtime(started or time.time())),
        "path": str(paths[0]),
        "mtime": first.stat().st_mtime if first.exists() else None,  # tells a later run with the same name apart
        "paths": [str(p) for p in paths],
        "folds": len(paths),
        "model": model_text(spec) if spec is not None else "",
        "trainer": trainer_text(spec) if spec is not None else "",
        "rrmse": sum(rr) / len(rr) if rr else None,
        "nis": sum(ni) / len(ni) if ni else None,
    }


def add_record(records: list[dict], rec: dict) -> list[dict]:
    """Newest first, at most MAX_RECENT. Running again under the same model name writes the same run file,
    so a new entry is kept beside the old one (its scores stay comparable) unless it is the very same file."""
    same = (rec.get("path"), rec.get("mtime"))
    rest = [r for r in records if (r.get("path"), r.get("mtime")) != same]
    return [rec, *rest][:MAX_RECENT]


def overwritten(rec: dict) -> bool:
    """True when a later run with the same model name replaced this run's file."""
    p = Path(rec.get("path", ""))
    return rec.get("mtime") is not None and p.exists() and abs(p.stat().st_mtime - rec["mtime"]) > 1e-3


def change(cur: Optional[float], prev: Optional[float]) -> Optional[float]:
    """Relative change of a score (negative = better for RRMSE / NIS), None when unknown."""
    if cur is None or prev is None or prev == 0:
        return None
    return (cur - prev) / abs(prev)


def change_text(cur: Optional[float], prev: Optional[float]) -> str:
    """'▼ 12%' (better), '▲ 3%' (worse) or '' when it cannot be compared."""
    c = change(cur, prev)
    if c is None:
        return ""
    if abs(c) < 0.005:
        return "= same"
    return f"{'▼' if c < 0 else '▲'} {abs(c):.0%}"


def existing(records: list[dict]) -> list[dict]:
    """Records whose run file is still on disk (temp runs may have been discarded). An overwritten file still
    counts: the entry's scores are its own, only opening it shows the later run."""
    return [r for r in records if Path(r.get("path", "")).exists()]
