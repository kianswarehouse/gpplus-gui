"""Watch training while it runs: restarts write their history in batches, the GUI reads it.

Writer (in each trainer worker, see ``recording.TraceRecorder``): when the environment
variable ``GPPLUS_GUI_LIVE`` names a folder, each restart appends JSON lines to
``r<run_index>.jsonl`` there: one header line, then ``[iteration, loss, [theta...]]`` rows,
then ``{"done": ...}``. Rows are buffered and written at most every ``FLUSH_S`` seconds,
so the cost per iteration is one ``perf_counter`` call. The time spent writing is
counted as recording time, never as training time.

Test scores (deployment mode off): ``recording.live_test_scores`` in the script's main process
scores the newest hyperparameters of each restart on the test rows and appends
``[iteration, rrmse, nis]`` rows to ``s<run_index>.jsonl`` beside the restart's file.

Reader (the GUI): ``LiveRun`` reads only the new bytes of each file on every poll and
behaves enough like ``runfile.GPRun`` for ``trainviz.loss_chart``,
``trainviz.trajectory_chart`` and ``trainviz.test_curve_chart`` to draw it.

Numpy and the standard library only.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np

ENV = "GPPLUS_GUI_LIVE"
FLUSH_S = 0.5  # how often a restart writes its new rows
MAX_POINTS = 400  # per restart in the live charts (the .gprun keeps everything)
PREFIX = "gpplus_live_"  # live folders are temp folders with this prefix
STALE_S = 24 * 3600  # live folders older than this are left over from a closed or crashed app


def _num(v: float) -> str:
    """A float as short JSON text: 6 significant digits is plenty for a chart."""
    v = float(v)
    return format(v, ".6g") if math.isfinite(v) else "null"


def new_live_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix=PREFIX))


def remove_stale(max_age_s: float = STALE_S, prefixes=(PREFIX,)) -> int:
    """Delete temp folders with these prefixes that nothing has written to for ``max_age_s``.

    Returns the bytes freed. Folders of a run that is still going are written every half
    second, so only folders of closed or crashed apps are old enough to go.
    """
    freed, now = 0, time.time()
    root = Path(tempfile.gettempdir())
    for prefix in prefixes:
        for d in root.glob(prefix + "*"):
            try:
                if not d.is_dir():
                    continue
                files = [f for f in d.rglob("*") if f.is_file()]
                newest = max([f.stat().st_mtime for f in files] + [d.stat().st_mtime])
                if now - newest < max_age_s:
                    continue
                size = sum(f.stat().st_size for f in files)
                shutil.rmtree(d)
                freed += size
            except OSError:
                continue
    return freed


def live_dir() -> Optional[Path]:
    d = os.environ.get(ENV)
    return Path(d) if d else None


class LiveWriter:
    """Buffered writer for one restart. Every method returns quickly; ``flush`` does the I/O."""

    def __init__(self, folder: Path, run_index: int, header: dict):
        self.path = Path(folder) / f"r{int(run_index):03d}.jsonl"
        self.rows: list = []
        self.last = time.perf_counter()
        self._write([json.dumps({"run_index": int(run_index), **header})])

    def _write(self, lines: list[str]) -> None:
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError:
            pass  # watching is optional: never break training over it

    def add(self, it: int, loss: float, theta) -> None:
        self.rows.append(f"[{int(it)},{_num(loss)},[{','.join(_num(v) for v in theta)}]]")
        if time.perf_counter() - self.last >= FLUSH_S:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self._write(self.rows)
            self.rows = []
        self.last = time.perf_counter()

    def close(self, **info) -> None:
        self.flush()
        self._write([json.dumps({"done": True, **info})])


class _Restart:
    def __init__(self):
        self.header: dict = {}
        self.iters: list[int] = []
        self.losses: list[float] = []
        self.thetas: list[list[float]] = []
        self.done: Optional[dict] = None
        self.offset = 0
        self.partial = ""
        # test scores of this restart (from s<run_index>.jsonl)
        self.test_fold = None
        self.test_iters: list[int] = []
        self.test_rrmse: list[Optional[float]] = []
        self.test_nis: list[Optional[float]] = []
        self.test_offset = 0
        self.test_partial = ""
        self.kf_iters: list[int] = []  # kernel flow rho (4th column of the score rows), training data only
        self.kf_rho: list[Optional[float]] = []


class LiveRun:
    """What the restarts have written so far, read incrementally from the live folder."""

    test_curve_note = "scored live on the test rows"  # subtitle of the test vs iteration charts

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._r: dict[str, _Restart] = {}
        self._order_all: list[str] = []

    @property
    def _order(self) -> list[str]:
        """Restarts of the fold training now (files of restarts not yet in it are left out)."""
        fold = self.fold
        if fold is None:
            return self._order_all
        return [n for n in self._order_all if self._r[n].header.get("fold") == fold]

    def poll(self) -> bool:
        """Read new rows. Returns True if anything changed."""
        changed = False
        if not self.folder.exists():
            return False
        for p in sorted(self.folder.glob("r*.jsonl")):
            st = self._r.get(p.name)
            if st is None:
                st = self._r[p.name] = _Restart()
                self._order_all.append(p.name)
            changed |= self._poll_scores(p, st)
            try:
                with open(p, "r", encoding="utf-8") as f:
                    f.seek(st.offset)
                    chunk = f.read()
                    st.offset = f.tell()
            except OSError:
                continue
            if not chunk:
                continue
            text = st.partial + chunk
            lines = text.split("\n")
            st.partial = lines.pop()  # a line still being written
            for line in lines:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, list):
                    st.iters.append(obj[0])
                    st.losses.append(obj[1])
                    st.thetas.append(obj[2])
                elif obj.get("done"):
                    st.done = obj
                else:  # a header: a new restart, or the same restart index again in the next fold
                    if st.iters or st.done:
                        st.iters, st.losses, st.thetas, st.done = [], [], [], None
                    st.header = obj
                changed = True
        return changed

    def _poll_scores(self, p: Path, st: _Restart) -> bool:
        """New rows of this restart's test score file, if the script writes one."""
        q = p.with_name("s" + p.name[1:])
        try:
            with open(q, "r", encoding="utf-8") as f:
                f.seek(st.test_offset)
                chunk = f.read()
                st.test_offset = f.tell()
        except OSError:
            return False
        if not chunk:
            return False
        lines = (st.test_partial + chunk).split("\n")
        st.test_partial = lines.pop()
        for line in lines:
            try:
                obj = json.loads(line) if line.strip() else None
            except ValueError:
                continue
            if isinstance(obj, list):
                if obj[1] is not None or obj[2] is not None:
                    st.test_iters.append(int(obj[0]))
                    st.test_rrmse.append(obj[1])
                    st.test_nis.append(obj[2])
                if len(obj) > 3 and obj[3] is not None:
                    st.kf_iters.append(int(obj[0]))
                    st.kf_rho.append(obj[3])
            elif isinstance(obj, dict):  # header: scores of a new fold
                st.test_fold, st.test_iters, st.test_rrmse, st.test_nis = obj.get("fold"), [], [], []
                st.kf_iters, st.kf_rho = [], []
        return True

    # ---- which fold is training ------------------------------------------------
    @property
    def fold(self) -> Optional[int]:
        folds = [self._r[n].header.get("fold") for n in self._names_all() if self._r[n].header.get("fold") is not None]
        return max(folds) if folds else None

    @property
    def n_folds(self) -> Optional[int]:
        return next((self._r[n].header.get("n_folds") for n in self._names_all()
                     if self._r[n].header.get("n_folds")), None)

    def _names_all(self) -> list[str]:
        return self._order_all

    # ---- the GPRun interface the charts use ----------------------------------
    @property
    def n_restarts(self) -> int:
        return len(self._order)

    @property
    def hyper_labels(self) -> list[str]:
        for name in self._order:
            if self._r[name].header.get("labels"):
                return self._r[name].header["labels"]
        return []

    @property
    def hypers(self) -> list[dict]:
        return [{"label": lbl} for lbl in self.hyper_labels]

    @property
    def restarts(self) -> list[dict]:
        out = []
        for name in self._order:
            st = self._r[name]
            loss = st.done.get("loss") if st.done else (st.losses[-1] if st.losses else None)
            out.append({"restart": st.header.get("run_index"), "loss": loss, "error": None,
                        "done": st.done is not None, "n_iter": st.iters[-1] if st.iters else 0})
        return out

    @property
    def selected(self) -> Optional[int]:
        """The restart with the lowest loss so far (the one that would be picked now)."""
        losses = [(r["loss"], i) for i, r in enumerate(self.restarts) if r["loss"] is not None
                  and np.isfinite(r["loss"])]
        return min(losses)[1] if losses else None

    def trace(self, restart: int):
        st = self._r[self._order[restart]]
        n = min(len(st.iters), len(st.losses), len(st.thetas))
        it, loss = np.asarray(st.iters[:n]), np.asarray(st.losses[:n], dtype=float)
        theta = np.asarray(st.thetas[:n], dtype=float).reshape(n, -1) if n else np.zeros((0, len(self.hyper_labels)))
        if n > MAX_POINTS:  # thin evenly, keep the last point
            keep = np.unique(np.r_[np.linspace(0, n - 1, MAX_POINTS).astype(int), n - 1])
            it, loss, theta = it[keep], loss[keep], theta[keep]
        return it, loss, theta

    def test_curve(self, restart: int, metric: str = "rrmse"):
        """(iterations, values) of a test metric scored so far along one restart's path, in iteration order."""
        st = self._r[self._order[restart]]
        if not st.test_iters or st.test_fold != st.header.get("fold"):
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        vals = st.test_rrmse if metric == "rrmse" else st.test_nis
        n = min(len(st.test_iters), len(vals))
        it = np.asarray(st.test_iters[:n], dtype=np.int64)
        v = np.asarray([np.nan if x is None else x for x in vals[:n]], dtype=float)
        order = np.argsort(it, kind="stable")
        return it[order], v[order]

    def kflow_curve(self, restart: int):
        """(iterations, ρ) of the kernel flow metric computed so far along one restart's path."""
        st = self._r[self._order[restart]]
        if not st.kf_iters or st.test_fold != st.header.get("fold"):
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        n = min(len(st.kf_iters), len(st.kf_rho))
        it = np.asarray(st.kf_iters[:n], dtype=np.int64)
        v = np.asarray(st.kf_rho[:n], dtype=float)
        order = np.argsort(it, kind="stable")
        return it[order], v[order]

    def __contains__(self, name: str) -> bool:
        if name == "theta_init":
            return True
        if name == "test_curve_offsets":  # any test scores yet (the charts check this)
            return any(len(self.test_curve(r)[0]) for r in range(self.n_restarts))
        if name == "kflow_curve_offsets":
            return any(len(self.kflow_curve(r)[0]) for r in range(self.n_restarts))
        return False

    def __getitem__(self, name: str):
        if name != "theta_init":
            raise KeyError(name)
        P = len(self.hyper_labels)
        rows = []
        for n in self._order:
            v = self._r[n].header.get("theta_init")
            rows.append(v if v is not None and len(v) == P else [np.nan] * P)
        return np.asarray(rows, dtype=float).reshape(len(rows), P)

    def status(self) -> str:
        rs = self.restarts
        if not rs:
            return "waiting for the first restart..."
        total = next((self._r[n].header.get("num_inits") for n in self._order if self._r[n].header.get("num_inits")),
                     None)
        done = sum(r["done"] for r in rs)
        running = [r for r in rs if not r["done"]]
        best = min((r["loss"] for r in rs if r["loss"] is not None), default=None)
        parts = [f"{done} of {total or len(rs)} restarts done"]
        if self.fold is not None:
            parts.insert(0, f"Fold {self.fold}" + (f" of {self.n_folds}" if self.n_folds else ""))
        if running:
            parts.append("running: " + ", ".join(f"#{r['restart']} at iteration {r['n_iter']}" for r in running[:6]))
        if best is not None:
            parts.append(f"best loss so far {best:.4g}")
        return "  ·  ".join(parts)
