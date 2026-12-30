"""The ``.gprun`` file: one trained GP model plus the history of how it was trained.

A ``.gprun`` file is a plain zip archive. It holds:

* ``manifest.json``: small and readable. It has the format version, the hyperparameter
  names (written once, not on every record), one summary row per restart, the selected
  restart, the test metrics and the settings the model was built with.
* ``manifest["environment"]``: when the run happened, with which software (Python, torch, gpytorch,
  GP+ with its git branch and commit, ...) on which computer (CPU, cores, RAM, GPU), the threads and
  workers it used and a fingerprint of the data file (``gpplus_gui.runenv``; ``GPRun.environment``).
* ``script.py``: the script that made the run (``GPRun.script_text()``), when it was saved from one.
* ``<name>.npy`` members: the numbers, as arrays with one column per hyperparameter.
  Trajectories of all restarts are stacked into one matrix; ``trace_offsets[r]`` to
  ``trace_offsets[r + 1]`` are the rows of restart ``r``.

Only numpy and the standard library are needed to read it, so the file can be analysed
anywhere, without GPplus or the GUI::

    from gpplus_gui.runfile import load_run
    run = load_run("my_gp.gprun")
    run.restarts                          # one dict per restart: loss, iterations, test RRMSE, ...
    it, loss, theta = run.trace(run.selected)   # trajectory of the chosen restart
    run["theta_final"]                    # restarts x hyperparameters

Arrays (R restarts, P hyperparameters, T recorded iterations of all restarts, n test rows):

==================== ============ ===========================================================
name                 shape, type  meaning
==================== ============ ===========================================================
theta_init           (R, P) f8    hyperparameters at the start of each restart
theta_final          (R, P) f8    hyperparameters at the end (the restart's best state)
trace_offsets        (R+1,) i4    row ranges of each restart inside the trace arrays
trace_iter           (T,) i4      optimizer iteration (L-BFGS) or epoch (Adam)
trace_loss           (T,) f4      training loss (negative log marginal likelihood per point)
trace_theta          (T, P) f4    hyperparameters at each recorded iteration
test_mean            (1, n) f4    predictive mean of the selected model on the test rows, scaled y
test_std             (1, n) f4    predictive std (with noise) on the test rows, scaled y units
test_mean_original   (1, n) f4    predictive mean in original y units
y_test, y_test_scaled (n,) f4     test targets in original and scaled units
y_train_original     (n_tr,) f8   training targets in original units
grid_x, grid_mean,   (300,)       1D models only: the fitted mean and 95% band on a grid of
grid_lower/upper                  (scaled) x, in original y units
X_train (f8), X_test (f4)  (., d)  model inputs after preprocessing (optional; X_test for 1D only)
y_train              (n_tr,) f8   training targets, scaled (optional)
train_idx, test_idx  (.,) i4      row numbers in the data file after dropping missing values
state/<key>          any f8       state_dict of the selected model
==================== ============ ===========================================================

The test prediction arrays hold one row, the selected restart's (``run.prediction(name)``).
Every restart's test scores are in the restart table. Files saved with
``keep_restart_predictions=True``, and all version 1 files, have one row per restart
instead (``manifest["test"]["prediction_rows"] == "all"``); restarts that failed are rows of NaN.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np

FORMAT = "gpplus-run"
FORMAT_VERSION = 2  # 2: test predictions of the selected restart only; X_test only for 1D models
SUFFIX = ".gprun"

PathLike = Union[str, Path]


def _clean(obj: Any) -> Any:
    """Make numbers JSON-safe: numpy scalars to Python, NaN / inf to None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def save_run(path: PathLike, manifest: dict, arrays: dict[str, np.ndarray],
             texts: Optional[dict[str, str]] = None) -> Path:
    """Write a run file. ``manifest`` must be JSON-able; ``arrays`` maps names to arrays; ``texts`` adds
    plain text members (``script.py``: the script that made the run)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(manifest, format=FORMAT, version=FORMAT_VERSION, arrays=sorted(arrays))
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("manifest.json", json.dumps(_clean(manifest), separators=(",", ":")))
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.save(buf, np.asarray(arr), allow_pickle=False)
            z.writestr(f"{name}.npy", buf.getvalue())
        for name, text in (texts or {}).items():
            z.writestr(name, text)
    tmp.replace(path)
    return path


def add_json(path: PathLike, member: str, data: dict) -> None:
    """Add (or replace) a small JSON member, e.g. the GUI spec after a script run."""
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        items = {n: z.read(n) for n in z.namelist() if n != member}
    items[member] = json.dumps(_clean(data), separators=(",", ":")).encode()
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for n, b in items.items():
            z.writestr(n, b)
    tmp.replace(path)


def add_arrays(path: PathLike, arrays: dict[str, np.ndarray], manifest_update: Optional[dict] = None) -> None:
    """Add (or replace) array members and merge ``manifest_update`` into the manifest (one rewrite of the zip)."""
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        names = {f"{k}.npy" for k in arrays}
        items = {n: z.read(n) for n in z.namelist() if n not in names}
    man = json.loads(items["manifest.json"])
    for k, v in (manifest_update or {}).items():
        if isinstance(v, dict) and isinstance(man.get(k), dict):
            man[k] = {**man[k], **v}
        else:
            man[k] = v
    for k, a in arrays.items():
        buf = io.BytesIO()
        np.save(buf, np.asarray(a), allow_pickle=False)
        items[f"{k}.npy"] = buf.getvalue()
    man["arrays"] = sorted({*man.get("arrays", []), *arrays})
    items["manifest.json"] = json.dumps(_clean(man), separators=(",", ":")).encode()
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for n, b in items.items():
            z.writestr(n, b)
    tmp.replace(path)


# Arrays a multi-output run keeps with one column per output (last axis); OutputView slices them.
MO_ARRAYS = ("y_test", "y_test_scaled", "test_mean", "test_std", "test_mean_original", "y_train", "y_train_original")


class GPRun:
    """A loaded ``.gprun`` file. Arrays are read from the zip the first time you ask for them."""

    def __init__(self, path: PathLike):
        self.path = Path(path)
        with zipfile.ZipFile(self.path) as z:
            self.manifest: dict = json.loads(z.read("manifest.json"))
            self._members = set(z.namelist())
            self.spec: Optional[dict] = json.loads(z.read("spec.json")) if "spec.json" in self._members else None
        if self.manifest.get("format") != FORMAT:
            raise ValueError(f"{self.path} is not a GP+ run file.")
        if int(self.manifest.get("version", 0)) > FORMAT_VERSION:
            raise ValueError(f"{self.path} is format version {self.manifest['version']}; "
                             f"this code reads up to {FORMAT_VERSION}.")
        self._cache: dict[str, np.ndarray] = {}

    # ---- provenance --------------------------------------------------------
    @property
    def environment(self) -> Optional[dict]:
        """When the run happened, with which software, on which computer (``gpplus_gui.runenv``).

        Run files saved before the record existed have only a few of these: they come back as a short
        record built from ``created`` and the versions in the manifest, marked ``"partial": True``."""
        env = self.manifest.get("environment")
        if env:
            return env
        m = self.manifest
        if not any(m.get(k) for k in ("created", "gpplus_version", "torch_version")):
            return None
        return {"partial": True, "started": m.get("created"),
                "software": {"gpplus": m.get("gpplus_version"), "gpplus_gui": m.get("gui_version"),
                             "torch": m.get("torch_version")}}

    # ---- what training and recording cost ------------------------------------
    @property
    def train_time_s(self) -> Optional[float]:
        """Wall clock of the training without the recording (``timing.train_s``); files saved before that was
        measured give the wall clock with it (``train_time_s`` in the manifest)."""
        t = (self.manifest.get("timing") or {}).get("train_s")
        return t if t is not None else self.manifest.get("train_time_s")

    @property
    def log_info(self) -> dict:
        """Recording costs: ``train_s``, ``train_wall_s``, ``record_wall_s`` (recording inside training, wall),
        ``record_s`` (the same, summed over restarts), ``save_s`` (after-training scoring and saving),
        ``log_s`` (``record_wall_s + save_s``), ``test_curve_s`` and ``kflow_s`` (the parts of ``save_s`` spent on the
        test-score and kernel-flow curves), ``n_logged``, ``record_every`` and ``gprun_bytes``.
        Values a file does not have are None."""
        tm = self.manifest.get("timing") or {}
        lg = {}
        if "logging.json" in self._members:
            with zipfile.ZipFile(self.path) as z:
                lg = json.loads(z.read("logging.json"))
        n_logged = tm.get("n_logged")
        if n_logged is None and "trace_offsets" in self._members_npy():
            n_logged = int(self["trace_offsets"][-1])
        rec_wall, save = tm.get("record_wall_s"), lg.get("save_s")
        return {"train_s": tm.get("train_s"), "train_wall_s": tm.get("train_wall_s", self.manifest.get("train_time_s")),
                "record_wall_s": rec_wall, "record_s": tm.get("record_s"), "save_s": save,
                "test_curve_s": lg.get("test_curve_s"), "kflow_s": lg.get("kflow_s"),
                "log_s": (rec_wall or 0.0) + save if save is not None else None,
                "n_logged": n_logged, "record_every": (self.manifest.get("trainer") or {}).get("record_every"),
                "gprun_bytes": self.path.stat().st_size}

    def _members_npy(self) -> set:
        return {n[:-4] for n in self._members if n.endswith(".npy")}

    def script_text(self) -> Optional[str]:
        """The script that made this run, when the run file keeps it."""
        if "script.py" not in self._members:
            return None
        with zipfile.ZipFile(self.path) as z:
            return z.read("script.py").decode("utf-8")

    # ---- arrays ------------------------------------------------------------
    def __contains__(self, name: str) -> bool:
        return f"{name}.npy" in self._members

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._cache:
            if name not in self:
                raise KeyError(name)
            with zipfile.ZipFile(self.path) as z:
                self._cache[name] = np.load(io.BytesIO(z.read(f"{name}.npy")), allow_pickle=False)
        return self._cache[name]

    def load_all(self) -> "GPRun":
        """Read every array into memory, so the file can be moved or deleted."""
        for name in self.array_names:
            self[name]
        return self

    def get(self, name: str, default=None):
        return self[name] if name in self else default

    @property
    def array_names(self) -> list[str]:
        return sorted(n[:-4] for n in self._members if n.endswith(".npy"))

    # ---- convenience -------------------------------------------------------
    @property
    def name(self) -> str:
        return self.manifest.get("name") or self.path.stem

    @property
    def hypers(self) -> list[dict]:
        """One dict per column of the theta arrays: name, param, index, label."""
        return self.manifest["hypers"]

    @property
    def hyper_labels(self) -> list[str]:
        return [h["label"] for h in self.hypers]

    @property
    def restarts(self) -> list[dict]:
        return self.manifest["restarts"]

    @property
    def selected(self) -> Optional[int]:
        return self.manifest.get("selected")

    @property
    def outputs(self) -> list[str]:
        """The output names of a multi-output run ([] for an ordinary one)."""
        return list(self.manifest.get("outputs") or [])

    @property
    def is_multi_output(self) -> bool:
        return len(self.outputs) > 1

    def output_view(self, j: int) -> "OutputView":
        return OutputView(self, j)

    @property
    def test_metrics(self) -> dict:
        """Test metrics of the selected model."""
        return self.manifest.get("test", {}).get("metrics", {})

    @property
    def n_restarts(self) -> int:
        return len(self.restarts)

    def trace(self, restart: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(iterations, loss, theta) of one restart."""
        off = self["trace_offsets"]
        a, b = int(off[restart]), int(off[restart + 1])
        return self["trace_iter"][a:b], self["trace_loss"][a:b], self["trace_theta"][a:b]

    def test_curve(self, restart: int, metric: str = "rrmse"):
        """(iterations, values) of a test metric ("rrmse" or "nis") along one restart's path.

        Scored after training from the recorded hyperparameters; empty if the run has no curves
        (deployment mode, or an older file). Iteration 0 is the starting point.
        """
        if "test_curve_offsets" not in self:
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        off = self["test_curve_offsets"]
        a, b = int(off[restart]), int(off[restart + 1])
        return self["test_curve_iter"][a:b], self[f"test_curve_{metric}"][a:b]

    def kflow_curve(self, restart: int):
        """(iterations, ρ) of the kernel flow metric along one restart's path (training data only);
        empty for runs saved without it."""
        if "kflow_curve_offsets" not in self:
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        off = self["kflow_curve_offsets"]
        a, b = int(off[restart]), int(off[restart + 1])
        return self["kflow_curve_iter"][a:b], self["kflow_curve_rho"][a:b]

    def prediction(self, name: str = "test_mean") -> np.ndarray:
        """The selected model's row of a test prediction array (test_mean, test_std, test_mean_original)."""
        arr = self[name]
        test = self.manifest.get("test", {})
        rows = test.get("prediction_rows") or ("all" if test.get("per_restart") else "selected")  # version 1
        k = self.selected if rows == "all" and arr.shape[0] > 1 else 0
        return arr[k]

    def state_dict(self) -> dict[str, np.ndarray]:
        """The selected model's state_dict as numpy arrays (wrap with torch.as_tensor to load)."""
        return {n[len("state/"):]: self[n] for n in self.array_names if n.startswith("state/")}

    def restart_table(self):
        """The restart summary as a pandas DataFrame (needs pandas)."""
        import pandas as pd

        return pd.DataFrame(self.restarts).set_index("restart")

    def summary(self) -> dict:
        """One flat row for comparing many runs (see ``summarize_runs``)."""
        row = {"file": self.path.name, "name": self.name, "n_restarts": self.n_restarts,
               "selected": self.selected, "n_hypers": len(self.hypers)}
        sel = self.restarts[self.selected] if self.selected is not None else {}
        row.update({"loss": sel.get("loss"), "n_iter": sel.get("n_iter")})
        m = self.test_metrics
        row.update({"test_rrmse": m.get("rrmse"), "test_nis": m.get("nis")})
        row.update({f"test_{k}": v for k, v in m.items() if k not in ("rrmse", "nis")})
        losses = [r["loss"] for r in self.restarts if r.get("loss") is not None]
        row["n_failed"] = sum(1 for r in self.restarts if r.get("error"))
        row["loss_spread"] = (max(losses) - min(losses)) if losses else None
        row["train_time_s"] = self.train_time_s  # recording taken out when the file measured it
        row["restart_time_s"] = self.mean_restart_time_s
        log = self.log_info
        row.update({"train_wall_s": log["train_wall_s"], "log_s": log["log_s"], "save_s": log["save_s"],
                    "n_logged": log["n_logged"], "gprun_bytes": log["gprun_bytes"]})
        return row

    @property
    def mean_restart_time_s(self) -> Optional[float]:
        """Average wall time of one restart (its own clock, so restarts run in parallel are not undercounted),
        without its recording time when the file measured it."""
        ts = [float(r["wall_s"]) - float(r.get("record_s") or 0.0) for r in self.restarts if r.get("wall_s") is not None]
        return sum(ts) / len(ts) if ts else None

    def __repr__(self) -> str:
        m = self.test_metrics
        extra = f", test RRMSE {m['rrmse']:.4g}" if m.get("rrmse") is not None else ""
        extra += f", NIS {m['nis']:.4g}" if m.get("nis") is not None else ""
        return (f"GPRun({self.path.name!r}: {self.n_restarts} restarts, {len(self.hypers)} hyperparameters, "
                f"selected #{self.selected}{extra})")


class OutputView(GPRun):
    """One output of a multi-output run, seen as an ordinary run: every chart, summary box, metric and table of
    the Training view works on it unchanged. It shares the run's loaded arrays (no second read of the file)."""

    def __init__(self, run: GPRun, j: int):  # noqa: super().__init__ would read the file again
        self.__dict__.update(run.__dict__)
        self._parent, self.output_index = run, int(j)
        self.output_name = run.outputs[self.output_index]

    def __getitem__(self, name):
        a = self._parent[name]
        if name in MO_ARRAYS and getattr(a, "ndim", 0) >= 2 and a.shape[-1] == len(self._parent.outputs):
            return a[..., self.output_index]
        return a

    def prediction(self, name: str = "test_mean") -> np.ndarray:
        arr = self[name]
        return arr[0] if arr.ndim > 1 else arr

    @property
    def test_metrics(self) -> dict:
        per = self.manifest.get("test", {}).get("metrics_per_output") or []
        return per[self.output_index] if self.output_index < len(per) else {}

    def __repr__(self) -> str:
        return f"{super().__repr__()[:-1]}, output {self.output_name!r})"


def load_run(path: PathLike) -> GPRun:
    return GPRun(path)


def fold_of(path: PathLike) -> Optional[int]:
    """The fold number in a ``<name>_fold<k>.gprun`` file name, or None for a run without folds."""
    import re

    m = re.search(r"_fold(\d+)" + re.escape(SUFFIX) + "$", str(path))
    return int(m.group(1)) if m else None


def script_runs(folder: PathLike, name: str, since: Optional[float] = None) -> list[Path]:
    """The run files a script named ``name`` just wrote in ``folder``, folds in order.

    A script that trains folds writes only ``<name>_fold<k>.gprun``, never ``<name>.gprun``, so
    when fold files are there a ``<name>.gprun`` beside them is from an earlier run and is left
    out. Files last changed before ``since`` (a time stamp, less a second) are left out too."""
    folder = Path(folder)

    def fresh(p: Path) -> bool:
        return p.exists() and not (since and p.stat().st_mtime < since - 1)

    by_fold = sorted((p for p in folder.glob(f"{name}_fold*{SUFFIX}") if fold_of(p) is not None and fresh(p)),
                     key=fold_of)
    if by_fold:
        return by_fold
    single = folder / f"{name}{SUFFIX}"
    return [single] if fresh(single) else []


def summarize_runs(paths: Iterable[PathLike]):
    """A pandas DataFrame with one row per run file, for tables across seeds or settings."""
    import pandas as pd

    return pd.DataFrame([GPRun(p).summary() for p in paths])
