"""Studies: a queue of datasets x models, run one fit at a time, compared in one table.

A study is a plain JSON file (``*.study.json``) with three lists:

* ``datasets``: where the data comes from and how it is split. Either a GP+ GUI project
  (``{"name": "wing", "project": "wing.gpplus.json"}``: its data file, variable roles, transforms,
  test split or folds), or a data file and its output column (``{"name": "borehole",
  "path": "borehole.csv", "output": "y"}``: every other numeric column is a continuous input).
* ``models``: what is fitted on each dataset. A GP+ setup, taken from a GUI project
  (``{"name": "matern", "kind": "gpplus", "setup": "matern.gpplus.json"}``: its kernel,
  inits / priors and trainer) or written inline (``"spec": {"kernel": {...}, "train": {...}}``);
  or a comparison model (``{"name": "tabpfn", "kind": "external", "model": "tabpfn"}``, a name
  from ``external_models.EXTERNAL_MODELS`` or an import path ``"module:factory"``, plus ``"kwargs"``).
* ``repeats``: how many random test splits per dataset (seeds ``seed``, ``seed + 1``, ...).
  Datasets with a train/test label column run their folds instead.
* ``paper`` (optional): slices of the paper's experiments (GP-vs-TabPFN-vs-GPyTorch, the repository
  set in Settings), e.g. ``{"name": "wing", "filters": {"problem": ["wing"], "model": ["gpplus", "pfn25"]}}``.
  They run after the jobs above, exactly as the Benchmarks page runs them (results saved under the
  study folder, not over the repository's), and their scores join the same table.

Each job (dataset, model, repeat) becomes one generated script in its own folder under the
output folder, run in its own process exactly as the GUI's Run button does, so its log, script
and scores stay there for later. Finished jobs are skipped when the study runs again.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .external_models import EXTERNAL_MODELS
from .spec import DataSpec, HyperSpec, KernelSpec, ModelSpec, TrainSpec

METRICS = ("RRMSE", "NIS", "coverage", "time_s")


@dataclass
class StudyDataset:
    name: str
    project: Optional[str] = None  # a GP+ GUI project file (.gpplus.json)
    path: Optional[str] = None  # or a data file (CSV, Excel, .npy/.npz)
    output: Optional[str] = None  # the output column when ``path`` is given
    sheet: Optional[str] = None
    ignore: list = field(default_factory=list)  # columns to leave out when ``path`` is given

    def spec(self, base: Optional[Path] = None) -> ModelSpec:
        """The dataset as a GUI spec: data, roles and preprocessing (GP+ defaults for the rest)."""
        if self.project:
            return ModelSpec.load(_resolve(self.project, base))
        if not (self.path and self.output):
            raise ValueError(f"Dataset {self.name!r}: give a GUI project, or a data file and its output column.")
        from .data import default_variables, load_table

        path = _resolve(self.path, base)
        df = load_table(path, self.sheet)
        if self.output not in df.columns:
            raise ValueError(f"Dataset {self.name!r}: no column {self.output!r} in {path.name}.")
        variables = default_variables(df, self.output)  # roles guessed as the GUI does (text columns: categorical)
        for v in variables:
            if v.name in self.ignore:
                v.role = "ignore"
        spec = ModelSpec(name=_safe(self.name), data=DataSpec(path=str(path), sheet=self.sheet), variables=variables)
        if spec.split_column:  # training folds in the label column (train_1, train_2, ...), as the GUI finds them
            from .data import split_folds

            folds = split_folds(df[spec.split_column])
            spec.preprocess.n_folds = len(folds)
            if folds:
                spec.preprocess.train_fold = folds[0]
        return spec


@dataclass
class StudyModel:
    name: str
    kind: str = "gpplus"  # "gpplus" or "external"
    setup: Optional[str] = None  # gpplus: a GUI project whose kernel, inits / priors and trainer are used
    spec: dict = field(default_factory=dict)  # gpplus: or inline {"kernel": ..., "hyper": ..., "train": ...}
    model: Optional[str] = None  # external: a name from EXTERNAL_MODELS or "module:factory"
    kwargs: dict = field(default_factory=dict)  # external: passed to the factory

    @property
    def import_path(self) -> str:
        if self.model in EXTERNAL_MODELS:
            return EXTERNAL_MODELS[self.model][0]
        if not self.model or ":" not in self.model:
            raise ValueError(f"Model {self.name!r}: give a known model name or 'module:factory'.")
        return self.model

    def parts(self, base: Optional[Path] = None) -> tuple[KernelSpec, HyperSpec, TrainSpec]:
        """Kernel, hyperparameter setup and trainer of a GP+ model."""
        if self.setup:
            s = ModelSpec.load(_resolve(self.setup, base))
            kernel, hyper, train = s.kernel, s.hyper, s.train
        else:
            kernel, hyper, train = KernelSpec(), HyperSpec(), TrainSpec()
        d = self.spec or {}
        kernel = replace(kernel, **d.get("kernel", {}))
        hyper = replace(hyper, **d.get("hyper", {}))
        train = replace(train, **d.get("train", {}))
        return kernel, hyper, train


@dataclass
class StudyPaperSet:
    """A slice of the paper's experiments: every listed job whose fields match all the filters."""

    name: str = "paper"
    suite: str = "regression"
    filters: dict = field(default_factory=dict)  # job field -> allowed values (section, problem, model, ...)
    num_runs: Optional[int] = None  # runs per job; None keeps the repository's number

    def matches(self, job) -> bool:
        from .benchmark import job_field

        for name, allowed in (self.filters or {}).items():
            if allowed and str(job_field(job, name)) not in {str(a) for a in allowed}:
                return False
        return True


@dataclass
class Study:
    name: str = "study"
    datasets: list = field(default_factory=list)  # StudyDataset
    models: list = field(default_factory=list)  # StudyModel
    repeats: int = 1  # random test splits per dataset (datasets without fold labels)
    seed: int = 42  # split seed of the first repeat
    timeout_s: float = 3600  # per job
    output_dir: str = "studies"
    paper: list = field(default_factory=list)  # StudyPaperSet

    # ---- JSON ----------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Study":
        d = dict(d)
        d["datasets"] = [x if isinstance(x, StudyDataset) else StudyDataset(**x) for x in d.get("datasets", [])]
        d["models"] = [x if isinstance(x, StudyModel) else StudyModel(**x) for x in d.get("models", [])]
        d["paper"] = [x if isinstance(x, StudyPaperSet) else StudyPaperSet(**x) for x in d.get("paper", [])]
        return cls(**d)

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "Study":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- jobs ----------------------------------------------------------------
    def jobs(self, base: Optional[Path] = None) -> list["StudyJob"]:
        out = []
        for ds in self.datasets:
            try:
                data_spec = ds.spec(base)
                folds = bool(data_spec.split_column) and data_spec.preprocess.n_folds > 1
                n = 1 if data_spec.split_column else max(1, int(self.repeats))
                error = ""
            except Exception as exc:  # shown on the job; the rest of the study still runs
                data_spec, n, error = None, 1, str(exc)
                folds = False
            for r in range(n):  # every model on a split before the next split, so partial runs compare
                for m in self.models:
                    out.append(StudyJob(dataset=ds, model=m, repeat=r, data_spec=data_spec, folds=folds,
                                        seed=int(self.seed) + r, error=error))
        return out


@dataclass
class StudyJob:
    dataset: StudyDataset
    model: StudyModel
    repeat: int
    data_spec: Optional[ModelSpec]
    seed: int
    folds: bool = False
    status: str = "queued"  # queued, running, ok, skipped, error, timeout, stopped
    error: str = ""
    started: Optional[float] = None
    ended: Optional[float] = None
    rows: list = field(default_factory=list)  # one dict per fit (per fold)

    @property
    def key(self) -> str:
        return f"{_safe(self.dataset.name)}/{_safe(self.model.name)}/rep{self.repeat}"

    @property
    def label(self) -> str:
        return f"{self.dataset.name} x {self.model.name}" + (f" (repeat {self.repeat + 1})" if self.repeat else "")

    def folder(self, out_dir: Path) -> Path:
        return Path(out_dir) / self.key

    def build_spec(self, base: Optional[Path] = None) -> ModelSpec:
        if self.data_spec is None:
            raise ValueError(self.error or "No data.")
        spec = ModelSpec.from_dict(self.data_spec.to_dict())  # a copy
        spec.name = _safe(f"{self.dataset.name}_{self.model.name}")
        spec.preprocess = replace(spec.preprocess, seed=self.seed)
        if self.model.kind == "gpplus":
            spec.kernel, spec.hyper, spec.train = self.model.parts(base)
            spec.train = replace(spec.train, record=False)  # scores come back through the study file
        return spec

    def script(self, base: Optional[Path] = None) -> str:
        from .codegen import generate_external_script, generate_script

        spec = self.build_spec(base)
        if self.model.kind == "external":
            return generate_external_script(spec, self.model.import_path, self.model.kwargs, label=self.model.name)
        if self.model.kind != "gpplus":
            raise ValueError(f"Model {self.model.name!r}: kind must be 'gpplus' or 'external'.")
        return generate_script(spec, save_model=False)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
class StudyRunner:
    """Runs a study's jobs one after another in a background thread."""

    def __init__(self) -> None:
        self.jobs: list[StudyJob] = []
        self.thread: Optional[threading.Thread] = None
        self.proc: Optional[subprocess.Popen] = None
        self.current: Optional[StudyJob] = None
        self.bench = None  # benchmark.BenchmarkRunner while paper jobs run
        self._stop = threading.Event()
        self.lines: list[str] = []
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, study: Study, *, base: Optional[Path] = None, python: str = sys.executable,
              skip_finished: bool = True, env: Optional[dict] = None,
              on_change: Optional[Callable[[StudyJob], None]] = None, wait: bool = False) -> list[StudyJob]:
        if self.running:
            raise RuntimeError("A study is already running.")
        self.jobs = study.jobs(base)
        self._stop.clear()
        out_dir = _resolve(study.output_dir, base) / _safe(study.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        study.save(out_dir / "study.json")
        args = (study, out_dir, base, python, skip_finished, dict(env or {}), on_change)
        self.thread = threading.Thread(target=self._run_all, args=args, daemon=True)
        self.thread.start()
        if wait:
            self.thread.join()
        return self.jobs

    def stop(self) -> None:
        self._stop.set()
        self._kill()
        if self.bench is not None:
            self.bench.stop()

    def skip(self) -> None:
        """Stop the running job and go on with the next."""
        self._kill()
        if self.bench is not None and self.bench.running:
            self.bench.skip()

    def drain(self) -> list[str]:
        with self._lock:
            out, self.lines = self.lines, []
        return out

    def _kill(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                else:
                    proc.kill()
            except OSError:
                pass

    def _push(self, line: str) -> None:
        with self._lock:
            self.lines.append(line)
            del self.lines[:-2000]

    def _run_all(self, study, out_dir, base, python, skip_finished, env, on_change) -> None:
        for job in self.jobs:
            if self._stop.is_set():
                if job.status == "queued":
                    job.status = "stopped"
                continue
            self.current = job
            self._run_one(job, study, out_dir, base, python, skip_finished, env)
            if on_change:
                on_change(job)
        self.current = None
        for ps in study.paper:
            if self._stop.is_set():
                break
            self._run_paper(ps, study, out_dir, skip_finished, env)
        write_results(self.jobs, out_dir)

    # ---- paper experiments -----------------------------------------------------
    def _run_paper(self, ps: StudyPaperSet, study: Study, out_dir: Path, skip_finished: bool, env: dict) -> None:
        from . import benchmark as bm
        from .settings import SETTINGS

        placeholder = StudyJob(dataset=StudyDataset(f"paper: {ps.name}"), model=StudyModel("listing jobs", kind="paper"),
                               repeat=0, data_spec=None, seed=0, status="running")
        self.jobs.append(placeholder)
        try:
            if not SETTINGS.bench_repo:
                raise RuntimeError("Set the experiments repository in Settings (gear button) first.")
            suite = bm.SUITES[ps.suite](Path(SETTINGS.bench_repo), SETTINGS.python())
            chosen = [j for j in suite.list_jobs() if ps.matches(j)]
            if not chosen:
                raise RuntimeError(f"No paper job matches {ps.filters}.")
        except Exception as exc:
            placeholder.status, placeholder.error = "error", str(exc)
            self._push(f"== paper {ps.name}: {exc}")
            return
        self.jobs.remove(placeholder)
        mirror = {id(j): self._paper_job(ps, suite, j) for j in chosen}
        self.jobs.extend(mirror.values())
        self.bench = bm.BenchmarkRunner()
        self.bench.start(suite, chosen, env=env, timeout_s=float(study.timeout_s), skip_finished=skip_finished,
                         num_runs=ps.num_runs, output_root=out_dir / "paper" / _safe(ps.name))
        while True:
            alive = self.bench.running
            for line in self.bench.drain():
                self._push(line)
            for j in chosen:
                self._sync_paper(mirror[id(j)], j)
            if not alive:
                break
            time.sleep(0.5)
        self.bench = None

    @staticmethod
    def _paper_job(ps: StudyPaperSet, suite, job) -> StudyJob:
        size, noise = job.spec.get("train_size"), job.spec.get("noise")
        ds = job.problem + (f" N={size}Dx" if size is not None else "") + (f" noise {noise}" if noise else "")
        model = "paper " + (suite.label("model", job.model) if hasattr(suite, "label") else job.model)
        return StudyJob(dataset=StudyDataset(ds), model=StudyModel(model, kind="paper", model=job.model),
                        repeat=0, data_spec=None, seed=0)

    @staticmethod
    def _sync_paper(mine: StudyJob, job) -> None:
        from .benchmark import BLOCK_MODEL, job_metrics

        mine.status, mine.error, mine.started, mine.ended = job.status, job.message, job.started, job.ended
        if job.status in ("ok", "skipped") and not mine.rows:
            blocks = job_metrics(Path(job.spec["save_path"]), job)
            several = len([b for b in blocks.values() if b]) > 1
            for block, runs in blocks.items():
                for i, m in enumerate(runs):
                    row = {"fold": None, "run": i, "RRMSE": m.get("RRMSE"), "NIS": m.get("NIS"),
                           "coverage": m.get("Coverage", m.get("coverage")),
                           "time_s": m.get("Full_Train_Time", m.get("Total_Time"))}
                    if several:
                        row["model"] = f"{mine.model.name} [{BLOCK_MODEL.get(block, block)}]"
                    mine.rows.append(row)

    def _run_one(self, job: StudyJob, study: Study, out_dir: Path, base, python, skip_finished, env) -> None:
        folder = job.folder(out_dir)
        result_file, done_file = folder / "scores.jsonl", folder / "done.json"
        if skip_finished and done_file.exists():
            job.rows = read_rows(result_file)
            job.status = "skipped"
            self._push(f"== {job.label}: finished before, skipped")
            return
        if job.error:
            job.status = "error"
            return
        folder.mkdir(parents=True, exist_ok=True)
        try:
            text = job.script(base)
        except Exception as exc:
            job.status, job.error = "error", f"Cannot build this combination: {exc}"
            self._push(f"== {job.label}: {job.error}")
            return
        script = folder / "script.py"
        script.write_text(text, encoding="utf-8")
        result_file.unlink(missing_ok=True)
        run_env = {**os.environ, **env, "GPPLUS_STUDY_RESULT": str(result_file), "PYTHONIOENCODING": "utf-8"}
        job.status, job.started = "running", time.time()
        self._push(f"== {job.label}")
        with open(folder / "log.txt", "w", encoding="utf-8") as log:
            try:
                self.proc = subprocess.Popen([python, "-u", str(script)], cwd=folder, env=run_env,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                             encoding="utf-8", errors="replace")
            except OSError as exc:
                job.status, job.error = "error", str(exc)
                return
            timer = threading.Timer(float(study.timeout_s), self._kill)
            timer.start()
            try:
                for line in self.proc.stdout:
                    log.write(line)
                    self._push(line.rstrip("\n"))
                code = self.proc.wait()
            finally:
                timer.cancel()
        job.ended = time.time()
        job.rows = read_rows(result_file)
        if code == 0:
            job.status = "ok"
            done_file.write_text(json.dumps({"seconds": job.ended - job.started}), encoding="utf-8")
        elif self._stop.is_set():
            job.status = "stopped"
        elif job.ended - job.started >= float(study.timeout_s) - 1:
            job.status, job.error = "timeout", f"Stopped after {study.timeout_s:g} s."
        else:
            job.status, job.error = "error", _last_error(folder / "log.txt")
        self.proc = None


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def read_rows(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def flat_rows(jobs: list[StudyJob]) -> list[dict]:
    """One row per fit: dataset, model, repeat, fold and the scores."""
    out = []
    for j in jobs:
        for r in j.rows:
            row = {"dataset": j.dataset.name, "model": j.model.name, "repeat": j.repeat, **r}
            if r.get("time_s") and r.get("n_restarts"):
                row["time_per_restart_s"] = r["time_s"] / r["n_restarts"]
            out.append(row)
    return out


def _mean(v: np.ndarray) -> Optional[float]:
    return float(v.mean()) if v.size else None


def summary(jobs: list[StudyJob]) -> list[dict]:
    """Per dataset and model: median RRMSE / NIS, mean coverage, mean time (training without recording), number of
    fits, and the mean recording costs (``log_mean_s``, ``save_mean_s``, ``n_logged_mean``, ``gprun_kb_mean``)."""
    groups: dict[tuple, list[dict]] = {}
    for row in flat_rows(jobs):
        groups.setdefault((row["dataset"], row["model"]), []).append(row)
    out = []
    for (ds, model), rows in groups.items():
        def col(k):
            v = np.array([r.get(k) for r in rows if r.get(k) is not None], dtype=float)
            return v[np.isfinite(v)]

        rr, ni, cov, t = col("RRMSE"), col("NIS"), col("coverage"), col("time_s")
        out.append({"dataset": ds, "model": model, "fits": len(rows),
                    "RRMSE_median": _med(rr), "RRMSE_iqr": _iqr(rr), "NIS_median": _med(ni), "NIS_iqr": _iqr(ni),
                    "coverage_mean": float(cov.mean()) if cov.size else None,
                    "time_mean_s": float(t.mean()) if t.size else None,
                    "time_per_restart_s": _per_restart(rows),
                    # recording costs (GP+ jobs that kept the history; empty otherwise)
                    "log_mean_s": _mean(col("log_s")), "save_mean_s": _mean(col("save_s")),
                    "n_logged_mean": _mean(col("n_logged")),
                    "gprun_kb_mean": _mean(col("gprun_bytes") / 1024)})
        # multi-output models also report each output's scores ("RRMSE[lift]"): their medians / means too
        for key in sorted({k for r in rows for k in r if isinstance(k, str) and "[" in k and k.endswith("]")}):
            base, name = key.split("[", 1)
            v = col(key)
            stat = "mean" if base == "coverage" else "median"
            out[-1][f"{base}_{stat}[{name}"] = (float(v.mean()) if stat == "mean" else _med(v)) if v.size else None
    best: dict[str, float] = {}
    for row in out:
        if row["RRMSE_median"] is not None:
            best[row["dataset"]] = min(best.get(row["dataset"], math.inf), row["RRMSE_median"])
    for row in out:
        row["best_RRMSE"] = row["RRMSE_median"] is not None and row["RRMSE_median"] == best.get(row["dataset"])
    return out


def write_results(jobs: list[StudyJob], out_dir: Path) -> tuple[Path, Path]:
    """``results.csv`` (one row per fit) and ``summary.csv`` (per dataset and model) in the study folder."""
    import csv

    paths = []
    for name, rows in (("results.csv", flat_rows(jobs)), ("summary.csv", summary(jobs))):
        path = Path(out_dir) / name
        keys: list[str] = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys or ["dataset", "model"])
            w.writeheader()
            w.writerows(rows)
        paths.append(path)
    return paths[0], paths[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _resolve(p, base: Optional[Path]) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() or base is None else Path(base) / p


def _safe(name: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "x"


def _med(v):
    return float(np.median(v)) if v.size else None


def _iqr(v):
    return float(np.subtract(*np.percentile(v, [75, 25]))) if v.size else None


def _per_restart(rows):
    v = [r["time_s"] / r["n_restarts"] for r in rows if r.get("time_s") and r.get("n_restarts")]
    return float(np.mean(v)) if v else None


def _last_error(log: Path) -> str:
    try:
        lines = [x for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except OSError:
        return "The script failed."
    for line in reversed(lines):
        if "Error" in line or "Exception" in line:
            return line.strip()[:300]
    return (lines[-1].strip()[:300] if lines else "The script failed.")
