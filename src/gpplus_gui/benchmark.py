"""Benchmarks: rerun the paper's experiment scripts from the GUI and watch them train.

The GUI does not reimplement the experiments. It asks the experiments repository
(GP-vs-TabPFN-vs-GPyTorch) for the job list its own runner would start, then starts
each job exactly as that runner does (``python run_all.py --job-file job.json``, one
process per job, same result folders, same ``failures.jsonl``). The only additions are
two environment variables: ``GPPLUS_MONITOR_DIR`` (GPplus writes live training events
there, read by ``benchmonitor.JobMonitor``) and ``GPPLUS_VERBOSITY``, and, with ``warmup=True``,
one tiny GP fit before the first job (``warmup.run``), so the first job does not pay for
loading torch and GPplus from a cold disk cache and its time compares with the others.

Suites
------
A suite knows how to list a repository's jobs, start one, and find its finished and
archived results. ``RegressionSuite`` covers ``experiments_regression``. Bayesian
optimization, classification or calibration suites plug in by implementing the same
few methods (see ``Suite``) and adding themselves to ``SUITES``.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
STATUS_ICONS = {"queued": "schedule", "running": "play_circle", "ok": "check_circle", "skipped": "skip_next",
                "error": "error", "timeout": "timer_off", "stopped": "stop_circle", "done": "task_alt"}
STATUS_COLORS = {"queued": "grey", "running": "primary", "ok": "positive", "skipped": "grey-6",
                 "error": "negative", "timeout": "negative", "stopped": "warning", "done": "teal"}


@dataclass
class Job:
    """One configuration (problem, model, training size, noise), as the repository lists it."""

    spec: dict
    status: str = "queued"
    started: Optional[float] = None
    ended: Optional[float] = None
    return_code: Optional[int] = None
    log_path: Optional[Path] = None
    monitor_dir: Optional[Path] = None
    message: str = ""

    @property
    def label(self) -> str:
        return str(self.spec.get("label"))

    @property
    def key(self) -> str:
        return safe_name(self.label)

    @property
    def section(self) -> str:
        kind = self.spec.get("kind")
        if kind in ("onedim", "onedim_tuned"):
            return "onedim"
        return "logscale" if self.spec.get("logscale") else "benchmarks"

    @property
    def model(self) -> str:
        return str(self.spec.get("model"))

    @property
    def problem(self) -> str:
        p = str(self.spec.get("problem"))
        dims = self.spec.get("dims")
        if self.spec.get("kind") in ("gp", "gpytorch", "pfn") and p in ("ackley",):
            return f"{p} {dims}D"
        return p

    @property
    def eval_models(self) -> list[str]:
        """Which ``eval`` events (gpplus.monitor) count as one finished run of this job."""
        kind = self.spec.get("kind")
        return {"gp": ["gp"], "gpytorch": ["gpytorch"], "pfn": ["pfn"], "onedim": ["gp", "pfn"],
                "onedim_tuned": ["pfn"]}.get(kind, ["gp"])

    @property
    def result_keys(self) -> list[str]:
        """Blocks of the result JSON holding this job's per-run metrics."""
        kind = self.spec.get("kind")
        return {"pfn": ["tabpfn_data"], "onedim": ["gp_data", "tabpfn_data"],
                "onedim_tuned": ["tabpfn_data", "gp_data"]}.get(kind, ["gp_data"])

    @property
    def elapsed(self) -> Optional[float]:
        if self.started is None:
            return None
        return (self.ended or time.time()) - self.started


def safe_name(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", label)[:180]


def fmt_duration(s: Optional[float]) -> str:
    if s is None:
        return ""
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {(s % 3600) // 60:02d} min"


# ---------------------------------------------------------------------------
# Result files (same matching rules as the repository's experiment_guard.py)
# ---------------------------------------------------------------------------
def matching_result_files(folder: Path, train_size=None, noise=None, dims=None) -> list[Path]:
    """Metrics JSON files in ``folder`` for this training size, noise and dimension."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    size_re = re.compile(rf"(?<![0-9]){int(train_size)}d(?:n|_)", re.I) if train_size is not None else None
    dim_re = re.compile(rf"(?<![0-9]){int(dims)}(?:dx|xdim)", re.I) if dims is not None else None
    any_dim_re = re.compile(r"(?<![0-9])\d+(?:dx|xdim)", re.I)
    noise_token = None if noise is None else f"noisetest{noise}_".lower()
    out = []
    for path in sorted(folder.glob("*.json")):
        name = path.name.lower()
        if "trainer" in name or name.startswith("failed"):
            continue
        if size_re is not None and size_re.search(name) is None:
            continue
        if noise_token is not None and noise_token not in name:
            continue
        if dim_re is not None and any_dim_re.search(name) and dim_re.search(name) is None:
            continue
        out.append(path)
    return out


def read_metrics(path: Path, keys: list[str]) -> dict[str, list[dict]]:
    """Per-run metric dicts from a result file, by block (gp_data / tabpfn_data)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for k in keys:
        block = data.get(k)
        if isinstance(block, dict) and isinstance(block.get("metrics"), list):
            out[k] = [m for m in block["metrics"] if isinstance(m, dict)]
    return out


def job_metrics(folder: Path, job: Job) -> dict[str, list[dict]]:
    """Per-run metrics of ``job`` saved in ``folder`` (the newest matching file wins)."""
    files = matching_result_files(folder, job.spec.get("train_size"), job.spec.get("noise"), job.spec.get("dims"))
    if job.spec.get("kind") in ("onedim", "onedim_tuned"):
        files = list(Path(folder).glob("*.json")) if Path(folder).is_dir() else []
        files = [f for f in files if "trainer" not in f.name.lower() and "full_comparison" not in f.name
                 and "screen_ranking" not in f.name]
    best: dict[str, list[dict]] = {}
    for f in sorted(files, key=lambda p: p.stat().st_mtime):
        m = read_metrics(f, job.result_keys)
        if any(m.values()):
            best = m
    return best


BLOCK_MODEL = {"gp_data": "gp", "tabpfn_data": "pfn"}


def summarize(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "min": float(v.min()), "max": float(v.max())}


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------
class Suite:
    """What the runner needs from an experiment suite. Subclass for BO, classification, ..."""

    key = "suite"
    title = "Suite"
    filters: tuple[str, ...] = ()  # job fields the plan can filter on, shown as chip groups

    def __init__(self, repo: Path, python: str):
        self.repo = Path(repo)
        self.python = python
        self.results_dir: Optional[Path] = None

    def list_jobs(self) -> list[Job]:
        raise NotImplementedError

    def command(self, job_file: Path) -> tuple[list[str], Path]:
        raise NotImplementedError

    def archive_dir(self, job: Job) -> Optional[Path]:
        return None


class RegressionSuite(Suite):
    key = "regression"
    title = "Regression (paper sections 4.2 and 4.3)"
    filters = ("section", "problem", "model", "train_size", "noise")
    MODEL_LABELS = {"gpplus": "GP+", "pe": "GP+ (power exp.)", "loo": "GP+ (LOO)", "gpytorch": "GPyTorch",
                    "pfn25": "TabPFN v2.5", "pfn20": "TabPFN v2.0", "gpplus+tabpfn": "GP+ and TabPFN (1D)",
                    "tabpfn_tuned": "TabPFN tuned (1D)"}
    SECTION_LABELS = {"benchmarks": "Benchmarks", "logscale": "Log-scale target", "onedim": "1D examples"}

    @property
    def folder(self) -> Path:
        return self.repo / "experiments_regression"

    def list_jobs(self, timeout_s: float = 300) -> list[Job]:
        """Every job of a full ``--rerun`` (all sections, models, sizes and noise levels)."""
        cmd = [self.python, "-u", str(self.folder / "run_all.py"), "--rerun", "--list-jobs"]
        proc = subprocess.run(cmd, cwd=str(self.folder), capture_output=True, text=True, timeout=timeout_s,
                              encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        line = next((l for l in proc.stdout.splitlines() if l.startswith("JOBS_JSON ")), None)
        if line is None:
            tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-12:])
            if "--list-jobs" in tail or "unrecognized arguments" in tail:
                raise RuntimeError("This copy of the experiments repository has no --list-jobs option yet. "
                                   "Pull the gpplus-monitoring branch (or newer).")
            raise RuntimeError(f"Could not list the jobs ({' '.join(cmd)}):\n{tail}")
        payload = json.loads(line[len("JOBS_JSON "):])
        self.results_dir = Path(payload["results"])
        return [Job(dict(spec)) for spec in payload["jobs"]]

    def command(self, job_file: Path) -> tuple[list[str], Path]:
        return [self.python, "-u", str(self.folder / "run_all.py"), "--job-file", str(job_file)], self.folder

    def archive_dir(self, job: Job) -> Optional[Path]:
        """The paper's archived run of the same job (``*_original_results``)."""
        if self.results_dir is None:
            return None
        try:
            rel = Path(job.spec["original_save_path"] if "original_save_path" in job.spec
                       else job.spec["save_path"]).relative_to(self.results_dir)
        except ValueError:
            return None
        return self.results_dir.parent / self.results_dir.name.replace("_new_results", "_original_results") / rel

    def label(self, field_name: str, value) -> str:
        if field_name == "model":
            return self.MODEL_LABELS.get(value, value)
        if field_name == "section":
            return self.SECTION_LABELS.get(value, value)
        if field_name == "train_size":
            return f"N = {value} Dx"
        if field_name == "noise":
            return f"noise {value}"
        return str(value)


SUITES = {"regression": RegressionSuite}


def job_field(job: Job, name: str):
    if name == "section":
        return job.section
    if name == "problem":
        return job.problem
    return job.spec.get(name)


# ---------------------------------------------------------------------------
# The queue
# ---------------------------------------------------------------------------
def _load_guard(repo: Path):
    """The repository's experiment_guard module (standard library only), for failure records."""
    import importlib.util

    path = Path(repo) / "experiment_guard.py"
    spec = importlib.util.spec_from_file_location("_bench_experiment_guard", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:  # noqa: BLE001
        return None
    return mod


class BenchmarkRunner:
    """Runs jobs one after another in a background thread; the GUI polls its state."""

    def __init__(self) -> None:
        self.suite: Optional[Suite] = None
        self.queue: list[Job] = []
        self.current: Optional[Job] = None
        self.lines: deque[str] = deque(maxlen=4000)  # console of the current job
        self.new_lines: deque[str] = deque()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._skip = threading.Event()
        self.on_change: Optional[Callable[[], None]] = None
        self.output_root: Optional[Path] = None
        self.finished_at: Optional[float] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, suite: Suite, jobs: list[Job], *, env: dict, timeout_s: float, skip_finished: bool,
              num_runs: Optional[int] = None, output_root: Optional[Path] = None, warmup: bool = False) -> None:
        if self.running:
            raise RuntimeError("Benchmarks are already running.")
        self.suite = suite
        self.queue = jobs
        self.output_root = Path(output_root) if output_root is not None else None
        for job in jobs:
            job.status, job.started, job.ended, job.message, job.return_code = "queued", None, None, "", None
            if num_runs:
                job.spec["num_runs"] = int(num_runs)
            if output_root is not None and suite.results_dir is not None:
                self.redirect(job, suite.results_dir, Path(output_root))
            elif "original_save_path" in job.spec:
                job.spec["save_path"] = job.spec["original_save_path"]
        self._stop.clear()
        self.finished_at = None
        self._thread = threading.Thread(target=self._run_all, args=(env, timeout_s, skip_finished, warmup),
                                        daemon=True)
        self._thread.start()

    @staticmethod
    def redirect(job: Job, results_dir: Path, output_root: Path) -> None:
        """Save under ``output_root`` instead of the repository's results folder (same subfolders)."""
        save = Path(job.spec.get("original_save_path") or job.spec["save_path"])
        job.spec.setdefault("original_save_path", str(save))
        try:
            job.spec["save_path"] = str(Path(output_root) / save.relative_to(results_dir))
        except ValueError:
            pass

    def stop(self) -> None:
        """Stop the current job and leave the rest queued."""
        self._stop.set()
        self._kill()

    def skip(self) -> None:
        """Stop the current job and go on with the next one."""
        self._skip.set()
        self._kill()

    def _kill(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                proc.terminate()

    def _push(self, line: str) -> None:
        self.lines.append(line)
        self.new_lines.append(line)

    def drain(self, max_lines: int = 800) -> list[str]:
        out = []
        while self.new_lines and len(out) < max_lines:
            out.append(self.new_lines.popleft())
        return out

    def _out_dir(self, job: Job) -> Path:
        """The results root this job writes to (its failures.jsonl and _jobs/ live there)."""
        if self.output_root is not None:
            return self.output_root
        if self.suite is not None and self.suite.results_dir is not None:
            return self.suite.results_dir
        return Path(job.spec["save_path"]).parent

    def is_finished(self, job: Job) -> bool:
        """A result file with at least the requested number of runs is already there."""
        metrics = job_metrics(Path(job.spec["save_path"]), job)
        need = int(job.spec.get("num_runs") or 1)
        return bool(metrics) and all(len(v) >= need for v in metrics.values() if v)

    def _run_all(self, env: dict, timeout_s: float, skip_finished: bool, warmup: bool = False) -> None:
        guard = _load_guard(self.suite.repo) if self.suite else None
        failures = None
        for job in self.queue:
            if self._stop.is_set():
                break
            if job.status != "queued":
                continue
            if skip_finished and self.is_finished(job):
                job.status, job.message = "skipped", "already finished"
                self._push(f"SKIP {job.label} (a finished result file is already there)")
                continue
            if warmup:
                warmup = False
                self._warm_up(env)
                if self._stop.is_set():
                    break
            failures = self._out_dir(job) / "failures.jsonl"
            self._run_one(job, env, timeout_s, failures, guard)
        self.current, self._proc = None, None
        if guard is not None and failures is not None:
            try:
                guard.write_failure_report(failures)
            except Exception:  # noqa: BLE001
                pass
        self.finished_at = time.time()
        if self._stop.is_set():
            for job in self.queue:
                if job.status == "queued":
                    job.message = "not started (stopped)"

    def _warm_up(self, env: dict) -> None:
        """One tiny GP fit with the jobs' Python before the first job; not part of any job's time."""
        from . import warmup

        self._push("Warming up GPplus (one tiny fit, so the first job's time compares with the others)...")

        def started(proc: subprocess.Popen) -> None:
            self._proc = proc  # Stop ends it like a job

        ok, seconds, error = warmup.run(self.suite.python if self.suite else None, env, on_start=started)
        self._proc = None
        if self._stop.is_set():
            return
        self._push(f"Warm-up done in {seconds:.1f} s." if ok else
                   f"Warm-up failed after {seconds:.1f} s ({error or 'see the first job'}); starting the jobs anyway.")

    def _run_one(self, job: Job, env: dict, timeout_s: float, failures: Path, guard) -> None:
        jobs_dir = failures.parent / "_jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        job_path = jobs_dir / f"{job.key}.json"
        trace_path = jobs_dir / f"{job.key}.trace.txt"
        job.log_path = jobs_dir / f"{job.key}.log"
        job.monitor_dir = jobs_dir / f"{job.key}.monitor"
        if job.monitor_dir.exists():
            import shutil

            shutil.rmtree(job.monitor_dir, ignore_errors=True)
        job.monitor_dir.mkdir(parents=True, exist_ok=True)
        trace_path.unlink(missing_ok=True)
        payload = {k: v for k, v in job.spec.items() if k not in ("done", "suite", "original_save_path")}
        payload["trace_path"] = str(trace_path)
        job_path.write_text(json.dumps(payload), encoding="utf-8")

        cmd, cwd = self.suite.command(job_path)
        full_env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                        GPPLUS_MONITOR_DIR=str(job.monitor_dir), **env)
        self.current, job.status, job.started = job, "running", time.time()
        self.lines.clear()
        self._push(f"=== {job.label}")
        self._push("$ " + " ".join(cmd))
        self._skip.clear()
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        with open(job.log_path, "w", encoding="utf-8") as log:
            try:
                self._proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              text=True, encoding="utf-8", errors="replace", env=full_env, **kwargs)
            except OSError as exc:
                job.status, job.message, job.ended = "error", f"could not start: {exc}", time.time()
                self._push(job.message)
                return
            reader = threading.Thread(target=self._pump, args=(self._proc, log), daemon=True)
            reader.start()
            timed_out = False
            while self._proc.poll() is None:
                if job.elapsed and job.elapsed > timeout_s:
                    timed_out = True
                    self._kill()
                    break
                time.sleep(0.2)
            code = self._proc.wait()
            reader.join(timeout=5)
        job.ended, job.return_code = time.time(), code
        self._write_environment(job, jobs_dir / f"{job.key}.env.json", env)
        if timed_out:
            job.status, job.message = "timeout", f"stopped after {timeout_s / 3600:.1f} h"
        elif self._stop.is_set() or self._skip.is_set():
            job.status, job.message = "stopped", "stopped from the GUI"
        elif code == 0:
            job.status = "ok"
        else:
            job.status = "error"
            text = ""
            if trace_path.exists():
                text = trace_path.read_text(encoding="utf-8", errors="replace")
            elif job.log_path.exists():
                text = job.log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            job.message = (text.strip().splitlines() or [f"exit code {code}"])[-1][:300]
        self._push(f"[{job.status}] {job.label} after {fmt_duration(job.elapsed)}"
                   + (f": {job.message}" if job.message else ""))
        if job.status in ("error", "timeout") and guard is not None:
            try:
                guard._record(failures, payload, job.status, job.message)
            except Exception:  # noqa: BLE001
                pass

    def _write_environment(self, job: Job, path: Path, env: dict) -> None:
        """Next to the job's log: when it ran and the run environment of the job's Python (gpplus_gui.runenv)."""
        from . import runenv

        try:
            python = (self.suite.python if self.suite else None) or sys.executable
            cache = getattr(self, "_env_cache", {})
            if python not in cache:  # once per Python: versions and computer do not change between jobs
                out = subprocess.run([python, "-I", str(Path(runenv.__file__))], capture_output=True, text=True,
                                     timeout=120, env=dict(os.environ, **env))
                cache[python] = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else \
                    {"error": (out.stderr or "").strip()[-500:]}
                self._env_cache = cache
            started = job.started or job.ended
            rec = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
                   "ended": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(job.ended)),
                   "duration_s": round(job.ended - started, 3), "status_code": job.return_code, **cache[python]}
            path.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001  (the record is extra; never fail a job over it)
            self._push(f"(could not write the run environment: {exc})")

    def _pump(self, proc: subprocess.Popen, log) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            log.write(line + "\n")
            self._push(line)
        log.flush()
