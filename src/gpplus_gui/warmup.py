"""Warm-up: one tiny GP fit that pays GPplus's one-time costs before a run that is timed.

The first fit after the computer starts (or after a while) is slower than the ones after it:
torch and GPplus are read from disk and compiled to bytecode, the restarts' worker processes
start and import them again, and torch sets itself up on its first call. Later runs find all of
that in the disk cache and are faster, so timings from the first run are not comparable.

Two places pay those costs up front, without counting them:

* The app starts :func:`start` once in the background when it opens (Settings: "Warm up GPplus
  when the app starts"), and the benchmark runner calls :func:`run` before its first job. Both
  run :data:`SNIPPET` in a separate Python process, so the disk cache is warm for every later run.
* Each generated script fits a tiny GP before the timed fit (``WARMUP = True``, see codegen),
  because the workers it starts there are reused by the real fit in the same process.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Optional

# Runs with any Python that has GPplus; it does not need gpplus_gui.
SNIPPET = """\
import torch
from gpplus.models import GPR
from gpplus.training import GPTrainer

x = torch.rand(8, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
y = torch.sin(3 * x).sum(dim=1)
GPTrainer(model=GPR(x, y), num_inits=2, n_jobs=2, seed=0, optimizer_kwargs={"max_iter": 5}).train()
"""

TIMEOUT_S = 300.0


def command(python: Optional[str] = None) -> list[str]:
    return [python or sys.executable, "-c", SNIPPET]


def _env(env: Optional[dict]) -> dict:
    merged = dict(os.environ)
    merged.update(env or {})
    merged.update(PYTHONIOENCODING="utf-8", GPPLUS_VERBOSITY="silent")  # the warm-up never prints
    return merged


def _flags(background: bool) -> dict:
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        if background:
            flags |= subprocess.BELOW_NORMAL_PRIORITY_CLASS  # never slows a run the user starts meanwhile
        return {"creationflags": flags}
    kwargs: dict = {"start_new_session": True}
    if background:
        kwargs["preexec_fn"] = lambda: os.nice(10)
    return kwargs


def start(python: Optional[str] = None, env: Optional[dict] = None,
          background: bool = True) -> Optional[subprocess.Popen]:
    """Start the warm-up fit in its own process and return it (None if it could not start)."""
    try:
        return subprocess.Popen(command(python), env=_env(env), stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL if background else subprocess.PIPE, **_flags(background))
    except Exception:  # noqa: BLE001  (a warm-up must never stop the app or a benchmark)
        return None


def run(python: Optional[str] = None, env: Optional[dict] = None, timeout_s: float = TIMEOUT_S,
        on_start=None) -> tuple[bool, float, str]:
    """Run the warm-up fit and wait: (succeeded, seconds, last error line).

    ``on_start(proc)`` gets the process as soon as it runs, so a caller can stop it.
    """
    t0 = time.time()
    proc = start(python, env, background=False)
    if proc is not None and on_start is not None:
        on_start(proc)
    if proc is None:
        return False, 0.0, f"could not start {python or sys.executable}"
    try:
        _, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        stop(proc)
        return False, time.time() - t0, f"took longer than {timeout_s:.0f} s"
    lines = (err or b"").decode("utf-8", "replace").strip().splitlines()
    return proc.returncode == 0, time.time() - t0, (lines[-1] if lines and proc.returncode else "")


def stop(proc: Optional[subprocess.Popen]) -> None:
    """End a warm-up process and its workers."""
    if proc is None or proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        try:
            os.killpg(proc.pid, 15)
        except (OSError, ProcessLookupError):
            proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
