"""Run the generated script in its own Python process and collect its output.

The GUI never trains inside its own process: it starts ``python -u script.py``, reads
the output on a background thread, and the console drains it a few times a second.
So training gets the CPU, and a long run never freezes the window.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional


class ScriptRunner:
    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None
        self.lines: "queue.Queue[str]" = queue.Queue()
        self.started_at: Optional[float] = None
        self.return_code: Optional[int] = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, script: Path, cwd: Optional[Path] = None, python: Optional[str] = None,
              env: Optional[dict] = None) -> None:
        if self.running:
            raise RuntimeError("A script is already running.")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **(env or {}))
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        self.return_code = None
        self.started_at = time.time()
        self.proc = subprocess.Popen(
            [python or sys.executable, "-u", str(script)],
            cwd=str(cwd or script.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=flags,
        )
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.return_code = proc.wait()
        elapsed = time.time() - (self.started_at or time.time())
        self.lines.put(f"[finished with exit code {self.return_code} after {elapsed:.1f} s]")

    def stop(self) -> None:
        """End the run, including the trainer's worker processes."""
        if not self.running:
            return
        assert self.proc is not None
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True)
        else:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def drain(self, max_lines: int = 500) -> list[str]:
        out = []
        while len(out) < max_lines:
            try:
                out.append(self.lines.get_nowait())
            except queue.Empty:
                break
        return out
