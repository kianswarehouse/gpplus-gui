"""App-wide settings (the gear button in the header), saved in ``~/.gpplus_gui/settings.json``.

The verbosity level reaches every script the GUI starts (builder runs and benchmark jobs)
through the environment variable ``GPPLUS_VERBOSITY``, which GPplus reads when it is
imported, in the main process and in each restart's worker process.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .paths import CONFIG_DIR
from typing import Optional

PATH = CONFIG_DIR / "settings.json"

# name -> (label, what you see)
VERBOSITY = {
    "silent": ("Silent", "Nothing from GPplus, not even warnings."),
    "warnings": ("Warnings", "Only warnings: failed restarts, raised jitter, unconverged or noise-only fits."),
    "progress": ("Progress", "Warnings plus one line per restart and one per fit (best restart, how many agree, "
                             "time) and the test metrics of each fitted model."),
    "info": ("Info", "Progress plus setup messages: device, parallel workers, defaults that were filled in."),
    "debug": ("Debug", "Everything, including one line per optimizer iteration. Slows big runs down."),
}
DEFAULT_VERBOSITY = "warnings"


@dataclass
class Settings:
    verbosity: str = DEFAULT_VERBOSITY
    bench_repo: str = ""  # GP-vs-TabPFN-vs-GPyTorch checkout
    bench_python: str = ""  # interpreter for benchmark jobs; blank = the GUI's own Python
    bench_output: str = ""  # blank = the repository's results/<suite>_new_results folder
    refresh_s: float = 1.0
    timeout_hours: float = 12.0
    restore_session: bool = True  # autosave the session and bring it back at the next start
    warmup_at_start: bool = True  # a tiny background fit when the app opens (and before benchmark jobs)
    archive_runs: bool = True  # keep a copy of every builder run in <project>/runs/<model>/, so each can be reopened
    keep_runs: int = 0  # at most this many archived runs per model (oldest go first); 0 = keep all
    allow_overlay: bool = True  # the Runs menu can draw another run over the Training view's plots
    include_hostname: bool = True  # the computer's name in each run's environment record (runenv)
    check_upstream: bool = True  # ask the branch's upstream (GitHub) for newer commits; read only (updates.py)
    check_upstream_hours: float = 6.0
    support_repo: str = ""  # GitHub owner/name for Help & Support tickets; blank = support.DEFAULT_REPO
    custom_metrics: str = ""  # "Label = module:function [lower|higher]" per line (metrics.register_user_metrics)

    @classmethod
    def load(cls, path: Path = PATH) -> "Settings":
        s = cls()
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            names = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k in names:
                    kind = type(getattr(s, k))
                    setattr(s, k, v if kind is bool and isinstance(v, bool) else kind(v))
        except (OSError, ValueError, TypeError):
            pass
        if s.verbosity not in VERBOSITY:
            s.verbosity = DEFAULT_VERBOSITY
        if not s.bench_repo:
            found = find_bench_repo()
            s.bench_repo = str(found) if found else ""
        return s

    def save(self, path: Path = PATH) -> None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        except OSError:
            pass

    def script_env(self) -> dict:
        """Environment for every script the GUI starts."""
        return {"GPPLUS_VERBOSITY": self.verbosity, "GPPLUS_RUNINFO_HOSTNAME": "1" if self.include_hostname else "0"}

    def python(self) -> str:
        return self.bench_python.strip() or sys.executable


REPO_NAMES = ("GP-vs-TabPFN-vs-GPyTorch", "gp-vs-tabpfn-vs-gpytorch")


def is_bench_repo(path) -> bool:
    p = Path(path)
    return (p / "experiments_regression" / "run_all.py").is_file() and (p / "experiment_guard.py").is_file()


def find_bench_repo() -> Optional[Path]:
    """Look for the experiments checkout next to the GUI, in the working folder and in ~/Repos."""
    here = Path(__file__).resolve()
    roots = [Path.cwd(), Path.cwd().parent, Path.home() / "Repos", Path.home()]
    roots += [here.parents[i] for i in range(2, min(5, len(here.parents)))]
    env = os.environ.get("GPPLUS_BENCH_REPO")
    if env and is_bench_repo(env):
        return Path(env)
    for root in roots:
        for name in REPO_NAMES:
            if is_bench_repo(root / name):
                return (root / name).resolve()
    return None


SETTINGS = Settings.load()
