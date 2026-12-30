"""Autosave of the last session, restored the next time the app starts.

Everything lives in ``~/.gpplus_gui/session/``:

* ``session.json``: the model spec, the generator settings, a hand-edited script (if any), the
  project folder, the temp-data switch and which run files the Training tab was showing.
* ``data.pkl``: the loaded table, so data passed from Python or generated into the temp folder
  comes back too, exactly as it was.
* ``runs/``: copies of run files (.gprun) that were in the temp folder, which is deleted when
  the app closes. Run files in the project folder are only referenced.

The app writes this every few seconds when something changed, after each run, and when it
closes. Start with ``gpplus-gui --fresh`` (or turn the setting off) to begin with an empty session.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from .paths import CONFIG_DIR
from typing import TYPE_CHECKING, Optional

import pandas as pd

if TYPE_CHECKING:
    from .state import AppState

DIR = CONFIG_DIR / "session"
VERSION = 1


def _write_atomic(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


class Session:
    def __init__(self, folder: Optional[Path] = None):
        self.dir = Path(folder or DIR)
        self._last_json: Optional[str] = None
        self._saved_df_id: Optional[int] = None

    @property
    def json_path(self) -> Path:
        return self.dir / "session.json"

    @property
    def data_path(self) -> Path:
        return self.dir / "data.pkl"

    @property
    def runs_dir(self) -> Path:
        return self.dir / "runs"

    def exists(self) -> bool:
        return self.json_path.is_file()

    # ---- save ---------------------------------------------------------------------
    def _keep_run(self, state: "AppState", path: Optional[Path]) -> Optional[str]:
        """Path to record for a run file: copied into the session first when it lives in the temp folder."""
        if path is None:
            return None
        path = Path(path)
        if not state.in_temp(path):
            return str(path)
        if not path.exists():  # discarded: the copy made earlier, if any
            copy = self.runs_dir / path.name
            return str(copy) if copy.exists() else None
        copy = self.runs_dir / path.name
        st = path.stat()
        if not copy.exists() or copy.stat().st_size != st.st_size or copy.stat().st_mtime < st.st_mtime:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy)
        return str(copy)

    def snapshot(self, state: "AppState") -> dict:
        run = self._keep_run(state, state.run_path)
        folds = [p for p in (self._keep_run(state, f) for f in state.fold_runs) if p]
        data_path = state.spec.data.path
        if data_path and state.in_temp(data_path):
            data_path = None  # the temp folder goes away; data.pkl brings the table back
        spec = state.spec.to_dict()
        spec["data"]["path"] = data_path
        return {
            "version": VERSION,
            "spec": spec,
            "gen": state.gen.to_dict(),
            "code_override": state.code_override,
            "project_dir": str(state.project_dir),
            "project_file": str(state.project_file) if getattr(state, "project_file", None) else None,
            "experiment_file": str(state.experiment_file) if getattr(state, "experiment_file", None) else None,
            "view": getattr(state, "view", None),  # the builder view shown last (data, cov, train, ...)
            "temp_data": state.temp_data,
            "has_data": state.df is not None,
            "run": run,
            "fold_runs": folds,
            "recent_runs": [r for r in getattr(state, "recent_runs", []) if not state.in_temp(r.get("path", ""))],
        }

    def save(self, state: "AppState", force: bool = False) -> bool:
        """Write the session if anything changed since the last save. Returns True when it wrote."""
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            snap = self.snapshot(state)
            if state.df is not None and (force or id(state.df) != self._saved_df_id or not self.data_path.exists()):
                _write_atomic(self.data_path, lambda p: state.df.to_pickle(p))
                self._saved_df_id = id(state.df)
            elif state.df is None:
                self.data_path.unlink(missing_ok=True)
                self._saved_df_id = None
            text = json.dumps(snap, indent=2)
            if not force and text == self._last_json:
                return False
            snap["saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _write_atomic(self.json_path, lambda p: p.write_text(json.dumps(snap, indent=2), encoding="utf-8"))
            self._last_json = text
            self._prune_runs(snap)
            return True
        except Exception as exc:  # noqa: BLE001  (autosave must never break the app)
            print(f"[gpplus-gui] could not save the session: {exc}")
            return False

    def _prune_runs(self, snap: dict) -> None:
        if not self.runs_dir.exists():
            return
        keep = {Path(p).resolve() for p in [snap["run"], *snap["fold_runs"]] if p}
        for p in self.runs_dir.iterdir():
            if p.resolve() not in keep:
                p.unlink(missing_ok=True)

    # ---- restore ----------------------------------------------------------------------
    def restore(self, state: "AppState", project_dir: bool = True) -> list[str]:
        """Load the last session into ``state``. Returns notes on anything that could not come back."""
        from .spec import ModelSpec
        from .synthetic import GenSpec

        notes: list[str] = []
        snap = json.loads(self.json_path.read_text(encoding="utf-8"))
        spec = ModelSpec.from_dict(snap["spec"])
        df = None
        if snap.get("has_data"):
            try:
                df = pd.read_pickle(self.data_path)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"the data table could not be read ({exc})")
                if spec.data.path and Path(spec.data.path).exists():
                    from .data import load_table

                    df = load_table(spec.data.path, sheet=spec.data.sheet, header_row=spec.data.header_row)
        if spec.data.path and not Path(spec.data.path).exists():
            notes.append(f"{spec.data.path} no longer exists; using the saved copy of the table")
            spec.data.path = None
        state.df = df
        state.spec = spec
        try:
            state.ensure_folds()
        except ValueError as exc:
            notes.append(f"the train/test folds could not be rebuilt ({exc})")
        try:
            state.gen = GenSpec(**snap.get("gen", {}))
        except TypeError:
            pass
        state.code_override = snap.get("code_override")
        state.temp_data = bool(snap.get("temp_data", False))
        if project_dir and snap.get("project_dir"):
            state.project_dir = Path(snap["project_dir"])
        ef = snap.get("experiment_file")
        state.experiment_file = Path(ef) if ef and Path(ef).exists() else None
        state.view = snap.get("view")
        pf = snap.get("project_file")
        state.project_file = Path(pf) if pf and Path(pf).exists() else None
        run = snap.get("run")
        state.run_path = Path(run) if run and Path(run).exists() else None
        if run and state.run_path is None:
            notes.append(f"the run file {Path(run).name} is gone")
        state.fold_runs = [Path(p) for p in snap.get("fold_runs", []) if Path(p).exists()]
        state.recent_runs = [r for r in snap.get("recent_runs", []) if isinstance(r, dict)
                             and r.get("path") and Path(r["path"]).exists()]
        self._saved_df_id = id(df) if df is not None else None
        self._last_json = None
        state.changed()
        return notes

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)
        self._last_json, self._saved_df_id = None, None
