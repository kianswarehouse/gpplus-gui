"""Everything the app knows right now: the loaded table, the spec, and the script."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from . import codegen
from .synthetic import GenSpec
from .data import Design, build_design, default_variables, load_table, split_folds
from .folds import FoldSpec, add_column, free_column_name
from .preprocess import Prepared, prepare
from .spec import ModelSpec


class AppState:
    def __init__(self, project_dir: Optional[Path] = None):
        self.df: Optional[pd.DataFrame] = None
        self.spec = ModelSpec()
        self.project_dir = Path(project_dir or Path.cwd() / "gpplus_gui_projects").resolve()
        self.code_override: Optional[str] = None  # set when the user edits the script by hand
        self._listeners: list[Callable[[], None]] = []
        self._cache: dict = {}
        self.temp_data = False  # write run outputs to a temp folder, deleted unless the user keeps them
        self._temp_dir: Optional[Path] = None
        self.gen = GenSpec()  # the "generate a test problem" settings
        self.run_path: Optional[Path] = None  # the .gprun the Training tab shows
        self.fold_runs: list[Path] = []  # run files of the last multi-fold run
        self.recent_runs: list[dict] = []  # summary.run_record of the last runs, newest first (the Runs menu)
        self.project_file: Optional[Path] = None  # the .gpplus.json last opened or saved (Save writes here)
        self.experiment_file: Optional[Path] = None  # the .gpexp last opened or saved (Experiments)
        self.view: Optional[str] = None  # the builder view shown last (restored with the session)

    def problems(self) -> list[str]:
        """What stops a run, in plain words: the spec's problems plus the data's (too few rows, a text output)."""
        if self.df is None:
            return ["Load or generate data (1. Data > Load)."]
        if len(self.df) < 3:
            return [f"The data has only {len(self.df)} row(s); a GP needs at least 3 (2 to train, 1 to test)."]
        out = list(self.spec.problems())
        if not out:
            try:
                self.design()
            except Exception as exc:  # noqa: BLE001  (any data problem stops the run with its message)
                out.append(str(exc) or type(exc).__name__)
        return out

    # ---- change notification -------------------------------------------------
    def on_change(self, fn: Callable[[], None]) -> None:
        self._listeners.append(fn)

    def changed(self) -> None:
        self._cache.clear()
        self.detect_folds()
        for fn in list(self._listeners):
            try:
                fn()
            except RuntimeError as exc:  # a closed browser tab left its page behind: forget it
                if "client this element belongs to has been deleted" not in str(exc):
                    raise
                self._listeners.remove(fn)

    # ---- data ------------------------------------------------------------------
    def load_file(self, path: str, sheet: Optional[str] = None, header_row: int = 0) -> None:
        df = load_table(path, sheet=sheet, header_row=header_row)
        self.spec.data.generator = None  # set again by the caller when the file was generated
        self.set_frame(df, path=str(Path(path).resolve()), sheet=sheet, header_row=header_row)

    def set_frame(self, df: pd.DataFrame, path: Optional[str] = None, sheet: Optional[str] = None,
                  header_row: int = 0, output: Optional[str] = None, keep_roles: bool = False) -> None:
        old_roles = {v.name: v.role for v in self.spec.variables} if keep_roles else {}
        self.df = df
        self.spec.data.folds = None  # folds belong to one table
        self.spec.data.path = path
        self.spec.data.sheet = sheet
        self.spec.data.header_row = header_row
        self.spec.variables = default_variables(df, output=output)
        for v in self.spec.variables:
            if v.name in old_roles:
                v.role = old_roles[v.name]
        self.detect_folds()
        self.changed()

    def detect_folds(self) -> None:
        """Count the training folds in the train/test label column (train_1, train_2, ...)."""
        pp = self.spec.preprocess
        col = self.spec.split_column
        folds = split_folds(self.df[col]) if (self.df is not None and col in self.df.columns) else []
        pp.n_folds = len(folds)
        if folds and pp.train_fold not in folds:
            pp.train_fold = folds[0]

    # ---- folds added to the table (imported data) ------------------------------------
    @property
    def fold_spec(self) -> Optional[FoldSpec]:
        """The added test set + folds, while its label column is the one the model uses."""
        fs = FoldSpec.from_dict(self.spec.data.folds)
        return fs if fs is not None and self.spec.split_column == fs.column else None

    @property
    def file_split_column(self) -> Optional[str]:
        """The train/test label column in use when it came with the data (not one added here)."""
        col = self.spec.split_column
        fs = FoldSpec.from_dict(self.spec.data.folds)
        return col if col is not None and (fs is None or col != fs.column) else None

    def set_folds(self, fs: Optional[FoldSpec]) -> None:
        """Add (or replace) the label column made by ``fs``, or remove it with None.

        The column lives only in memory: the spec keeps the settings, and the exported
        script rebuilds the same labels, so the data file is never changed.
        """
        if self.df is None:
            raise ValueError("Load a dataset first.")
        old = FoldSpec.from_dict(self.spec.data.folds)
        df = self.df
        if old is not None and old.column in df.columns:
            df = df.drop(columns=[old.column])
            if fs is None:
                self.spec.variables = [v for v in self.spec.variables if v.name != old.column]
        if fs is None:
            self.spec.data.folds = None
            self.df = df
            self.changed()
            return
        fs.column = old.column if old is not None else free_column_name(df, fs.column)
        df = add_column(df, fs)  # raises (and changes nothing) when the table is too small
        if old is not None and old.column != fs.column:
            self.spec.variables = [v for v in self.spec.variables if v.name != old.column]
        if all(v.name != fs.column for v in self.spec.variables):
            from .spec import VariableSpec

            self.spec.variables.append(VariableSpec(fs.column, "ignore"))
        self.df = df
        self.spec.data.folds = fs.to_dict()
        self.spec.set_role(fs.column, "split")
        self.changed()

    def ensure_folds(self) -> None:
        """Rebuild the added label column after the table was read again (project or session reopened)."""
        fs = FoldSpec.from_dict(self.spec.data.folds)
        if fs is not None and self.df is not None and fs.column not in self.df.columns:
            self.df = add_column(self.df, fs)

    def open_project(self, path: str) -> None:
        spec = ModelSpec.load(path)
        self.project_file = Path(path).resolve()
        roles = {v.name: v.role for v in spec.variables}
        if spec.data.path and Path(spec.data.path).exists():
            df = load_table(spec.data.path, sheet=spec.data.sheet, header_row=spec.data.header_row)
            self.df = df
        self.spec = spec
        self.ensure_folds()
        if self.df is not None:
            missing = [c for c in roles if c not in self.df.columns]
            if missing:
                raise ValueError(f"Columns {missing} from the project are not in the data file.")
        self.code_override = None
        self.changed()

    # ---- derived arrays (cached until the next change) ---------------------------
    def design(self) -> Design:
        if "design" not in self._cache:
            if self.df is None:
                raise ValueError("Load a dataset first.")
            self._cache["design"] = build_design(self.df, self.spec)
        return self._cache["design"]

    def prepared(self) -> Prepared:
        if "prepared" not in self._cache:
            self._cache["prepared"] = prepare(self.design(), self.spec.preprocess, self.spec.continuous, self.spec.output)
        return self._cache["prepared"]

    # ---- output folder (project folder, or a temp folder) ---------------------
    @property
    def out_dir(self) -> Path:
        """Where scripts, run files and generated data are written."""
        if not self.temp_data:
            return self.project_dir
        if self._temp_dir is None or not self._temp_dir.exists():
            self._temp_dir = Path(tempfile.mkdtemp(prefix="gpplus_gui_"))
        return self._temp_dir

    @property
    def temp_dir(self) -> Optional[Path]:
        return self._temp_dir if self._temp_dir is not None and self._temp_dir.exists() else None

    def in_temp(self, path) -> bool:
        t = self.temp_dir
        return bool(t and path) and Path(path).resolve().is_relative_to(t.resolve())

    def temp_files(self) -> list[Path]:
        t = self.temp_dir
        return sorted(p for p in t.rglob("*") if p.is_file()) if t else []

    def keep_temp(self) -> list[Path]:
        """Move everything in the temp folder into the project folder (same layout). Returns the new paths."""
        t, moved = self.temp_dir, []
        if t is None:
            return moved
        for p in self.temp_files():
            target = self.project_dir / p.relative_to(t)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(target))
            if self.spec.data.path and Path(self.spec.data.path).resolve() == p.resolve():
                self.spec.data.path = str(target)
            if self.run_path and Path(self.run_path).resolve() == p.resolve():
                self.run_path = target
            self.fold_runs = [target if f.resolve() == p.resolve() else f for f in self.fold_runs]
            moved.append(target)
        return moved

    def discard_temp(self) -> list[Path]:
        """Delete the temp folder's files, except the dataset that is loaded right now. Returns what was deleted."""
        keep = Path(self.spec.data.path).resolve() if self.spec.data.path else None
        gone = [p for p in self.temp_files() if p.resolve() != keep]
        for p in gone:
            p.unlink(missing_ok=True)
        return gone

    def cleanup_temp(self) -> None:
        """Remove the temp folder and everything in it (when the app closes)."""
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    # ---- script ------------------------------------------------------------------
    @property
    def script_path(self) -> Path:
        return self.out_dir / f"{self.spec.name}.py"

    def data_path_for_script(self) -> str:
        """The data file the script reads; arrays passed from Python are saved as CSV first."""
        if self.spec.data.path:
            return self.spec.data.path
        if self.df is None:
            raise ValueError("Load a dataset first.")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{self.spec.name}_data.csv"
        self.df.to_csv(path, index=False)
        return str(path)

    def generated_script(self) -> str:
        path = self.spec.data.path or str(self.out_dir / f"{self.spec.name}_data.csv")
        return codegen.generate_script(self.spec, data_path=path)

    def script(self) -> str:
        return self.code_override if self.code_override is not None else self.generated_script()

    def write_script(self) -> Path:
        """Save the current script (generated or hand-edited) into the project folder."""
        self.data_path_for_script()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.script_path.write_text(self.script(), encoding="utf-8")
        return self.script_path
