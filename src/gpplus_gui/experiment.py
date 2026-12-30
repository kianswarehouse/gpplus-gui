"""Experiment files (``.gpexp``): one file with everything needed to look at a model again.

An experiment is a plain zip archive holding:

* ``experiment.json``: format and version, name, notes, when and with which GUI it was saved, the full
  model spec (data setup, preprocessing, GP model, trainer settings), the test-problem generator settings,
  facts about the data (rows, columns, original file, SHA-256 of the saved copy) and which run files belong to it.
* ``data.csv``: the table the model was built from, exactly as the GUI had it loaded.
* ``runs/*.gprun``: the trained model(s) with their training history (empty when it was never trained):
  the run the Training view showed and, after a multi-fold run, every fold's run.

Opening one restores the builder and shows the saved results in the Training view, without retraining.
The data and the runs are unpacked to ``~/.gpplus_gui/experiments_open/<name>_<id>/``; the experiment
file itself is never changed by opening it.

Only the standard library, numpy and pandas are needed to read one::

    from gpplus_gui.experiment import read_info, unpack
    info = read_info("wing_rbf.gpexp")          # the json part
    folder = unpack("wing_rbf.gpexp")           # data.csv + runs/ on disk

:class:`ExperimentStore` is the experiments folder the manager shows (list, rename, duplicate, delete, import).
Deleting moves the file into the folder's ``.trash`` subfolder, so it can be restored by hand.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

from .paths import CONFIG_DIR
from typing import TYPE_CHECKING, Optional, Union

if TYPE_CHECKING:  # pragma: no cover
    from .state import AppState

FORMAT = "gpplus-experiment"
FORMAT_VERSION = 1
SUFFIX = ".gpexp"
PathLike = Union[str, Path]


def _open_root() -> Path:
    return CONFIG_DIR / "experiments_open"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _with_suffix(path: PathLike) -> Path:
    path = Path(path)
    return path if path.name.endswith(SUFFIX) else path.with_name(path.name + SUFFIX)


def _run_summary(run_path: Path) -> dict:
    """Test metrics and restart count of a run file, for the manager's table (empty if it cannot be read)."""
    try:
        from .runfile import GPRun

        run = GPRun(run_path)
        test = (run.manifest.get("test") or {})
        metrics = test.get("metrics") or {}
        if not metrics and run.restarts:
            sel = run.restarts[run.selected] if run.selected is not None else {}
            metrics = {k[5:]: v for k, v in sel.items() if isinstance(k, str) and k.startswith("test_")}
        out = {"restarts": len(run.restarts), "metrics": {k: v for k, v in metrics.items()
                                                           if isinstance(v, (int, float)) or v is None}}
        if run.is_multi_output:  # the metrics above are the outputs' means; each output's own are kept too
            out["outputs"] = run.outputs
            out["metrics_per_output"] = {n: {k: v for k, v in m.items() if isinstance(v, (int, float)) or v is None}
                                         for n, m in zip(run.outputs, test.get("metrics_per_output") or [])}
        return out
    except Exception:  # noqa: BLE001
        return {}


def is_unpacked(path: PathLike, root: Optional[Path] = None) -> bool:
    """True for a file inside the folder experiments are unpacked to (a project must not point there)."""
    try:
        return (root or _open_root()).resolve() in Path(path).resolve().parents
    except OSError:
        return False


def save_experiment(path: PathLike, state: "AppState", notes: str = "", name: Optional[str] = None) -> Path:
    """Write the current builder state, its data and its shown run(s) to ``path`` (``.gpexp`` added if missing)."""
    from . import __version__

    path = _with_suffix(path)
    spec = state.spec.to_dict()
    original_data = spec["data"].get("path")
    data_bytes = None
    data_info: dict = {"file": None, "original_path": original_data}
    if state.df is not None:
        buf = io.StringIO()
        state.df.to_csv(buf, index=False)
        data_bytes = buf.getvalue().encode("utf-8")
        data_info.update(file="data.csv", rows=int(state.df.shape[0]), columns=[str(c) for c in state.df.columns],
                         sha256=_sha256(data_bytes))
    run_files: list[Path] = []
    folds = [Path(p) for p in (state.fold_runs or []) if Path(p).exists()]
    shown = Path(state.run_path) if state.run_path and Path(state.run_path).exists() else None
    if shown is not None:
        run_files.append(shown)
    for f in folds:
        if all(f.resolve() != r.resolve() for r in run_files):
            run_files.append(f)
    names: list[str] = []
    for f in run_files:  # unique member names
        n, k = f.name, 2
        while n in names:
            n = f"{f.stem}_{k}{f.suffix}"
            k += 1
        names.append(n)
    member = {f.resolve(): f"runs/{n}" for f, n in zip(run_files, names)}
    info = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "name": name or state.spec.name,
        "notes": notes,
        "saved_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "gui_version": __version__,
        "spec": spec,
        "gen": state.gen.to_dict() if getattr(state, "gen", None) is not None else {},
        "data": data_info,
        "runs": {
            "shown": member[shown.resolve()] if shown is not None else None,
            "folds": [member[f.resolve()] for f in folds],
            "summary": _run_summary(shown) if shown is not None else {},
        },
        "trained": shown is not None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("experiment.json", json.dumps(info, indent=2, default=str))
        if data_bytes is not None:
            z.writestr("data.csv", data_bytes)
        for f in run_files:
            z.write(f, member[f.resolve()], compress_type=zipfile.ZIP_STORED)  # .gprun is already a zip
    tmp.replace(path)
    return path


def read_info(path: PathLike) -> dict:
    """The ``experiment.json`` of an experiment file (checks the format)."""
    with zipfile.ZipFile(path) as z:
        info = json.loads(z.read("experiment.json").decode("utf-8"))
    if info.get("format") != FORMAT:
        raise ValueError(f"{Path(path).name} is not a GP+ GUI experiment file.")
    if int(info.get("version", 0)) > FORMAT_VERSION:
        raise ValueError(f"{Path(path).name} is experiment format {info['version']}; this GUI reads up to "
                         f"{FORMAT_VERSION}. Update the GUI to open it.")
    return info


def unpack(path: PathLike, root: Optional[Path] = None) -> Path:
    """Unpack the data and runs to a folder of their own (same file contents: same folder) and return it."""
    path = Path(path)
    raw = path.read_bytes()
    folder = (root or _open_root()) / f"{path.name[: -len(SUFFIX)] if path.name.endswith(SUFFIX) else path.stem}" \
                                      f"_{_sha256(raw)[:10]}"
    if not (folder / "experiment.json").exists():
        tmp = folder.with_name(folder.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for m in z.namelist():
                target = (tmp / m).resolve()
                if tmp.resolve() not in target.parents:  # no member may land outside the folder
                    raise ValueError(f"Unsafe member {m!r} in {path.name}.")
            z.extractall(tmp)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        tmp.rename(folder)
    return folder


def open_experiment(path: PathLike, state: "AppState", root: Optional[Path] = None) -> list[str]:
    """Load an experiment into ``state``: spec, data, generator settings and the saved run(s).

    Returns notes for the log (e.g. the original data file has changed since it was saved)."""
    import pandas as pd

    from .spec import ModelSpec
    from .synthetic import GenSpec

    path = Path(path)
    info = read_info(path)
    folder = unpack(path, root)
    notes: list[str] = []
    spec = ModelSpec.from_dict(dict(info["spec"]))
    data = info.get("data") or {}
    df = None
    if data.get("file"):
        copy = folder / data["file"]
        df = pd.read_csv(copy)
        spec.data.path = str(copy)
        spec.data.sheet, spec.data.header_row = None, 0
        orig = data.get("original_path")
        if orig and Path(orig).exists():
            try:
                buf = io.StringIO()
                from .data import load_table

                d0 = info["spec"]["data"]
                load_table(orig, sheet=d0.get("sheet"), header_row=d0.get("header_row", 0)).to_csv(buf, index=False)
                if _sha256(buf.getvalue().encode("utf-8")) != data.get("sha256"):
                    notes.append(f"{orig} has changed since the experiment was saved; using the saved copy")
            except Exception:  # noqa: BLE001
                pass
    state.df = df
    state.spec = spec
    try:
        state.ensure_folds()
    except ValueError as exc:
        notes.append(f"the train/test folds could not be rebuilt ({exc})")
    try:
        state.gen = GenSpec(**(info.get("gen") or {}))
    except TypeError:
        pass
    state.code_override = None
    runs = info.get("runs") or {}
    shown = runs.get("shown")
    state.run_path = folder / shown if shown and (folder / shown).exists() else None
    state.fold_runs = [folder / f for f in runs.get("folds", []) if (folder / f).exists()]
    state.project_file = None
    state.experiment_file = path.resolve()
    state.changed()
    return notes


def summary_row(path: PathLike) -> dict:
    """One row of the manager's table."""
    path = Path(path)
    row = {"path": str(path), "file": path.name, "name": path.name[: -len(SUFFIX)], "size_kb": path.stat().st_size / 1024,
           "modified": _dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")}
    try:
        info = read_info(path)
    except Exception as exc:  # noqa: BLE001
        row.update(error=str(exc))
        return row
    from .spec import ModelSpec
    from .summary import kernel_text

    try:
        spec = ModelSpec.from_dict(dict(info["spec"]))
        row["model"] = kernel_text(spec) + (f" · {len(spec.outputs)} outputs" if spec.is_multi_output else "")
        row["trainer"] = f"{spec.train.optimizer} · {spec.train.objective} · {spec.train.num_inits} restarts"
    except Exception:  # noqa: BLE001
        row["model"] = "?"
    d = info.get("data") or {}
    row["data"] = f"{d.get('rows', '?')} rows · {len(d.get('columns') or [])} columns" if d.get("file") else "no data"
    row["trained"] = bool(info.get("trained"))
    row["n_folds"] = len((info.get("runs") or {}).get("folds") or [])
    metrics = ((info.get("runs") or {}).get("summary") or {}).get("metrics") or {}
    row["metrics"] = metrics
    row["per_output"] = ((info.get("runs") or {}).get("summary") or {}).get("metrics_per_output") or {}
    row["notes"] = info.get("notes", "")
    row["saved_at"] = info.get("saved_at", "")
    return row


class ExperimentStore:
    """The experiments folder: list, rename, duplicate, delete (to ``.trash``) and import experiment files."""

    def __init__(self, folder: PathLike):
        self.folder = Path(folder)

    def list(self) -> list[Path]:
        if not self.folder.is_dir():
            return []
        return sorted(self.folder.glob(f"*{SUFFIX}"), key=lambda p: p.stat().st_mtime, reverse=True)

    def rows(self) -> list[dict]:
        return [summary_row(p) for p in self.list()]

    def _free(self, stem: str) -> Path:
        target, k = self.folder / f"{stem}{SUFFIX}", 2
        while target.exists():
            target = self.folder / f"{stem} ({k}){SUFFIX}"
            k += 1
        return target

    def path_for(self, name: str) -> Path:
        return self.folder / f"{_clean_name(name)}{SUFFIX}"

    def rename(self, path: PathLike, new_name: str) -> Path:
        path = Path(path)
        target = self.folder / f"{_clean_name(new_name)}{SUFFIX}"
        if target.resolve() == path.resolve():
            return path
        if target.exists():
            raise FileExistsError(f"{target.name} already exists.")
        return path.rename(target)

    def duplicate(self, path: PathLike) -> Path:
        path = Path(path)
        target = self._free(f"{path.name[: -len(SUFFIX)]} copy")
        shutil.copy2(path, target)
        return target

    def delete(self, path: PathLike) -> Path:
        """Move to ``.trash`` (with a time stamp); returns where it went."""
        path = Path(path)
        trash = self.folder / ".trash"
        trash.mkdir(parents=True, exist_ok=True)
        target = trash / f"{path.name[: -len(SUFFIX)]}_{_dt.datetime.now():%Y%m%d-%H%M%S}{SUFFIX}"
        return path.rename(target)

    def import_(self, source: PathLike) -> Path:
        source = Path(source)
        read_info(source)  # refuse anything that is not an experiment
        self.folder.mkdir(parents=True, exist_ok=True)
        target = self._free(source.name[: -len(SUFFIX)] if source.name.endswith(SUFFIX) else source.stem)
        shutil.copy2(source, target)
        return target


def _clean_name(name: str) -> str:
    bad = '<>:"/\\|?*'
    out = "".join("_" if c in bad else c for c in str(name)).strip().strip(".")
    if not out:
        raise ValueError("Give the experiment a name.")
    return out
