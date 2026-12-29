"""One copy of every builder run, so every entry of the Runs menu can be reopened.

The script always writes ``<name>.gprun`` (or ``<name>_fold<k>.gprun``) in the project folder, so the
next run with the same model name replaces it. After each run the GUI copies those files to
``<project>/runs/<name>/<name>_<YYYYmmdd-HHMMSS>[_fold<k>].gprun``: the script, its exports and the
latest run file stay where they always were, and the copies keep the history.
"""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import Iterable, Optional

from .runfile import SUFFIX, fold_of

FOLDER = "runs"


def folder(out_dir: Path, name: str) -> Path:
    return Path(out_dir) / FOLDER / name


def group_of(path: Path) -> str:
    """The run a file belongs to: its name without the fold part ('my_gp_20261218-101500')."""
    stem = Path(path).name[: -len(SUFFIX)] if Path(path).name.endswith(SUFFIX) else Path(path).stem
    return re.sub(r"_fold\d+$", "", stem)


def archive(paths: Iterable[Path], out_dir: Path, name: str, stamp: Optional[str] = None) -> list[Path]:
    """Copy one run's files (one per fold) into the archive under one new time stamp. Returns the copies."""
    paths = [Path(p) for p in paths]
    target_dir = folder(out_dir, name)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    base, n = f"{name}_{stamp}", 2
    while any(p.name.startswith(base + "_fold") or p.name == base + SUFFIX for p in target_dir.iterdir()):
        base, n = f"{name}_{stamp}-{n}", n + 1  # two runs within one second
    out = []
    for p in paths:
        k = fold_of(p)
        target = target_dir / (base + (f"_fold{k}" if k is not None else "") + SUFFIX)
        shutil.copy2(p, target)
        out.append(target)
    return out


def runs(out_dir: Path, name: str) -> list[list[Path]]:
    """The archived runs of a model, oldest first, each as its files (folds in order)."""
    d = folder(out_dir, name)
    if not d.is_dir():
        return []
    groups: dict[str, list[Path]] = {}
    for p in d.glob(f"*{SUFFIX}"):
        groups.setdefault(group_of(p), []).append(p)
    ordered = sorted(groups.values(), key=lambda g: (min(p.stat().st_mtime for p in g), group_of(g[0])))
    return [sorted(g, key=lambda p: fold_of(p) or 0) for g in ordered]


def prune(out_dir: Path, name: str, keep: int) -> list[Path]:
    """Delete the oldest archived runs of a model beyond ``keep`` (0 keeps all). Returns the deleted files."""
    if keep <= 0:
        return []
    gone = []
    for group in runs(out_dir, name)[:-keep]:
        gone += delete(group)
    return gone


def delete(paths: Iterable[Path]) -> list[Path]:
    """Delete run files (missing ones are skipped). Returns the files deleted."""
    gone = []
    for p in paths:
        p = Path(p)
        if p.exists():
            p.unlink()
            gone.append(p)
    return gone


def is_archived(path: Path) -> bool:
    """True for a copy in a runs/<name>/ folder (deleting it never touches the script's own files)."""
    p = Path(path)
    return p.parent.parent.name == FOLDER
