"""Export, import and reset the GUI's own settings (one zip of the small JSON files in the settings folder).

Importing or resetting first moves the current files into ``<settings folder>/backup_<time>/``, so nothing is
lost; the app then reloads to use them.
"""

from __future__ import annotations

import datetime as _dt
import shutil
import zipfile
from pathlib import Path
from typing import Optional

from .paths import CONFIG_DIR

FILES = ("settings.json", "ui.json", "training_layout.json", "table_designs.json", "figure_presets.json",
         "hyper_presets.json", "recent.json")
RESET_FILES = ("settings.json", "ui.json", "training_layout.json")  # the look and behaviour; presets are kept


def export_zip(target: Path, folder: Optional[Path] = None) -> Path:
    folder = folder or CONFIG_DIR
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            if (folder / name).exists():
                z.write(folder / name, name)
    return target


def _backup(names, folder: Path) -> Path:
    dest = folder / f"backup_{_dt.datetime.now():%Y%m%d-%H%M%S}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (folder / name).exists():
            shutil.move(str(folder / name), str(dest / name))
    return dest


def import_zip(source: Path, folder: Optional[Path] = None) -> Path:
    """Replace the settings with the zip's (only known file names); returns the backup folder."""
    folder = folder or CONFIG_DIR
    with zipfile.ZipFile(source) as z:
        names = [n for n in z.namelist() if n in FILES]
        if not names:
            raise ValueError(f"{Path(source).name} holds no GP+ GUI settings.")
        backup = _backup(names, folder)
        for n in names:
            (folder / n).write_bytes(z.read(n))
    return backup


def reset(folder: Optional[Path] = None) -> Path:
    """Back to the defaults (settings, layout, Training view layout); presets and recent files stay."""
    folder = folder or CONFIG_DIR
    return _backup(RESET_FILES, folder)
