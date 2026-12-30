"""Where the GUI keeps its own files (settings, session, layouts, presets, recent files, unpacked experiments).

``~/.gpplus_gui`` by default. Set ``GPPLUS_GUI_HOME`` to use another folder, e.g. to run two versions of the GUI
side by side without them sharing (and mixing up) settings and sessions.
"""

from __future__ import annotations

import os
from pathlib import Path


def config_dir() -> Path:
    env = os.environ.get("GPPLUS_GUI_HOME")
    return Path(env).expanduser() if env else Path.home() / ".gpplus_gui"


CONFIG_DIR = config_dir()
