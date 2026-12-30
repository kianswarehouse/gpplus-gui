"""GP+ GUI: build GPplus Gaussian process models step by step, then run or export the script.

Start it from a terminal with ``gpplus-gui`` (or ``python -m gpplus_gui``), or from a
Python script with ``gpplus_gui.launch(X, y)``.
"""

from __future__ import annotations

from typing import Optional, Sequence

from .spec import ModelSpec

__all__ = ["launch", "ModelSpec"]
__version__ = "0.1.0b1"


def launch(X=None, y=None, *, x_names: Optional[Sequence[str]] = None, y_name: str = "y",
           path: Optional[str] = None, project_dir: Optional[str] = None,
           native: bool = True, port: Optional[int] = None, fresh: bool = False) -> None:
    """Open the GUI, optionally with data already loaded.

    Args:
        X: inputs as a numpy array, torch tensor, list of lists, or pandas DataFrame.
        y: outputs (1D) to add as the column ``y_name``.
        x_names: names for the columns of ``X`` (default x0, x1, ...).
        path: a CSV / Excel / .npy / .npz file to load instead of arrays.
        project_dir: folder where scripts, exports and copies of array data are written.
        native: open in its own window (needs ``pywebview``); False opens a browser tab.
        port: fixed port for the local server.
        fresh: start empty instead of restoring the last session. Passing data (``X`` or ``path``)
            also starts with that data instead of the last session's.

    Note: call this from a script (``python my_script.py``), not from a Jupyter cell.
    """
    import os
    import sys
    from pathlib import Path

    from . import app, pagecommon
    from .__main__ import RESTART_EXIT_CODE, RESUME_ENV
    from .data import frame_from_arrays
    from .settings import SETTINGS

    resumed = os.environ.pop(RESUME_ENV, None) == "1"  # restarted from the app: reopen what was there
    if resumed:
        path, X, fresh = None, None, False
    if (resumed or SETTINGS.restore_session) and not fresh and path is None and X is None and app.SESSION.exists():
        try:
            notes = app.SESSION.restore(app.STATE, project_dir=not project_dir)
            app.RESTORE_NOTES.append("Restarted with the current code." if resumed else
                                     f"Restored the last session from {app.SESSION.dir}"
                                     " (start with --fresh or click New to begin empty).")
            app.RESTORE_NOTES.extend(f"Session: {n}" for n in notes)
        except Exception as exc:  # noqa: BLE001  (a broken session file must not stop the app)
            app.RESTORE_NOTES.append(f"Could not restore the last session: {exc}")
    if project_dir:
        app.STATE.project_dir = Path(project_dir).expanduser().resolve()
    if path is not None:
        app.STATE.load_file(path)
    elif X is not None:
        app.STATE.set_frame(frame_from_arrays(X, y, x_names=x_names, y_name=y_name),
                            output=y_name if y is not None else None)
    try:
        app.run_app(native=native, port=port, show=not (resumed and not native))  # a browser tab reconnects by itself
    except Exception:  # noqa: BLE001
        if not pagecommon.RESTART_REQUESTED:
            raise
        # The session was saved before the restart began: a failure while closing must not stop it.
        import traceback
        traceback.print_exc()
        print("[gpplus-gui] The server failed while closing; restarting anyway.", flush=True)
    if pagecommon.RESTART_REQUESTED:
        sys.exit(RESTART_EXIT_CODE)
