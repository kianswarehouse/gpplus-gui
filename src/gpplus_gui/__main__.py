"""Command line entry point: ``gpplus-gui [data_file] [--browser] [--port N] [--project-dir DIR] [--fresh]``.

The terminal command starts a small supervisor that runs the app in a child process. The app's
Restart button ends that child with ``RESTART_EXIT_CODE``, and the supervisor starts it again, so
code changes are picked up without leaving the terminal. The restarted app reopens the last
session (data, builder settings, Training tab) instead of the data file given on the command line.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

RESTART_EXIT_CODE = 75
CHILD_ENV = "GPPLUS_GUI_CHILD"    # set in the app process when a supervisor can restart it
RESUME_ENV = "GPPLUS_GUI_RESUME"  # set on a restart: reopen the session saved just before


def _supervise(argv: list[str]) -> int:
    """Run the app in a child process, again each time it asks for a restart."""
    env = dict(os.environ, **{CHILD_ENV: "1"})
    env.pop(RESUME_ENV, None)
    cmd = [sys.executable, "-m", "gpplus_gui", *argv]
    while True:
        proc = subprocess.Popen(cmd, env=env)
        while True:
            try:
                rc = proc.wait()
                break
            except KeyboardInterrupt:  # Ctrl+C reaches the app too: let it save and close
                try:
                    rc = proc.wait(timeout=15)
                    break
                except (KeyboardInterrupt, subprocess.TimeoutExpired):
                    proc.kill()
                    return 130
        if rc != RESTART_EXIT_CODE:
            return rc
        print("[gpplus-gui] Restarting with the current code...", flush=True)
        env[RESUME_ENV] = "1"


def main() -> None:
    parser = argparse.ArgumentParser(prog="gpplus-gui", description="Open the GP+ GUI model builder.")
    parser.add_argument("data", nargs="?", help="CSV, Excel, .npy or .npz file to load at start")
    parser.add_argument("--browser", action="store_true", help="open in a browser tab instead of its own window")
    parser.add_argument("--port", type=int, default=None, help="port for the local server")
    parser.add_argument("--project-dir", default=None, help="folder for scripts and exports")
    parser.add_argument("--fresh", action="store_true", help="start empty instead of restoring the last session")
    parser.add_argument("--no-restart", action="store_true",
                        help="run in this process, without the Restart button (no supervisor process)")
    args = parser.parse_args()

    if not args.no_restart and os.environ.get(CHILD_ENV) != "1":
        sys.exit(_supervise(sys.argv[1:]))

    from . import launch

    launch(path=args.data, project_dir=args.project_dir, native=not args.browser, port=args.port,
           fresh=args.fresh)


if __name__ == "__main__":  # also required on Windows for multiprocessing
    main()
