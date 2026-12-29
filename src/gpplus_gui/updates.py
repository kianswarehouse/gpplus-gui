"""Is the running app still the code on disk? The "!" badge on the Restart button.

At start the app notes, for its own checkout and for the GP+ it imports: the git branch and commit (read from
``.git`` directly, no git process) and a fingerprint of the package's ``.py`` files (count, newest change, total
size; only ``stat`` calls). ``check`` compares the disk with that every half minute: a new commit or an edited file
means a Restart would load newer code.

``remote_status`` asks GitHub (or whatever the branch's upstream is) for the upstream branch's commit with
``git ls-remote``: read only, nothing is fetched, pulled or changed. Branches without an upstream (a local dev
branch) are skipped quietly.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _flags() -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


def find_repo(path) -> Optional[Path]:
    """The work tree root above ``path`` (a folder or a .git file of a worktree), or None."""
    p = Path(path).resolve()
    for d in [p, *p.parents]:
        if (d / ".git").exists():
            return d
    return None


def git_dirs(root: Path) -> tuple[Path, Path]:
    """(git dir with this work tree's HEAD, common dir with refs and config); handles linked worktrees."""
    dot = Path(root) / ".git"
    if dot.is_dir():
        return dot, dot
    text = dot.read_text(encoding="utf-8", errors="replace").strip()
    gitdir = Path(text.split(":", 1)[1].strip()) if text.startswith("gitdir:") else dot
    if not gitdir.is_absolute():
        gitdir = (Path(root) / gitdir).resolve()
    common = gitdir
    if (gitdir / "commondir").exists():
        c = Path((gitdir / "commondir").read_text(encoding="utf-8").strip())
        common = c if c.is_absolute() else (gitdir / c).resolve()
    return gitdir, common


def _ref(common: Path, ref: str) -> Optional[str]:
    f = common / ref
    if f.is_file():
        return f.read_text(encoding="utf-8").strip() or None
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split(" ", 1)
            if len(parts) == 2 and parts[1] == ref and not line.startswith(("#", "^")):
                return parts[0]
    return None


def read_head(root: Path) -> tuple[Optional[str], Optional[str]]:
    """(branch or None when detached, commit sha) of a work tree, from the files in .git."""
    try:
        gitdir, common = git_dirs(root)
        head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            sha = _ref(gitdir, ref) or _ref(common, ref)
            return ref.rsplit("refs/heads/", 1)[-1], sha
        return None, head
    except OSError:
        return None, None


def fingerprint(package_dir) -> tuple[int, int, int]:
    """(number of .py files, newest modification time in ns, total size) of a package folder."""
    n = newest = size = 0
    for p in Path(package_dir).rglob("*.py"):
        try:
            st = p.stat()
        except OSError:
            continue
        n += 1
        newest = max(newest, st.st_mtime_ns)
        size += st.st_size
    return n, newest, size


@dataclass
class Snapshot:
    """What was loaded: one package, its checkout's branch and commit, and its source fingerprint."""

    label: str
    package_dir: Path
    root: Optional[Path]
    branch: Optional[str]
    commit: Optional[str]
    files: tuple
    reported: set = field(default_factory=set)

    @classmethod
    def take(cls, label: str, package_dir) -> "Snapshot":
        package_dir = Path(package_dir)
        root = find_repo(package_dir)
        branch, commit = read_head(root) if root else (None, None)
        return cls(label, package_dir, root, branch, commit, fingerprint(package_dir))


def check(snap: Snapshot) -> Optional[dict]:
    """None while the disk matches what was loaded, else what changed (commits and / or edited files)."""
    branch, commit = read_head(snap.root) if snap.root else (None, None)
    files = fingerprint(snap.package_dir)
    moved = commit is not None and snap.commit is not None and commit != snap.commit
    edited = files != snap.files
    if not moved and not edited and branch == snap.branch:
        return None
    out = {"label": snap.label, "branch": branch, "old_branch": snap.branch, "old": snap.commit, "new": commit,
           "moved": moved, "edited": edited, "commits": []}
    if moved:
        out["commits"] = commit_subjects(snap.root, snap.commit, commit)
    return out


def commit_subjects(root: Path, old: str, new: str, limit: int = 8) -> list[str]:
    """'abc1234 subject' lines of old..new (one git call, only after a change was seen)."""
    try:
        out = subprocess.run(["git", "-C", str(root), "log", "--oneline", f"-{limit}", f"{old}..{new}"],
                             capture_output=True, text=True, timeout=10, **_flags())
        return [line for line in out.stdout.splitlines() if line.strip()] if out.returncode == 0 else []
    except Exception:  # noqa: BLE001
        return []


def describe(change: dict) -> str:
    """One paragraph for the badge's tooltip."""
    s = change["label"]
    parts = []
    if change["moved"]:
        n = len(change["commits"])
        what = f"{n} new commit{'s' if n != 1 else ''}" if n else "a different commit"
        parts.append(f"{s}: {what} on {change['branch'] or 'a detached HEAD'} since this build "
                     f"({(change['old'] or '?')[:7]} → {(change['new'] or '?')[:7]})"
                     + (": " + "; ".join(c.split(" ", 1)[-1] for c in change["commits"][:4]) if n else ""))
    elif change["branch"] != change["old_branch"]:
        parts.append(f"{s}: switched from {change['old_branch']} to {change['branch']}")
    if change["edited"]:
        parts.append(f"{s}: source files changed on disk")
    return ". ".join(parts) + "."


# ---------------------------------------------------------------------------- remote (read only)
def upstream(root: Path, branch: Optional[str]) -> Optional[tuple[str, str]]:
    """(remote name, remote ref) the branch tracks, from .git/config; None without an upstream."""
    if not branch:
        return None
    try:
        _, common = git_dirs(root)
        text = (common / "config").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    section, remote, merge = None, None, None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("["):
            section = line
            continue
        if section == f'[branch "{branch}"]' and "=" in line:
            k, v = (x.strip() for x in line.split("=", 1))
            if k == "remote":
                remote = v
            elif k == "merge":
                merge = v
    return (remote, merge) if remote and merge else None


def remote_status(snap: Snapshot, timeout: float = 20.0) -> Optional[dict]:
    """Ask the upstream for its commit of the tracked branch (git ls-remote; nothing is fetched).

    Returns None when there is nothing to say (no git, no upstream, no network, or up to date), else
    ``{"remote": "origin/main", "remote_commit": sha, "local": sha}`` when the upstream has a commit this
    checkout does not have."""
    if snap.root is None:
        return None
    branch, local = read_head(snap.root)
    up = upstream(snap.root, branch)
    if up is None or local is None:
        return None
    remote, merge = up
    try:
        out = subprocess.run(["git", "-C", str(snap.root), "ls-remote", remote, merge], capture_output=True,
                             text=True, timeout=timeout, env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), **_flags())
    except Exception:  # noqa: BLE001  (no git, or offline)
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    sha = out.stdout.split()[0]
    if sha == local or _have_ancestor(snap.root, sha, local):
        return None  # up to date, or this checkout is ahead
    return {"label": snap.label, "remote": f"{remote}/{merge.rsplit('refs/heads/', 1)[-1]}", "remote_commit": sha,
            "local": local}


def _have_ancestor(root: Path, sha: str, local: str) -> bool:
    """True when ``sha`` is already in this checkout's history (so the upstream is not ahead)."""
    try:
        out = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", sha, local],
                             capture_output=True, text=True, timeout=10, **_flags())
        return out.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def gpplus_dir() -> Optional[Path]:
    """The folder of the GP+ package Python would import, found without importing it."""
    try:
        import importlib.util

        spec = importlib.util.find_spec("gpplus")
        return Path(spec.origin).parent if spec and spec.origin else None
    except Exception:  # noqa: BLE001
        return None


SNAPSHOTS: list[Snapshot] = []


def take_snapshots() -> list[Snapshot]:
    """Note what this process loaded (called once when the app starts)."""
    if not SNAPSHOTS:
        SNAPSHOTS.append(Snapshot.take("GP+ GUI", Path(__file__).resolve().parent))
        gp = gpplus_dir()
        if gp is not None:
            SNAPSHOTS.append(Snapshot.take("GP+", gp))
    return SNAPSHOTS
