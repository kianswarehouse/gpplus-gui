"""The "!" on Restart: change detection in a checkout, and the read-only upstream check (local repos only)."""

import os
import subprocess
import time
from pathlib import Path

import pytest

from gpplus_gui import updates

ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t",
           GIT_COMMITTER_EMAIL="t@example.com")


def git(cwd, *args):
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=ENV)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def _repo(path: Path) -> Path:
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "dev")
    (path / "pkg").mkdir()
    (path / "pkg" / "a.py").write_text("x = 1\n")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "first")
    return path


@pytest.fixture
def repo(tmp_path):
    if subprocess.run(["git", "--version"], capture_output=True).returncode != 0:
        pytest.skip("git not installed")
    return _repo(tmp_path / "repo")


def test_reads_branch_and_commit_without_git(repo):
    branch, sha = updates.read_head(repo)
    assert branch == "dev" and sha == git(repo, "rev-parse", "HEAD")
    git(repo, "pack-refs", "--all")  # refs only in packed-refs now
    assert updates.read_head(repo) == ("dev", sha)
    wt = repo.parent / "wt"
    git(repo, "worktree", "add", "-q", "-b", "other", str(wt))
    assert updates.read_head(wt) == ("other", sha)  # a linked worktree (.git is a file)
    assert updates.find_repo(wt / "pkg") == wt.resolve()


def test_detects_new_commits_and_edited_files(repo):
    snap = updates.Snapshot.take("GP+ GUI", repo / "pkg")
    assert updates.check(snap) is None  # nothing changed
    time.sleep(0.05)
    (repo / "pkg" / "a.py").write_text("x = 2  # edited\n")
    change = updates.check(snap)
    assert change and change["edited"] and not change["moved"]
    assert "source files changed" in updates.describe(change)
    git(repo, "commit", "-qam", "Second: faster kernel")
    change = updates.check(snap)
    assert change["moved"] and change["commits"] and "faster kernel" in change["commits"][0]
    text = updates.describe(change)
    assert "1 new commit on dev" in text and "faster kernel" in text and snap.commit[:7] in text
    fresh = updates.Snapshot.take("GP+ GUI", repo / "pkg")  # what a restart sees: current again
    assert updates.check(fresh) is None


def test_upstream_check_is_read_only(tmp_path, repo):
    bare = tmp_path / "origin.git"
    git(tmp_path, "clone", "-q", "--bare", str(repo), str(bare))
    user = tmp_path / "user"
    git(tmp_path, "clone", "-q", "-b", "dev", str(bare), str(user))
    snap = updates.Snapshot.take("GP+ GUI", user / "pkg")
    assert updates.upstream(user, "dev") == ("origin", "refs/heads/dev")
    assert updates.remote_status(snap) is None  # up to date
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", "-b", "dev", str(bare), str(other))
    (other / "pkg" / "b.py").write_text("y = 1\n")
    git(other, "add", "-A")
    git(other, "commit", "-qm", "upstream change")
    git(other, "push", "-q", "origin", "dev")
    before = git(user, "rev-parse", "HEAD")
    status = updates.remote_status(snap)
    assert status and status["remote"] == "origin/dev" and status["local"] == before
    assert git(user, "rev-parse", "HEAD") == before and not (user / "pkg" / "b.py").exists()  # nothing pulled
    git(user, "pull", "-q")
    assert updates.remote_status(updates.Snapshot.take("GP+ GUI", user / "pkg")) is None
    assert updates.remote_status(updates.Snapshot.take("x", repo / "pkg")) is None  # no upstream: quiet


def test_no_git_folder_is_quiet(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("")
    snap = updates.Snapshot.take("x", tmp_path / "pkg")
    assert snap.root is None or snap.root != tmp_path  # not a checkout (unless tmp is inside one)
    assert updates.remote_status(updates.Snapshot("x", tmp_path, None, None, None, (0, 0, 0))) is None
