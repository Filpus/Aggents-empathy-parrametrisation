"""Which code produced a run: code_version.json in the run directory (v9.0).

Without it, runs made on different commits (e.g. before and after a prompt change)
can only be told apart by date. Git is optional: without it the commits are None.
"""

import datetime
import json
import os
import platform
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _git(args, cwd):
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def repo_state(path):
    """(commit, dirty) of the git checkout at `path`; (None, None) without git."""
    commit = _git(["rev-parse", "HEAD"], path)
    if commit is None:
        return None, None
    status = _git(["status", "--porcelain", "--untracked-files=no"], path)
    return commit, (bool(status) if status is not None else None)


def code_version_record(code_version, repo_root=REPO_ROOT):
    commit, dirty = repo_state(repo_root)
    pf_commit, pf_dirty = repo_state(os.path.join(repo_root, "pathfinder"))
    return {
        "code_version": code_version,
        "repo_commit": commit,
        "repo_dirty": dirty,
        "pathfinder_commit": pf_commit,
        "pathfinder_dirty": pf_dirty,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def write_code_version(experiment_storage, code_version, repo_root=REPO_ROOT):
    """Write code_version.json into the run directory; returns the record."""
    record = code_version_record(code_version, repo_root)
    os.makedirs(experiment_storage, exist_ok=True)
    with open(
        os.path.join(experiment_storage, "code_version.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(record, f, indent=2)
    return record
