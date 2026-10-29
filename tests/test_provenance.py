"""Git provenance and the clean-tree rule (Phase 0.3)."""

import json
import subprocess

import pytest

from eegrel.provenance import DirtyTreeError, git_state, require_clean_tree, write_manifest


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / ".gitignore").write_text("results/\n")
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_clean_tree_returns_commit(repo):
    g = require_clean_tree(repo)
    assert len(g["commit"]) == 40 and g["dirty"] is False


def test_modified_file_is_dirty(repo):
    (repo / "a.py").write_text("x = 2\n")
    with pytest.raises(DirtyTreeError, match="a.py"):
        require_clean_tree(repo)


def test_untracked_file_is_dirty_but_ignored_is_not(repo):
    (repo / "results").mkdir()
    (repo / "results" / "big.npz").write_text("ignored")
    assert git_state(repo)["dirty"] is False
    (repo / "new.json").write_text("{}")
    assert git_state(repo)["dirty"] is True and "new.json" in git_state(repo)["dirty_files"]


def test_not_a_repo(tmp_path):
    assert git_state(tmp_path / "nowhere")["commit"] is None
    with pytest.raises(DirtyTreeError, match="not a git repository"):
        require_clean_tree(tmp_path / "nowhere")


def test_manifest_records_git_and_environment(tmp_path):
    p = write_manifest(tmp_path, "test", {"x": 1})
    m = json.loads(p.read_text())
    assert "git" in m and "environment" in m and "git_commit" in m
    assert set(m["git"]) == {"commit", "short", "dirty"}
