"""FIND-001/002: the file walker only returns real files inside the repo."""
import os

import pytest

from backend.app.services.chunking_service import get_all_files
from backend.app.services.path_safety import UnsafePathError
from conftest import make_dir_link, make_file_link


@pytest.fixture
def layout(tmp_path):
    """repo/ with normal files and an excluded dir, next to a secret outside it."""
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "node_modules").mkdir()
    (repo / "README.md").write_text("# readme")
    (repo / "pkg" / "mod.py").write_text("x = 1")
    (repo / "pkg" / "image.png").write_bytes(b"\x89PNG")
    (repo / "node_modules" / "dep.js").write_text("skip me")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("SECRET")
    return repo, outside


def rel(repo, paths):
    return sorted(os.path.relpath(p, repo).replace("\\", "/") for p in paths)


def test_collects_indexable_files_and_skips_excluded_dirs(layout):
    repo, _ = layout
    assert rel(repo, get_all_files(str(repo))) == ["README.md", "pkg/mod.py"]


def test_subdir_limits_the_scan(layout):
    repo, _ = layout
    assert rel(repo, get_all_files(str(repo), "pkg")) == ["pkg/mod.py"]


@pytest.mark.parametrize("subdir", ["..", "../outside", "pkg/../..", "/", "C:\\"])
def test_traversal_or_absolute_subdir_is_refused(layout, subdir):
    repo, _ = layout
    with pytest.raises(UnsafePathError):
        get_all_files(str(repo), subdir)


def test_absolute_path_to_real_directory_is_refused(layout):
    """The original bug: os.path.join(repo, "/abs/dir") returned /abs/dir."""
    repo, outside = layout
    with pytest.raises(UnsafePathError):
        get_all_files(str(repo), str(outside))


def test_directory_link_to_outside_is_not_walked(layout):
    repo, outside = layout
    make_dir_link(outside, repo / "linked")
    assert "SECRET" not in "".join(get_all_files(str(repo)))
    assert rel(repo, get_all_files(str(repo))) == ["README.md", "pkg/mod.py"]


def test_file_symlink_to_outside_is_skipped(layout):
    repo, outside = layout
    make_file_link(outside / "secret.txt", repo / "notes.txt")
    assert rel(repo, get_all_files(str(repo))) == ["README.md", "pkg/mod.py"]


def test_file_symlink_inside_repo_is_also_skipped(layout):
    """Links are skipped even when harmless; the target is indexed on its own."""
    repo, _ = layout
    make_file_link(repo / "README.md", repo / "README-link.md")
    assert rel(repo, get_all_files(str(repo))) == ["README.md", "pkg/mod.py"]
