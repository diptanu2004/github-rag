"""FIND-001: user-supplied subdir must stay inside the repo."""
import pytest

from backend.app.services.path_safety import (
    UnsafePathError,
    check_repo_id,
    is_within,
    normalize_subdir,
    resolve_subdir,
)
from conftest import make_dir_link


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("", ""),
        (None, ""),
        ("   ", ""),
        ("fastapi", "fastapi"),  # the existing registered subdir keeps its repo_id
        ("docs/en/", "docs/en"),
        ("docs\\en", "docs/en"),
        ("./src//pkg", "src/pkg"),
        ("..foo/bar..", "..foo/bar.."),  # dots inside a name are fine
    ],
)
def test_normalize_subdir_accepts_relative_paths(raw, expected):
    assert normalize_subdir(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "/etc",
        "\\Windows",
        "C:\\Windows",
        "C:/Users",
        "C:relative",
        "..",
        "../sibling",
        "src/../../escape",
        "src/..",
        "src\\..\\..",
        "file.txt:stream",
    ],
)
def test_normalize_subdir_rejects_absolute_and_parent_paths(raw):
    with pytest.raises(UnsafePathError):
        normalize_subdir(raw)


def test_resolve_subdir_returns_path_inside_repo(tmp_path):
    (tmp_path / "repo" / "pkg").mkdir(parents=True)
    assert resolve_subdir(tmp_path / "repo", "pkg") == str(tmp_path / "repo" / "pkg")
    assert resolve_subdir(tmp_path / "repo", "") == tmp_path / "repo"


def test_resolve_subdir_rejects_missing_directory(tmp_path):
    (tmp_path / "repo").mkdir()
    with pytest.raises(UnsafePathError, match="does not exist"):
        resolve_subdir(tmp_path / "repo", "nope")


def test_resolve_subdir_rejects_link_pointing_outside(tmp_path):
    repo, outside = tmp_path / "repo", tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()
    make_dir_link(outside, repo / "escape")

    with pytest.raises(UnsafePathError, match="outside"):
        resolve_subdir(repo, "escape")


def test_is_within(tmp_path):
    (tmp_path / "repo" / "a").mkdir(parents=True)
    (tmp_path / "repo-sibling").mkdir()
    assert is_within(tmp_path / "repo", tmp_path / "repo")
    assert is_within(tmp_path / "repo", tmp_path / "repo" / "a")
    assert not is_within(tmp_path / "repo", tmp_path)
    # A shared string prefix is not containment.
    assert not is_within(tmp_path / "repo", tmp_path / "repo-sibling")


@pytest.mark.parametrize("bad", ["", "..", "../../x", "59a6f89d4", "59A6F89D44", "59a6f89d44/..", None])
def test_check_repo_id_rejects_anything_but_generated_ids(bad):
    with pytest.raises(UnsafePathError):
        check_repo_id(bad)


def test_check_repo_id_accepts_generated_id():
    from backend.data.repos.repos_manager import generate_repo_id

    repo_id = generate_repo_id("https://github.com/tiangolo/fastapi.git", "fastapi")
    assert repo_id == "59a6f89d44"  # matches the registered fastapi repo
    assert check_repo_id(repo_id) == repo_id
