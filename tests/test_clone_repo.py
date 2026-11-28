"""FIND-001/002/007: clone location comes from repo_id, and symlinks don't survive checkout."""
import os

import pytest

from backend.app.services import github_service
from backend.app.services.chunking_service import get_all_files
from backend.app.services.path_safety import UnsafePathError
from backend.data.repos.repos_manager import generate_repo_id


@pytest.fixture
def repo_dir(tmp_path, monkeypatch):
    path = tmp_path / "clones"
    monkeypatch.setattr(github_service, "REPO_DIR", str(path))
    return path


def test_clone_goes_into_repo_id_folder(repo_dir, make_source_repo):
    src = make_source_repo("owner/project", {"README.md": "hello"})
    repo_id = generate_repo_id(str(src))

    local = github_service.clone_repo(str(src), repo_id)

    assert local == str(repo_dir / repo_id)
    assert (repo_dir / repo_id / "README.md").read_text() == "hello"


@pytest.mark.parametrize("bad_id", ["..", "../..", "flask", "", "0123456789/.."])
def test_clone_refuses_unsafe_repo_id(repo_dir, bad_id):
    with pytest.raises(UnsafePathError):
        github_service.clone_repo("https://github.com/x/y", bad_id)
    assert not repo_dir.exists()


def test_url_no_longer_chooses_the_folder(repo_dir):
    """A URL ending in '..' used to map to REPO_DIR/.. (the data dir)."""
    repo_id = generate_repo_id("https://github.com/x/..")
    assert github_service.clone_path(repo_id) == os.path.join(str(repo_dir), repo_id)


def test_same_named_repos_do_not_share_a_clone(repo_dir, make_source_repo):
    real = make_source_repo("pallets/flask", {"README.md": "real flask"})
    fake = make_source_repo("attacker/flask", {"README.md": "fake flask"})

    fake_path = github_service.clone_repo(str(fake), generate_repo_id(str(fake)))
    real_path = github_service.clone_repo(str(real), generate_repo_id(str(real)))

    assert fake_path != real_path
    assert open(os.path.join(real_path, "README.md")).read() == "real flask"


def test_existing_clone_is_reused(repo_dir, make_source_repo, monkeypatch):
    src = make_source_repo("owner/project", {"README.md": "hello"})
    repo_id = generate_repo_id(str(src))
    first = github_service.clone_repo(str(src), repo_id)

    def fail(*a, **k):
        raise AssertionError("should not clone again")

    monkeypatch.setattr(github_service.Repo, "clone_from", fail)
    assert github_service.clone_repo(str(src), repo_id) == first


def test_symlinks_are_checked_out_as_plain_files(repo_dir, make_source_repo):
    """A repo carrying `notes.txt -> <file outside>` must not give the indexer a
    way out, whatever the platform's git default for core.symlinks is."""
    src = make_source_repo(
        "owner/evil",
        {"README.md": "hi"},
        symlinks={"notes.txt": "../../../outside/secret.txt", "docs": "/etc"},
    )
    local = github_service.clone_repo(str(src), generate_repo_id(str(src)))

    notes = os.path.join(local, "notes.txt")
    assert not os.path.islink(notes)
    assert open(notes).read() == "../../../outside/secret.txt"
    assert not os.path.islink(os.path.join(local, "docs"))

    # The walker sees only the repo's own files (notes.txt holds just the target string).
    found = sorted(os.path.basename(p) for p in get_all_files(local))
    assert found == ["README.md", "notes.txt"]
