import os

import pytest
from git import Repo


def make_dir_link(target, link):
    """Directory symlink, or a junction on Windows when symlinks need admin.
    Skips the test if neither is possible."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
        return
    pytest.skip("cannot create directory links here")


def make_file_link(target, link):
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("file symlinks need admin or developer mode on this machine")


@pytest.fixture
def git_identity(monkeypatch):
    """Commit identity for throwaway repos, without touching the user's git config."""
    for key in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{key}_NAME", "test")
        monkeypatch.setenv(f"{key}_EMAIL", "test@example.invalid")


@pytest.fixture
def make_source_repo(tmp_path, git_identity):
    """Create a local git repo with the given files; returns its path.

    `symlinks` maps a path in the repo to a link target. They are written
    straight into the git index (mode 120000), so this works on Windows without
    symlink privileges and the clone side decides how to check them out.
    """

    def _make(rel_dir, files, symlinks=None):
        path = tmp_path / "sources" / rel_dir
        path.mkdir(parents=True)
        repo = Repo.init(path)
        for name, content in files.items():
            f = path / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content, encoding="utf-8")
            repo.git.add(name)
        for name, target in (symlinks or {}).items():
            blob = tmp_path / f"blob-{abs(hash(name))}"
            blob.write_bytes(target.encode())
            sha = repo.git.hash_object("-w", str(blob))
            repo.git.update_index("--add", "--cacheinfo", f"120000,{sha},{name}")
        repo.git.commit("-m", "init")
        return path

    return _make
