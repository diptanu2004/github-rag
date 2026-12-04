from git import Repo
import os

from .path_safety import check_repo_id

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DATA_DIR = os.path.join(BASE_PATH, "data")
REPO_DIR = os.path.join(DATA_DIR, "repos")
VECTOR_DB_DIR = os.path.join(DATA_DIR, "vector_store")

# Check symlinks out as plain text files holding the link target, so a repo
# can't point the indexer at files outside its clone. Passed through git's
# GIT_CONFIG_* environment because GitPython treats `-c` as an unsafe option.
NO_SYMLINKS_ENV = {
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "core.symlinks",
    "GIT_CONFIG_VALUE_0": "false",
    # A private or missing repo must fail, not hang the server on a password prompt.
    "GIT_TERMINAL_PROMPT": "0",
}


def clone_path(repo_id: str) -> str:
    """Each registered repo gets its own folder, named by repo_id rather than by
    the URL, so the URL can't steer the path and same-named repos don't collide."""
    return os.path.join(REPO_DIR, check_repo_id(repo_id))


def clone_repo(repo_url: str, repo_id: str) -> str:
    local_path = clone_path(repo_id)

    if os.path.isdir(os.path.join(local_path, ".git")):
        return local_path  # already cloned

    os.makedirs(REPO_DIR, exist_ok=True)
    # Latest commit only: indexing reads the working tree, never the history.
    Repo.clone_from(repo_url, local_path, env=NO_SYMLINKS_ENV, depth=1)

    return local_path
