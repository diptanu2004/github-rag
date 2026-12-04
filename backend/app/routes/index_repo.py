import json
import os
import re
import shutil
import stat
import threading
import urllib.error
import urllib.request

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ...data.repos.repos_manager import add_repo, delete_repo, generate_repo_id, get_repo, load_registry
from ..pipelines.indexing_pipeline import run_indexing
from ..services.deployment import IndexingRejected, allow_indexing, github_only, index_limits, is_public, rate_limit
from ..services.path_safety import UnsafePathError, normalize_subdir
from ..services.source_paths import redact_local_paths

router = APIRouter()

GITHUB_URL = re.compile(r"https://github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/([A-Za-z0-9._-]{1,100}?)(?:\.git)?/?")

# Indexing is CPU-heavy (embedding every chunk), so a public server runs one at a time.
_index_lock = threading.Lock()


class RepoRequest(BaseModel):
    repo_url: str = Field(min_length=1, max_length=300)
    subdir: str = Field(default="", max_length=300)


def _canonical_url(raw):
    url = raw.strip()
    if url.startswith("-"):
        raise HTTPException(status_code=400, detail="Invalid repository URL.")
    if not github_only():
        return url
    m = GITHUB_URL.fullmatch(url)
    if not m or m.group(2) in (".", ".."):
        raise HTTPException(status_code=400,
                            detail="Only public repositories at https://github.com/<owner>/<repo> can be indexed here.")
    # One spelling per repo, so the same repo always gets the same id and index.
    return f"https://github.com/{m.group(1)}/{m.group(2)}"


def _github_size_mb(url):
    """Repo size from the GitHub API, before cloning anything. None if unknown."""
    owner_repo = url.removeprefix("https://github.com/")
    req = urllib.request.Request(f"https://api.github.com/repos/{owner_repo}",
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "rie-indexer"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise HTTPException(status_code=404, detail="Repository not found, or it is private.")
        return None  # rate-limited or GitHub trouble: fall back to the file and chunk caps
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    if data.get("private"):
        raise HTTPException(status_code=404, detail="Repository not found, or it is private.")
    return (data.get("size") or 0) / 1024


def _remove_tree(path):
    def make_writable(func, p, _exc):  # git marks object files read-only on Windows
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, onexc=make_writable)


def _clean_up_failed(repo_id):
    """Public servers drop what a failed index left behind (registry entry,
    clone, partial vectors) so failures don't fill the disk."""
    entry = get_repo(repo_id)
    if entry and entry.get("indexed"):
        return
    delete_repo(repo_id)
    try:
        from ..services.github_service import clone_path
        path = clone_path(repo_id)
        if os.path.isdir(path):
            _remove_tree(path)
        from ..services.vector_store_service import delete_collection
        delete_collection(repo_id)
    except Exception as e:  # best effort; the failure itself is what gets reported
        print(f"⚠️ cleanup after failed index of {repo_id}: {type(e).__name__}")


@router.post("/add")
def add_repo_api(body: RepoRequest, request: Request):
    if not allow_indexing():
        raise HTTPException(status_code=403, detail="Indexing new repositories is turned off on this server.")

    # Reject unsafe subdirs before anything is registered or cloned.
    try:
        subdir = normalize_subdir(body.subdir)
    except UnsafePathError as e:
        raise HTTPException(status_code=400, detail=str(e))
    repo_url = _canonical_url(body.repo_url)

    repo_id = generate_repo_id(repo_url, subdir)
    existing = get_repo(repo_id)
    if existing and existing.get("indexed"):
        return {"message": "Repo already indexed", "repo_id": repo_id}

    rate_limit("index", request, limit=int(os.getenv("INDEX_RATE_PER_HOUR", "3")), window_s=3600)
    limits = index_limits()
    if limits["max_repos"]:
        indexed = sum(1 for r in load_registry().get("repos", []) if r.get("indexed"))
        if indexed >= limits["max_repos"]:
            raise HTTPException(status_code=403, detail="This server already holds as many repositories as it can.")
    if limits["max_repo_mb"] and github_only():
        size = _github_size_mb(repo_url)
        if size is not None and size > limits["max_repo_mb"]:
            raise HTTPException(status_code=413,
                                detail=f"The repository is {size:.0f} MB; this server indexes up to "
                                       f"{limits['max_repo_mb']} MB. Try a smaller repo or a subfolder.")

    if not _index_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Another repository is being indexed. Try again in a minute.")
    try:
        add_repo(repo_url, subdir)
        run_indexing(repo_url=repo_url, repo_id=repo_id, subdirectory=subdir, limits=limits)
        return {"message": "Repo indexed successfully", "repo_id": repo_id}
    except IndexingRejected as e:
        if is_public():
            _clean_up_failed(repo_id)
        raise HTTPException(status_code=413, detail=str(e))
    except UnsafePathError as e:
        if is_public():
            _clean_up_failed(repo_id)
        raise HTTPException(status_code=400, detail=redact_local_paths(str(e)))
    except Exception as e:
        print(f"❌ Indexing {repo_id} failed: {type(e).__name__}: {e}")
        if is_public():
            _clean_up_failed(repo_id)
        raise HTTPException(status_code=500, detail=redact_local_paths(f"Indexing failed: {type(e).__name__}"
                                                                       + ("" if is_public() else f": {e}")))
    finally:
        _index_lock.release()


# What the UI needs. The registry also holds the clone's path on this machine and
# the repo's embedding, neither of which belongs in a response.
PUBLIC_REPO_FIELDS = ("repo_id", "repo_url", "subdir", "indexed", "created_at")


@router.get("/")
def list_repos():
    repos = load_registry().get("repos", [])
    return {"repos": [{k: r.get(k) for k in PUBLIC_REPO_FIELDS} for r in repos]}
