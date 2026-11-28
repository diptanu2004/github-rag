from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...data.repos.repos_manager import add_repo, get_repo, load_registry
from ..pipelines.indexing_pipeline import run_indexing
from ..services.path_safety import UnsafePathError, normalize_subdir

router = APIRouter()

class RepoRequest(BaseModel):
    repo_url: str
    subdir: str = ""

@router.post("/add")
def add_repo_api(request: RepoRequest):
    repo_url = request.repo_url

    # Reject unsafe subdirs before anything is registered or cloned.
    try:
        subdir = normalize_subdir(request.subdir)
    except UnsafePathError as e:
        raise HTTPException(status_code=400, detail=str(e))

    repo_id = add_repo(repo_url, subdir)
    repo_meta = get_repo(repo_id)

    if repo_meta and repo_meta.get("indexed"):
        return {"message": "Repo already indexed", "repo_id": repo_id}
    
    try:
        run_indexing(repo_url=repo_url, repo_id=repo_id, subdirectory=subdir)
        return {"message": "Repo indexed successfully", "repo_id": repo_id}
    except Exception as e:
        return {"message": f"Indexing failed: {e}", "repo_id": repo_id}

@router.get("/")
def list_repos():

    return load_registry()