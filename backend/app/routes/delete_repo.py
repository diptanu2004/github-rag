from fastapi import APIRouter, HTTPException

from ..services.delete_service import delete_repo_full
from ..services.deployment import allow_repo_delete

router = APIRouter()


@router.delete("/{repo_id}")
def delete_repo_api(repo_id: str):
    # Indexed repos are shared by every visitor of a public server.
    if not allow_repo_delete():
        raise HTTPException(status_code=403, detail="Deleting repositories is turned off on this server.")
    result = delete_repo_full(repo_id)
    return result
