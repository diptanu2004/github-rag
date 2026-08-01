from fastapi import APIRouter
from ..services.delete_service import delete_repo_full

router = APIRouter()


@router.delete("/{repo_id}")
def delete_repo_api(repo_id: str):
    result = delete_repo_full(repo_id)
    return result