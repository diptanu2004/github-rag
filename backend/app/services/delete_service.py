from .vector_store_service import delete_collection
from ...data.repos.repos_manager import get_repo, delete_repo
import shutil
import os


def delete_repo_full(repo_id):
    repo = get_repo(repo_id)

    if not repo:
        return {"error": "Repo not found"}

    # 🔹 delete vectors
    delete_collection(repo_id)

    # # 🔹 delete local files
    # local_path = repo.get("local_path")
    # if local_path and os.path.exists(local_path):
    #     shutil.rmtree(local_path)

    # 🔹 update registry
    delete_repo(repo_id)

    return {"status": "deleted", "repo_id": repo_id}