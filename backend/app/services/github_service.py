from git import Repo
import os

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DATA_DIR = os.path.join(BASE_PATH, "data")
REPO_DIR = os.path.join(DATA_DIR, "repos")
VECTOR_DB_DIR = os.path.join(DATA_DIR, "vector_store")

def clone_repo(repo_url: str) -> str:
    repo_name = repo_url.split("/")[-1].replace(".git", "")
    local_path = os.path.join(REPO_DIR, repo_name)

    if os.path.exists(local_path):
        return local_path  # already cloned

    os.makedirs(REPO_DIR, exist_ok=True)
    Repo.clone_from(repo_url, local_path)

    return local_path

clone_repo("https://github.com/diptanu2004/Langchain_tuts.git")