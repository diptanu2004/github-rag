import json
import os
import hashlib
from datetime import datetime

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
REGISTRY_PATH = os.path.join(BASE_PATH, "data/repos_registry.json")


def load_registry():
    if not os.path.exists(REGISTRY_PATH):
        return {"repos": []}
    with open(REGISTRY_PATH, "r") as f:
        return json.load(f)


def save_registry(data):
    with open(REGISTRY_PATH, "w") as f:
        json.dump(data, f, indent=2)


def generate_repo_id(repo_url, subdir=""):
    key = repo_url + subdir
    return hashlib.md5(key.encode()).hexdigest()[:10]


def get_repo(repo_id):
    data = load_registry()
    for repo in data["repos"]:
        if repo["repo_id"] == repo_id:
            return repo
    return None


def add_repo(repo_url, subdir=""):
    data = load_registry()

    repo_id = generate_repo_id(repo_url, subdir)

    # check if exists
    for repo in data["repos"]:
        if repo["repo_id"] == repo_id:
            return repo_id

    new_repo = {
        "repo_id": repo_id,
        "repo_url": repo_url,
        "subdir": subdir,
        "local_path": None,
        "indexed": False,
        "created_at": str(datetime.now())
    }

    data["repos"].append(new_repo)
    save_registry(data)

    return repo_id


def mark_indexed(repo_id, local_path, repo_embedding):
    data = load_registry()

    for repo in data["repos"]:
        if repo["repo_id"] == repo_id:
            repo["indexed"] = True
            repo["local_path"] = local_path
            repo["embedding"] = repo_embedding   

    save_registry(data)

def delete_repo(repo_id):
    data = load_registry()

    new_repos = [r for r in data["repos"] if r["repo_id"] != repo_id]

    data["repos"] = new_repos
    save_registry(data)