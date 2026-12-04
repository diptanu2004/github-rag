"""Turn chunk sources into paths that are safe to show.

Chunks store the absolute path of the file on this machine (the eval harness
maps it back to the checkout, so the index keeps it). Anything that leaves the
server, whether the LLM prompt, the answer or the telemetry, gets a
repo-relative path instead, so the host's folder layout and user name never
reach a user or a model provider.
"""
import os
import re
from pathlib import PurePath

from .github_service import BASE_PATH, REPO_DIR
from .path_safety import REPO_ID_RE
from ...data.repos.repos_manager import load_registry


def repo_name(entry):
    """Last segment of the repo URL, like the frontend shows it."""
    url = (entry or {}).get("repo_url") or ""
    name = url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
    return name or (entry or {}).get("repo_id") or "unknown"


def repo_index(registry=None):
    """repo_id -> (clone root or None, display name), read once per request."""
    registry = load_registry() if registry is None else registry
    index = {}
    for entry in registry.get("repos", []):
        repo_id = entry.get("repo_id")
        root = entry.get("local_path")
        if not root and isinstance(repo_id, str) and REPO_ID_RE.fullmatch(repo_id):
            root = os.path.join(REPO_DIR, repo_id)
        index[repo_id] = (root, repo_name(entry))
    return index


def _relative_to(path, root):
    if not root:
        return None
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    except ValueError:  # different drives on Windows
        return None
    if rel == ".." or rel.startswith(".." + os.sep) or os.path.isabs(rel):
        return None
    return PurePath(rel).as_posix()


def display_path(meta, index=None):
    """Repo-relative POSIX path of a chunk's file. Never returns an absolute path."""
    meta = meta or {}
    source = str(meta.get("source") or meta.get("filename") or "unknown")
    if not (os.path.isabs(source) or re.match(r"^[A-Za-z]:[\\/]", source)):
        return source.replace("\\", "/")

    index = repo_index() if index is None else index
    root = (index.get(meta.get("repo_id")) or (None, None))[0]
    rel = _relative_to(source, root)
    if rel is None:
        # Not under its own repo's root (renamed clone, missing registry entry):
        # under the clones folder, drop the clone folder; else keep the file name.
        under = _relative_to(source, REPO_DIR)
        rel = under.split("/", 1)[1] if under and "/" in under else None
    return rel or PurePath(source.replace("\\", "/")).name


def display_repo(repo_id, index=None):
    index = repo_index() if index is None else index
    return (index.get(repo_id) or (None, "unknown"))[1]


def _prefix_pattern(path):
    """Regex for `path` written with either separator (doubled too, as in JSON
    or escaped strings), case-insensitively as Windows paths are."""
    parts = [re.escape(p) for p in re.split(r"[\\/]+", os.path.abspath(path)) if p]
    lead = r"[\\/]+" if path.startswith(("/", "\\")) else ""
    return lead + r"[\\/]+".join(parts)


_PATH_TAIL = r"""[^\s`'"<>|()\[\]{},;]*"""


def redact_local_paths(text):
    """Rewrite this machine's absolute paths in free text.

    A file in a clone becomes its repo-relative path; anything else under the
    project becomes project-relative; the rest of the home folder becomes `~`.
    Older chat history and checkpoints still hold absolute paths that a model
    could repeat, so answers go through this before leaving the server.
    """
    if not text:
        return text
    sep = r"[\\/]+"

    def posix(match):
        tail = match.group(1)
        return re.sub(r"[\\/]+", "/", tail) if tail else "."

    text = re.sub(_prefix_pattern(REPO_DIR) + sep + r"[^\\/\s`'\"]+" + rf"(?:{sep}({_PATH_TAIL}))?",
                  posix, text, flags=re.IGNORECASE)
    text = re.sub(_prefix_pattern(os.path.dirname(BASE_PATH)) + rf"(?:{sep}({_PATH_TAIL}))?",
                  posix, text, flags=re.IGNORECASE)
    home = os.path.expanduser("~")
    if home and home not in ("~", os.sep):
        text = re.sub(_prefix_pattern(home) + rf"(?={sep}|\b)", "~", text, flags=re.IGNORECASE)
    return text
