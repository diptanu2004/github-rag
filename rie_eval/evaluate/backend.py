"""The backend's own retrieval, called directly (no HTTP, no chat history).

Runs the pipeline's real `retrieval_node` (embed with MiniLM, top 20 from
Chroma, the file-name filter when the question names a file) and `merge_node`
(rank, de-duplicate, fit the token budget) on a fresh state. The router is
skipped: query_type is "mixed", so no code/docs filtering. Query rewriting is
optional (`rewrite=True` imports the backend's rewrite node, which builds the
backend's own LLM from LLM_PROVIDER).
"""
from __future__ import annotations

import contextlib
import io
import os
import random
from pathlib import Path

from .metrics import Chunk


class BackendError(RuntimeError):
    pass


def _quiet():
    """The nodes print a lot; keep the run's output readable."""
    return contextlib.redirect_stdout(io.StringIO())


def repo_entry(repo_id):
    from backend.data.repos.repos_manager import get_repo

    entry = get_repo(repo_id)
    if not entry:
        raise BackendError(f"repo {repo_id!r} is not in the backend registry")
    if not entry.get("indexed") or not entry.get("local_path"):
        raise BackendError(f"repo {repo_id!r} is registered but not indexed")
    return entry


def find_repo_id(name, subdir=""):
    """The registered repo whose URL ends in `name` (and whose subdir matches)."""
    from backend.data.repos.repos_manager import load_registry

    hits = [e for e in load_registry().get("repos", [])
            if e.get("repo_url", "").rstrip("/").removesuffix(".git").rsplit("/", 1)[-1] == name
            and (e.get("subdir") or "") == (subdir or "")]
    if len(hits) != 1:
        raise BackendError(f"{len(hits)} registered repos match {name!r} (subdir {subdir!r}); pass --repo-id")
    return hits[0]["repo_id"]


def relative_path(source, root):
    """Absolute chunk source -> repo-relative POSIX path, or None if outside."""
    if not source:
        return None
    root_abs = os.path.normcase(os.path.abspath(root))
    src_abs = os.path.normcase(os.path.abspath(source))
    try:
        if os.path.commonpath([root_abs, src_abs]) != root_abs:
            return None
    except ValueError:  # different drives
        return None
    return Path(os.path.relpath(os.path.abspath(source), os.path.abspath(root))).as_posix()


def to_chunk(raw, root):
    m = raw.get("metadata", {})
    return Chunk(relative_path(m.get("source"), root), m.get("start_line"), m.get("end_line"),
                 float(raw.get("distance", 0.0)), m.get("symbol", ""))


class BackendRetriever:
    def __init__(self, repo_id, rewrite=False):
        self.repo_id = repo_id
        self.entry = repo_entry(repo_id)
        self.root = self.entry["local_path"]
        self.rewrite = rewrite
        with _quiet():
            from backend.app.graph.nodes.merge_node import merge_node
            from backend.app.graph.nodes.retrieval_node import retrieval_node

            self._retrieval, self._merge = retrieval_node, merge_node
            self._rewrite = None
            if rewrite:
                from backend.app.graph.nodes.rewrite_node import rewrite_node

                self._rewrite = rewrite_node

    def retrieve(self, question):
        """-> (candidates, context, info)"""
        candidates, context, info, _ = self.retrieve_with_state(question)
        return candidates, context, info

    def retrieve_with_state(self, question):
        """-> (candidates, context, info, state after merge_node) for the answer pass."""
        state = {"query": question, "selected_repos": [self.repo_id], "query_type": "mixed",
                 "chat_history": [], "telemetry": {}}
        with _quiet():
            if self._rewrite is not None:
                state = self._rewrite(state)
            after_retrieval = self._retrieval(state)
            candidates = [to_chunk(c, self.root) for c in after_retrieval["retrieved_chunks"]]
            after_merge = self._merge(after_retrieval)
        context = [to_chunk(c, self.root) for c in after_merge["retrieved_chunks"]]
        telemetry = after_merge.get("telemetry", {}).get("retrieval", {})
        info = {"detected_file": after_retrieval.get("detected_file"),
                "rewritten_query": state.get("rewritten_query"),
                "context_tokens": telemetry.get("context_tokens")}
        return candidates, context, info, after_merge


def index_freshness(repo_id, root, sample=80, seed=0, get_collection=None):
    """Spot-check that the index was built from this checkout: a chunk's last
    line must equal the file's line at its end_line. -> (checked, matched, examples)"""
    if get_collection is None:
        from backend.app.services.vector_store_service import get_collection
    data = get_collection(repo_id).get(include=["metadatas", "documents"])
    pairs = [(m, d) for m, d in zip(data["metadatas"], data["documents"])
             if m.get("start_line") is not None and m.get("end_line") is not None]
    random.Random(seed).shuffle(pairs)
    checked = matched = 0
    bad = []
    cache = {}
    for meta, doc in pairs[:sample]:
        rel = relative_path(meta.get("source"), root)
        if rel is None:
            continue
        if rel not in cache:
            try:
                cache[rel] = (Path(root) / rel).read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                cache[rel] = None
        lines = cache[rel]
        checked += 1
        last_doc = next((l for l in reversed(doc.splitlines()) if l.strip()), "")
        end = meta["end_line"]
        # Split chunks can end on a blank line that the chunk text dropped (a
        # chunker off-by-one), so compare with the last non-blank line.
        while lines is not None and 1 < end <= len(lines) and not lines[end - 1].strip():
            end -= 1
        if lines is not None and 0 < end <= len(lines) and lines[end - 1].strip() == last_doc.strip():
            matched += 1
        elif len(bad) < 5:
            bad.append(f"{rel}:{end}")
    return checked, matched, bad
