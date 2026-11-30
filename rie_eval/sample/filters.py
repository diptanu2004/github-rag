"""Which nodes can be the subject of a question. Each check returns a reason
string (counted in the manifest) or None when the node is eligible."""
from __future__ import annotations

from fnmatch import fnmatchcase


def matches(path, globs):
    return any(fnmatchcase(path, g.strip("/")) for g in globs)


def path_rejection(path, cfg, is_doc=False):
    if cfg.include and not matches(path, cfg.include):
        return "outside include"
    if cfg.exclude and matches(path, cfg.exclude):
        return "excluded path"
    if is_doc and cfg.doc_include and not matches(path, cfg.doc_include):
        return "outside doc include"
    return None


def code_rejection(node, cfg):
    reason = path_rejection(node.path, cfg)
    if reason:
        return reason
    a = node.attrs
    if a.get("test"):
        return "test"
    if a.get("generated"):
        return "generated"
    if a.get("trivial"):
        return "trivial"
    if node.loc < cfg.min_loc:
        return "too small"
    if node.loc > (cfg.max_class_loc if node.kind == "class" else cfg.max_loc):
        return "too large"
    return None


def doc_rejection(node, cfg):
    reason = path_rejection(node.path, cfg, is_doc=True)
    if reason:
        return reason
    if node.attrs.get("test"):
        return "test"
    if node.attrs.get("chars", 0) < cfg.min_doc_chars:
        return "too short"
    if node.loc > cfg.max_doc_lines:
        return "too long"
    return None
