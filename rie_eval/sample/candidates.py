"""Candidates: everything a question could be about.

Pools:
  code       one function, method or class
  code_2hop  a resolved call, an in-repo base class, or a package re-export
  doc        one markdown section
  doc_2hop   a doc section and a code symbol it names (`mentions` edge)

Every evidence span is a node's file + lines from the graph, never from an LLM.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..graph.model import CODE_KINDS
from .filters import code_rejection, doc_rejection, path_rejection
from .strata import area_of, auto_depth, doc_bucket, stratum_key

POOLS = ("code", "code_2hop", "doc", "doc_2hop")
HOPS = {"code": 1, "code_2hop": 2, "doc": 1, "doc_2hop": 2}
IN_DEGREE_KINDS = ("calls", "inherits", "mentions")


@dataclass
class Candidate:
    id: str
    pool: str
    kind: str                   # node kind (single-hop) or calls | inherits | reexport | mentions
    nodes: tuple                # node ids, anchor first
    evidence: list              # [{node, path, start_line, end_line, sha}]
    weight: float
    focus_lines: list = field(default_factory=list)  # e.g. the call-site lines in the caller
    area: str = ""
    stratum: str = ""

    @property
    def anchor_path(self):
        return self.evidence[0]["path"]

    @property
    def files(self):
        return {e["path"] for e in self.evidence}


def _span(node):
    return {"node": node.id, "path": node.path, "start_line": node.start_line,
            "end_line": node.end_line, "sha": node.attrs.get("span_sha")}


def _overlap(a, b):
    return a.path == b.path and a.start_line <= b.end_line and b.start_line <= a.end_line


def build_candidates(graph, cfg):
    """-> (candidates sorted by id, {pool: {reason: count}}, {"code": area depth, "doc": area depth})"""
    rejected = {p: Counter() for p in POOLS}
    in_degree = Counter()
    for e in graph.edges_of(*IN_DEGREE_KINDS):
        in_degree[e.dst] += e.count
    mentions_out = Counter()
    for e in graph.edges_of("mentions"):
        mentions_out[e.src] += e.count

    code_ok, doc_ok = {}, {}
    for n in graph.nodes.values():
        if n.kind in CODE_KINDS:
            reason = code_rejection(n, cfg)
            if reason:
                rejected["code"][reason] += 1
            else:
                code_ok[n.id] = n
        elif n.kind == "doc":
            reason = doc_rejection(n, cfg)
            if reason:
                rejected["doc"][reason] += 1
            else:
                doc_ok[n.id] = n

    def code_weight(n):
        w = 1 + math.log1p(in_degree[n.id])
        return w * cfg.private_weight if n.attrs.get("private") else w

    cands = []
    for n in code_ok.values():
        cands.append(Candidate(n.id, "code", n.kind, (n.id,), [_span(n)], code_weight(n)))
    for n in doc_ok.values():
        cands.append(Candidate(n.id, "doc", doc_bucket(n), (n.id,), [_span(n)], 1 + math.log1p(mentions_out[n.id])))

    def edge_weight(count, a, b):
        return (1 + math.log1p(count)) * (0.5 if a.path == b.path else 1)

    for e in graph.edges_of("calls", "inherits"):
        src, dst = graph.nodes[e.src], graph.nodes[e.dst]
        if e.kind == "calls" and src.kind not in ("function", "method"):
            continue  # module- or class-body call sites: no single caller to ask about
        if src.id not in code_ok or dst.id not in code_ok:
            rejected["code_2hop"]["end not eligible"] += 1
            continue
        if _overlap(src, dst):
            rejected["code_2hop"]["overlapping spans"] += 1
            continue
        cands.append(Candidate(f"{e.kind}:{src.id}->{dst.id}", "code_2hop", e.kind, (src.id, dst.id),
                               [_span(src), _span(dst)], edge_weight(e.count, src, dst),
                               focus_lines=list(e.lines)))

    for mod in graph.nodes_of("module"):
        for rx in mod.attrs.get("reexports", ()):
            if mod.attrs.get("test") or path_rejection(mod.path, cfg):
                rejected["code_2hop"]["end not eligible"] += 1
                continue
            target = code_ok.get(rx["target"])
            if target is None:
                rejected["code_2hop"]["end not eligible"] += 1
                continue
            line_span = {"node": mod.id, "path": mod.path, "start_line": rx["line"],
                         "end_line": rx["line"], "sha": rx.get("sha")}
            cands.append(Candidate(f"reexport:{mod.id}.{rx['name']}->{target.id}", "code_2hop", "reexport",
                                   (mod.id, target.id), [line_span, _span(target)], 1.0,
                                   focus_lines=[rx["line"]]))

    for e in graph.edges_of("mentions"):
        doc, dst = graph.nodes[e.src], graph.nodes[e.dst]
        if doc.id not in doc_ok or dst.id not in code_ok:
            rejected["doc_2hop"]["end not eligible"] += 1
            continue
        cands.append(Candidate(f"mentions:{doc.id}->{dst.id}", "doc_2hop", "mentions", (doc.id, dst.id),
                               [_span(doc), _span(dst)], edge_weight(e.count, doc, dst),
                               focus_lines=list(e.lines)))

    # Areas: code and docs get their own depth (docs usually live elsewhere).
    code_paths = [c.anchor_path for c in cands if c.pool.startswith("code")]
    doc_paths = [c.anchor_path for c in cands if c.pool.startswith("doc")]
    code_depth = cfg.area_depth or (auto_depth(code_paths) if code_paths else 1)
    doc_depth = cfg.area_depth or (auto_depth(doc_paths) if doc_paths else 1)
    for c in cands:
        if c.pool.startswith("code"):
            # Re-exports belong with the definition, not with every package's __init__.
            path = c.evidence[-1]["path"] if c.kind == "reexport" else c.anchor_path
            c.area = area_of(path, code_depth)
        else:
            c.area = area_of(c.anchor_path, doc_depth)
        c.stratum = stratum_key(c.pool, c.area, c.kind)

    cands.sort(key=lambda c: c.id)
    return cands, {p: dict(r) for p, r in rejected.items()}, {"code": code_depth, "doc": doc_depth}


def by_stratum(cands):
    groups = defaultdict(list)
    for c in cands:
        groups[c.stratum].append(c)
    return groups
