"""Repo graph data model and its JSON form.

Node ids are `<kind>:<qualified name>`, e.g. `module:fastapi.routing`,
`class:fastapi.routing.APIRouter`, `method:fastapi.routing.APIRouter.get`,
`doc:README.md#installation`. Paths are POSIX and relative to the repo root,
so a graph never records where the repo sat on the machine that built it.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA_VERSION = 2  # 2: span_sha on nodes, reexports on package modules

NODE_KINDS = ("module", "class", "function", "method", "doc")
CODE_KINDS = ("class", "function", "method")
EDGE_KINDS = ("contains", "imports", "inherits", "calls", "mentions")

MAX_EDGE_LINES = 5  # call-site lines kept per edge, as evidence for two-hop items


def span_hash(lines, start_line, end_line):
    """Hash of lines start..end (1-based, inclusive) of a file split with
    str.splitlines(). Question generation recomputes it from the checkout and
    refuses to run if the text changed since the graph was built."""
    text = "\n".join(lines[start_line - 1 : end_line])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Node:
    id: str
    kind: str
    name: str
    path: str
    start_line: int
    end_line: int
    attrs: dict = field(default_factory=dict)

    @property
    def qualname(self):
        return self.id.split(":", 1)[1]

    @property
    def loc(self):
        return self.end_line - self.start_line + 1


@dataclass
class Edge:
    src: str
    dst: str
    kind: str
    count: int = 1
    lines: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)


class RepoGraph:
    def __init__(self, meta=None):
        self.meta = dict(meta or {})
        self.nodes: dict[str, Node] = {}
        self._edges: dict[tuple, Edge] = {}

    # -- building -----------------------------------------------------------
    def add_node(self, node: Node) -> Node:
        """Add a node; a clashing id (e.g. a property setter redefining the
        getter's name) gets a `~2`, `~3` suffix so both spans stay in the graph."""
        if node.kind not in NODE_KINDS:
            raise ValueError(f"unknown node kind {node.kind!r}")
        base, n = node.id, 1
        while node.id in self.nodes:
            n += 1
            node.id = f"{base}~{n}"
        self.nodes[node.id] = node
        return node

    def add_edge(self, src, dst, kind, line=None, **attrs) -> Edge:
        """Add an edge, or merge into the existing (src, dst, kind) edge."""
        if kind not in EDGE_KINDS:
            raise ValueError(f"unknown edge kind {kind!r}")
        key = (src, dst, kind)
        edge = self._edges.get(key)
        if edge is None:
            edge = self._edges[key] = Edge(src, dst, kind, count=0)
        edge.count += 1
        if line is not None and line not in edge.lines and len(edge.lines) < MAX_EDGE_LINES:
            edge.lines.append(line)
        for k, v in attrs.items():
            edge.attrs.setdefault(k, v)
        return edge

    # -- reading ------------------------------------------------------------
    @property
    def edges(self) -> list[Edge]:
        return list(self._edges.values())

    def nodes_of(self, *kinds):
        return [n for n in self.nodes.values() if n.kind in kinds]

    def edges_of(self, *kinds):
        return [e for e in self._edges.values() if e.kind in kinds]

    def out_edges(self, node_id, *kinds):
        return [e for e in self._edges.values() if e.src == node_id and (not kinds or e.kind in kinds)]

    def in_edges(self, node_id, *kinds):
        return [e for e in self._edges.values() if e.dst == node_id and (not kinds or e.kind in kinds)]

    def adjacency(self, *kinds):
        """{node_id: set(neighbour ids)} over the given edge kinds, both directions."""
        adj = defaultdict(set)
        for e in self.edges_of(*kinds) if kinds else self.edges:
            adj[e.src].add(e.dst)
            adj[e.dst].add(e.src)
        return adj

    def counts(self):
        return {
            "nodes": dict(Counter(n.kind for n in self.nodes.values())),
            "edges": dict(Counter(e.kind for e in self._edges.values())),
        }

    # -- JSON ---------------------------------------------------------------
    def to_dict(self):
        return {
            "schema_version": SCHEMA_VERSION,
            "meta": self.meta,
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": [asdict(e) for e in self._edges.values()],
        }

    @classmethod
    def from_dict(cls, data):
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"graph schema {version}, expected {SCHEMA_VERSION}; rebuild the graph")
        g = cls(data.get("meta"))
        for n in data["nodes"]:
            g.nodes[n["id"]] = Node(**n)
        for e in data["edges"]:
            edge = Edge(**e)
            g._edges[(edge.src, edge.dst, edge.kind)] = edge
        return g

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
