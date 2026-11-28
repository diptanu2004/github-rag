"""Views: pick a readable subgraph of a RepoGraph to draw.

A whole repo graph (thousands of nodes) is unreadable in any renderer, so every
render starts from a view with a node cap:

- modules:      module import graph, optionally collapsed to package depth
- classes:      class hierarchy (bases drawn above subclasses)
- neighborhood: everything within N hops of one node

`highlight` marks nodes to emphasise (later: the sampler's picks, so coverage
is visible on the graph).
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from ..graph.model import RepoGraph

DEFAULT_MAX_NODES = 80
N_GROUP_COLOURS = 8
TOP_LEVEL = "top-level modules"


@dataclass
class ViewNode:
    id: str
    label: str
    css: str                 # style class: k-<kind> or g<n> (package group colour)
    tooltip: str = ""
    highlight: bool = False


@dataclass
class ViewEdge:
    src: str
    dst: str
    kind: str
    weight: int = 1


@dataclass
class View:
    title: str
    nodes: list
    edges: list
    rank_reverse: bool = False          # True: draw edge targets above sources
    legend: dict = field(default_factory=dict)   # css class -> label
    notes: list = field(default_factory=list)


def _cap(nodes: dict, edges: list, max_nodes: int, keep=()):
    """Keep the max_nodes best-connected nodes (always keeping `keep`)."""
    if len(nodes) <= max_nodes:
        return nodes, edges, None
    degree = Counter()
    for e in edges:
        degree[e.src] += e.weight
        degree[e.dst] += e.weight
    ranked = sorted(nodes, key=lambda n: (n not in keep, -degree[n], n))
    kept = set(ranked[:max_nodes])
    note = f"showing {max_nodes} of {len(nodes)} nodes (best connected); narrow with --prefix or raise --max-nodes"
    return {k: v for k, v in nodes.items() if k in kept}, [e for e in edges if e.src in kept and e.dst in kept], note


def _under(path_or_name: str, prefix: str):
    if not prefix:
        return True
    p = prefix.strip("/").replace("/", ".")
    return path_or_name == p or path_or_name.startswith(p + ".")


def modules_view(graph: RepoGraph, prefix="", collapse=None, include_tests=False,
                 max_nodes=DEFAULT_MAX_NODES, highlight=()):
    """Import graph between modules. `collapse=N` merges modules into their first
    N dotted components (fastapi.security.http -> fastapi.security at N=2)."""
    highlight = set(highlight)
    member_of = {}
    for n in graph.nodes_of("module"):
        if not _under(n.qualname, prefix) or (n.attrs.get("test") and not include_tests):
            continue
        member_of[n.id] = ".".join(n.qualname.split(".")[:collapse]) if collapse else n.qualname

    # Which collapsed module each highlighted node falls in.
    hl_groups = set()
    if highlight:
        parent = {e.dst: e.src for e in graph.edges_of("contains")}
        for h in highlight:
            cur = h
            while cur in parent and not cur.startswith("module:"):
                cur = parent[cur]
            if cur in member_of:
                hl_groups.add(member_of[cur])

    sizes = Counter(member_of.values())
    defs = Counter()
    for e in graph.edges_of("contains"):
        if e.src in member_of:
            defs[member_of[e.src]] += 1

    # Colour by subpackage. When everything sits in one top-level package (the
    # common case) group one level deeper; modules directly in the top level
    # share a neutral colour instead of each getting their own.
    names = sorted(set(member_of.values()))
    tops = {n.split(".")[0] for n in names}
    depth = 2 if len(tops) == 1 else 1

    def group_of(name):
        parts = name.split(".")
        is_package = any(m.startswith(name + ".") for m in names)
        if len(parts) > depth or (len(parts) == depth and is_package):
            return ".".join(parts[:depth])
        return TOP_LEVEL

    groups = sorted({group_of(n) for n in names} - {TOP_LEVEL})
    group_idx = {g: i % (N_GROUP_COLOURS - 1) for i, g in enumerate(groups)}
    group_idx[TOP_LEVEL] = N_GROUP_COLOURS - 1  # g7 is the neutral grey

    nodes = {}
    for name in names:
        group = group_of(name)
        tip = f"{name}\n{sizes[name]} module(s), {defs[name]} top-level definitions"
        nodes[name] = ViewNode(name, name, f"g{group_idx[group]}", tip, name in hl_groups)

    weights = Counter()
    for e in graph.edges_of("imports"):
        a, b = member_of.get(e.src), member_of.get(e.dst)
        if a and b and a != b:
            weights[(a, b)] += e.count
    edges = [ViewEdge(a, b, "imports", w) for (a, b), w in sorted(weights.items())]

    nodes, edges, note = _cap(nodes, edges, max_nodes, keep=hl_groups)
    legend = {}
    for g in [*groups, TOP_LEVEL]:
        css = f"g{group_idx[g]}"
        if any(n.css == css for n in nodes.values()):
            legend[css] = f"{legend[css]}, {g}" if css in legend else g
    title = f"{graph.meta.get('name', 'repo')}: module imports" + (f" under {prefix}" if prefix else "")
    return View(title, list(nodes.values()), edges, legend=legend, notes=[note] if note else [])


def classes_view(graph: RepoGraph, prefix="", include_tests=False, max_nodes=DEFAULT_MAX_NODES, highlight=()):
    """Classes that take part in in-repo inheritance; bases above subclasses."""
    highlight = set(highlight)
    inherits = [e for e in graph.edges_of("inherits")]
    involved = {e.src for e in inherits} | {e.dst for e in inherits}
    nodes = {}
    for cid in sorted(involved):
        n = graph.nodes[cid]
        if not _under(n.qualname, prefix) or (n.attrs.get("test") and not include_tests):
            continue
        module = n.qualname.rsplit(".", 1)[0]
        tip = f"{n.qualname}\n{n.path}:{n.start_line}-{n.end_line}"
        ext = n.attrs.get("external_bases")
        if ext:
            tip += f"\nexternal bases: {', '.join(ext)}"
        nodes[cid] = ViewNode(cid, n.name, "k-class", tip, cid in highlight)
        nodes[cid].module = module
    edges = [ViewEdge(e.src, e.dst, "inherits") for e in inherits if e.src in nodes and e.dst in nodes]

    # Same class name in two modules: qualify the label.
    dup = Counter(v.label for v in nodes.values())
    for v in nodes.values():
        if dup[v.label] > 1:
            v.label = f"{v.module.rsplit('.', 1)[-1]}.{v.label}"

    nodes, edges, note = _cap(nodes, edges, max_nodes, keep=highlight)
    title = f"{graph.meta.get('name', 'repo')}: class hierarchy" + (f" under {prefix}" if prefix else "")
    return View(title, list(nodes.values()), edges, rank_reverse=True,
                legend={"k-class": "class", "e-inherits": "inherits from"}, notes=[note] if note else [])


def find_node(graph: RepoGraph, ref: str):
    """Accept a full id (`class:pkg.mod.C`), a qualname (`pkg.mod.C`) or a unique
    suffix (`mod.C`, `C`)."""
    if ref in graph.nodes:
        return ref
    exact = [i for i, n in graph.nodes.items() if n.qualname == ref]
    if len(exact) == 1:
        return exact[0]
    suffix = [i for i, n in graph.nodes.items() if n.qualname.endswith("." + ref) or n.qualname == ref]
    if len(suffix) == 1:
        return suffix[0]
    matches = exact or suffix
    if not matches:
        raise KeyError(f"no node matches {ref!r}")
    shown = ", ".join(sorted(matches)[:8])
    raise KeyError(f"{ref!r} is ambiguous ({len(matches)} matches): {shown}")


NEIGHBORHOOD_KINDS = ("calls", "inherits", "contains", "imports", "mentions")


def _short_label(n):
    if n.kind == "module":
        return n.qualname
    if n.kind == "doc":
        return f"{n.path.rsplit('/', 1)[-1]} § {n.name}"
    parts = n.qualname.split(".")
    return ".".join(parts[-2:]) if n.kind == "method" else parts[-1]


def neighborhood_view(graph: RepoGraph, node, depth=1, kinds=NEIGHBORHOOD_KINDS,
                      max_nodes=60, highlight=()):
    """Everything within `depth` hops of `node`, following edges both ways."""
    center = find_node(graph, node)
    kinds = tuple(kinds)
    adj = defaultdict(set)
    for e in graph.edges_of(*kinds):
        adj[e.src].add(e.dst)
        adj[e.dst].add(e.src)

    dist = {center: 0}
    queue = deque([center])
    while queue:
        cur = queue.popleft()
        if dist[cur] >= depth:
            continue
        for nxt in sorted(adj[cur]):
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)

    highlight = set(highlight) | {center}
    nodes = {}
    for nid in dist:
        n = graph.nodes[nid]
        tip = f"{n.id}\n{n.path}:{n.start_line}-{n.end_line}"
        nodes[nid] = ViewNode(nid, _short_label(n), f"k-{n.kind}", tip, nid in highlight)
    edges = [ViewEdge(e.src, e.dst, e.kind, e.count) for e in graph.edges_of(*kinds)
             if e.src in nodes and e.dst in nodes and e.src != e.dst]

    nodes, edges, note = _cap(nodes, edges, max_nodes, keep={center})
    present = {v.css for v in nodes.values()}
    legend = {c: c[2:] for c in sorted(present)}
    legend.update({f"e-{k}": k for k in sorted({e.kind for e in edges})})
    title = f"{graph.meta.get('name', 'repo')}: {depth}-hop neighbourhood of {_short_label(graph.nodes[center])}"
    return View(title, list(nodes.values()), edges, legend=legend, notes=[note] if note else [])


VIEWS = {"modules": modules_view, "classes": classes_view, "neighborhood": neighborhood_view}
