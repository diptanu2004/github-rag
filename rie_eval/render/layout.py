"""Layered (Sugiyama-style) layout with no dependencies.

1. Break cycles by reversing DFS back edges (import graphs have cycles).
2. Assign layers by longest path, so every edge points downwards.
3. Wrap layers wider than `max_row` into several rows.
4. Order nodes within rows by barycentre sweeps to cut crossings.
5. Assign coordinates; node width follows its label.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

CHAR_W = 7.0      # approx. width of one 12px sans-serif character
PAD_X = 12
NODE_H = 30
GAP_X = 18
GAP_Y = 56
MAX_LABEL = 42


@dataclass
class Box:
    x: float          # centre
    y: float          # centre
    w: float
    h: float
    row: int


def label_text(label: str) -> str:
    return label if len(label) <= MAX_LABEL else label[: MAX_LABEL - 1] + "…"


def _break_cycles(nodes, edges):
    """Edges as a DAG: back edges found by iterative DFS are reversed."""
    out = defaultdict(list)
    for s, d in edges:
        out[s].append(d)
    state = {}  # 1 = on stack, 2 = done
    back = set()
    for root in nodes:
        if root in state:
            continue
        stack = [(root, iter(out[root]))]
        state[root] = 1
        while stack:
            v, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                state[v] = 2
                stack.pop()
            elif state.get(nxt) == 1:
                back.add((v, nxt))
            elif nxt not in state:
                state[nxt] = 1
                stack.append((nxt, iter(out[nxt])))
    return [(d, s) if (s, d) in back else (s, d) for s, d in edges]


def _layers(nodes, dag):
    preds = defaultdict(list)
    indeg = {n: 0 for n in nodes}
    succ = defaultdict(list)
    for s, d in dag:
        succ[s].append(d)
        preds[d].append(s)
        indeg[d] += 1
    layer = {}
    ready = [n for n in nodes if indeg[n] == 0]
    while ready:
        v = ready.pop()
        layer[v] = max((layer[p] + 1 for p in preds[v]), default=0)
        for d in succ[v]:
            indeg[d] -= 1
            if indeg[d] == 0:
                ready.append(d)
    return layer


def layout(node_ids, labels, edges, reverse=False, max_row=10, sweeps=8):
    """node_ids: ordered ids; labels: {id: text}; edges: [(src, dst)].
    reverse=True places edge targets above their sources (base classes on top).
    Returns ({id: Box}, width, height)."""
    nodes = list(node_ids)
    pairs = [(d, s) if reverse else (s, d) for s, d in edges if s != d]
    dag = _break_cycles(nodes, pairs)
    layer = _layers(nodes, dag)

    by_layer = defaultdict(list)
    for n in nodes:
        by_layer[layer[n]].append(n)

    # Wrap wide layers into several rows (still above the next layer).
    rows = []
    for l in sorted(by_layer):
        members = by_layer[l]
        for i in range(0, len(members), max_row):
            rows.append(members[i : i + max_row])
    row_of = {n: r for r, members in enumerate(rows) for n in members}

    neighbours = defaultdict(list)
    for s, d in dag:
        neighbours[s].append(d)
        neighbours[d].append(s)

    def pos_map():
        return {n: i / max(1, len(rows[row_of[n]]) - 1) for r in rows for i, n in enumerate(r)}

    for sweep in range(sweeps):
        order = range(len(rows)) if sweep % 2 == 0 else range(len(rows) - 1, -1, -1)
        for r in order:
            pos = pos_map()
            def bary(n):
                ref = [pos[m] for m in neighbours[n] if row_of[m] != r]
                return sum(ref) / len(ref) if ref else pos[n]
            rows[r].sort(key=bary)

    widths = {n: max(60.0, len(label_text(labels[n])) * CHAR_W + 2 * PAD_X) for n in nodes}
    row_w = [sum(widths[n] for n in r) + GAP_X * (len(r) - 1) for r in rows]
    total_w = max(row_w, default=0)
    boxes = {}
    for ri, r in enumerate(rows):
        x = (total_w - row_w[ri]) / 2
        y = ri * (NODE_H + GAP_Y) + NODE_H / 2
        for n in r:
            boxes[n] = Box(x + widths[n] / 2, y, widths[n], NODE_H, ri)
            x += widths[n] + GAP_X
    height = len(rows) * (NODE_H + GAP_Y) - GAP_Y if rows else 0
    return boxes, total_w, height
