"""Standalone SVG for a View: light and dark themes, hover tooltips, legend.

All text comes from the analysed repo (names, paths, doc headings), so it is
treated as untrusted and XML-escaped everywhere.
"""
from __future__ import annotations

import math
from xml.sax.saxutils import escape, quoteattr

from .layout import NODE_H, label_text, layout
from .views import View

MARGIN = 24
TITLE_H = 34
LEGEND_ROW = 22

# Package-group colours (g0..g7) and node-kind colours: (fill, stroke) per theme.
LIGHT = {
    "g0": ("#e7efff", "#3b63c4"), "g1": ("#e6f6ec", "#2f8a4c"), "g2": ("#fff0e0", "#c25e10"),
    "g3": ("#f1e9fb", "#7048c8"), "g4": ("#e3f5f7", "#1c8394"), "g5": ("#fde8ee", "#c2335d"),
    "g6": ("#f4f1de", "#857015"), "g7": ("#eceef1", "#5b6470"),
    "k-module": ("#e7efff", "#3b63c4"), "k-class": ("#fff0e0", "#c25e10"),
    "k-function": ("#e6f6ec", "#2f8a4c"), "k-method": ("#f1e9fb", "#7048c8"),
    "k-doc": ("#eceef1", "#5b6470"),
}
DARK = {
    "g0": ("#1d2b4a", "#7ea2f2"), "g1": ("#17332a", "#6cc98d"), "g2": ("#3a2614", "#f0a05c"),
    "g3": ("#2c2142", "#b49af0"), "g4": ("#123338", "#5cc3d2"), "g5": ("#3d1a25", "#f07d9d"),
    "g6": ("#33301a", "#d4c063"), "g7": ("#272b31", "#a3acb8"),
    "k-module": ("#1d2b4a", "#7ea2f2"), "k-class": ("#3a2614", "#f0a05c"),
    "k-function": ("#17332a", "#6cc98d"), "k-method": ("#2c2142", "#b49af0"),
    "k-doc": ("#272b31", "#a3acb8"),
}
# Edge kind -> (light colour, dark colour, dash pattern)
EDGES = {
    "imports": ("#6b7fd7", "#8ea2f5", "6 4"),
    "calls": ("#4a5260", "#b8c0cc", ""),
    "inherits": ("#c25e10", "#f0a05c", ""),
    "contains": ("#a8b0bb", "#5d6672", "2 3"),
    "mentions": ("#8a8f96", "#8a8f96", "8 3 2 3"),
}


def _css():
    def block(colours, edge_idx, text, muted, bg, accent):
        lines = [f"svg{{--bg:{bg};--text:{text};--muted:{muted};--accent:{accent}}}"]
        for cls, (fill, stroke) in colours.items():
            lines.append(f".{cls} rect{{fill:{fill};stroke:{stroke}}}")
        for kind, spec in EDGES.items():
            dash = f";stroke-dasharray:{spec[2]}" if spec[2] else ""
            lines.append(f".e-{kind}{{stroke:{spec[edge_idx]}{dash}}} .m-{kind}{{fill:{spec[edge_idx]}}}")
        return "\n".join(lines)

    light = block(LIGHT, 0, "#1f2328", "#59636e", "#ffffff", "#e8590c")
    dark = block(DARK, 1, "#e6e9ee", "#9aa4b0", "#15181d", "#ff922b")
    return f"""
{light}
@media (prefers-color-scheme: dark) {{
{dark}
}}
.bg{{fill:var(--bg)}}
text{{font:12px ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;fill:var(--text)}}
.title{{font-size:15px;font-weight:600}}
.note{{fill:var(--muted);font-size:11px}}
.node rect{{stroke-width:1.2}}
.node.hl rect{{stroke:var(--accent);stroke-width:3}}
.edge{{fill:none;stroke-width:1.2;opacity:.75}}
.node:hover rect{{stroke-width:2.4}}
"""


def _edge_path(a, b):
    """Cubic curve from a's bottom to b's top (or top to bottom for upward edges)."""
    if b.row > a.row:
        x1, y1, x2, y2 = a.x, a.y + a.h / 2, b.x, b.y - b.h / 2
    elif b.row < a.row:
        x1, y1, x2, y2 = a.x, a.y - a.h / 2, b.x, b.y + b.h / 2
    else:  # same row: arc above
        x1, y1, x2, y2 = a.x, a.y - a.h / 2, b.x, b.y - b.h / 2
        lift = 28 + abs(x2 - x1) * 0.08
        return f"M{x1:.1f},{y1:.1f} C{x1:.1f},{y1 - lift:.1f} {x2:.1f},{y2 - lift:.1f} {x2:.1f},{y2:.1f}"
    dy = (y2 - y1) / 2
    return f"M{x1:.1f},{y1:.1f} C{x1:.1f},{y1 + dy:.1f} {x2:.1f},{y2 - dy:.1f} {x2:.1f},{y2:.1f}"


def _legend_layout(items, width):
    """[(row, x, css class, text)], wrapping before the right margin."""
    placed, row, x = [], 0, MARGIN
    for cls, text in items:
        item_w = 32 + len(text) * 7 + 22
        if x > MARGIN and x + item_w > width - MARGIN:
            row, x = row + 1, MARGIN
        placed.append((row, x, cls, text))
        x += item_w
    return placed


def render_svg(view: View) -> str:
    ids = [n.id for n in view.nodes]
    labels = {n.id: n.label for n in view.nodes}
    boxes, gw, gh = layout(ids, labels, [(e.src, e.dst) for e in view.edges], reverse=view.rank_reverse)

    width = max(gw + 2 * MARGIN, 420)
    legend = _legend_layout(list(view.legend.items()), width)
    legend_rows = (max(r for r, *_ in legend) + 1) if legend else 0
    legend_h = LEGEND_ROW * (legend_rows + len(view.notes))
    height = TITLE_H + gh + legend_h + 2 * MARGIN
    ox = MARGIN + (width - 2 * MARGIN - gw) / 2
    oy = MARGIN + TITLE_H

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" height="{height:.0f}" role="img" aria-label={quoteattr(view.title)}>',
        f"<title>{escape(view.title)}</title>",
        f"<style>{_css()}</style>",
        "<defs>",
    ]
    for kind in sorted({e.kind for e in view.edges}):
        out.append(
            f'<marker id="arrow-{kind}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path class="m-{kind}" d="M0,0 L10,5 L0,10 z"/></marker>'
        )
    out += ["</defs>", f'<rect class="bg" width="{width:.0f}" height="{height:.0f}"/>',
            f'<text class="title" x="{MARGIN}" y="{MARGIN + 14}">{escape(view.title)}</text>']

    out.append(f'<g transform="translate({ox:.1f},{oy:.1f})">')
    for e in view.edges:
        a, b = boxes[e.src], boxes[e.dst]
        sw = 1.2 + min(2.5, math.log2(e.weight)) if e.weight > 1 else 1.2
        tip = f"{labels[e.src]} {e.kind} {labels[e.dst]}" + (f" ({e.weight}×)" if e.weight > 1 else "")
        out.append(
            f'<path class="edge e-{e.kind}" d="{_edge_path(a, b)}" stroke-width="{sw:.1f}" '
            f'marker-end="url(#arrow-{e.kind})"><title>{escape(tip)}</title></path>'
        )
    for n in view.nodes:
        b = boxes[n.id]
        cls = f"node {n.css}" + (" hl" if n.highlight else "")
        out.append(
            f'<g class="{cls}"><title>{escape(n.tooltip or n.id)}</title>'
            f'<rect x="{b.x - b.w / 2:.1f}" y="{b.y - b.h / 2:.1f}" width="{b.w:.1f}" height="{b.h:.1f}" rx="6"/>'
            f'<text x="{b.x:.1f}" y="{b.y + 4:.1f}" text-anchor="middle">{escape(label_text(n.label))}</text></g>'
        )
    out.append("</g>")

    # Legend + notes along the bottom.
    y0 = oy + gh + MARGIN + 6
    for row, x, cls, text in legend:
        y = y0 + row * LEGEND_ROW
        if cls.startswith("e-"):
            kind = cls[2:]
            out.append(f'<path class="edge e-{kind}" d="M{x},{y} h26" marker-end="url(#arrow-{kind})"/>')
        else:
            out.append(f'<g class="node {cls}"><rect x="{x}" y="{y - 8}" width="26" height="16" rx="4"/></g>')
        out.append(f'<text x="{x + 32}" y="{y + 4}">{escape(text)}</text>')
    for i, note in enumerate(view.notes):
        y = y0 + (legend_rows + i) * LEGEND_ROW
        out.append(f'<text class="note" x="{MARGIN}" y="{y + 4}">{escape(note)}</text>')
    out.append("</svg>")
    return "\n".join(out)
