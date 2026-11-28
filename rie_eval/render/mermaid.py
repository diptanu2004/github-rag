"""Mermaid flowchart text for a View (renders in GitHub markdown and mermaid.js).

Labels come from the analysed repo, so they're entity-encoded: Mermaid treats
`#...;` as an entity, so `#` itself is encoded first.
"""
from __future__ import annotations

from .layout import label_text
from .svg import DARK, LIGHT
from .views import View

# Edge kind -> Mermaid link syntax.
LINKS = {"imports": "-.->", "calls": "-->", "inherits": "==>", "contains": "---", "mentions": "-.-"}
MERMAID_MAX_EDGES = 500  # mermaid.js default maxEdges


def mermaid_label(text: str) -> str:
    text = " ".join(str(text).split())
    for ch, ent in (("#", "#35;"), ('"', "#quot;"), ("<", "#lt;"), (">", "#gt;"), ("`", "#96;")):
        text = text.replace(ch, ent)
    return text


def _cls(css: str) -> str:
    return css.replace("-", "_")


def render_mermaid(view: View, direction="TB", theme="light") -> str:
    palette = LIGHT if theme == "light" else DARK
    short = {n.id: f"n{i}" for i, n in enumerate(view.nodes)}
    if view.rank_reverse:
        # Targets on top (base classes above subclasses): flip the flow
        # direction rather than the edges, so arrows keep their meaning.
        direction = {"TB": "BT", "BT": "TB", "LR": "RL", "RL": "LR"}.get(direction, direction)
    lines = [f"%% {mermaid_label(view.title)}", f"flowchart {direction}"]
    for n in view.nodes:
        lines.append(f'  {short[n.id]}["{mermaid_label(label_text(n.label))}"]')

    edges = view.edges[:MERMAID_MAX_EDGES]
    for e in edges:
        lines.append(f"  {short[e.src]} {LINKS.get(e.kind, '-->')} {short[e.dst]}")

    used = sorted({n.css for n in view.nodes})
    for css in used:
        fill, stroke = palette.get(css, ("#eeeeee", "#666666"))
        lines.append(f"  classDef {_cls(css)} fill:{fill},stroke:{stroke},color:{'#1f2328' if theme == 'light' else '#e6e9ee'}")
    for css in used:
        members = ",".join(short[n.id] for n in view.nodes if n.css == css)
        lines.append(f"  class {members} {_cls(css)}")
    hl = [short[n.id] for n in view.nodes if n.highlight]
    if hl:
        lines.append("  classDef hl stroke:#e8590c,stroke-width:3px")
        lines.append(f"  class {','.join(hl)} hl")
    notes = list(view.notes)
    if len(view.edges) > MERMAID_MAX_EDGES:
        notes.append(f"{len(view.edges) - MERMAID_MAX_EDGES} edges dropped (mermaid maxEdges)")
    lines += [f"%% {mermaid_label(n)}" for n in notes]
    return "\n".join(lines) + "\n"
