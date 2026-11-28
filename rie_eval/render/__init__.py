"""Render a RepoGraph: view -> layout -> SVG or Mermaid.

    from rie_eval.render import render
    svg = render(graph, "modules", "svg", collapse=2)
    mmd = render(graph, "neighborhood", "mermaid", node="APIRouter", depth=1)
"""
from .mermaid import render_mermaid
from .svg import render_svg
from .views import VIEWS, View, find_node

FORMATS = {"svg": render_svg, "mermaid": render_mermaid}


def build_view(graph, view="modules", **opts) -> View:
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; expected one of {', '.join(VIEWS)}")
    return VIEWS[view](graph, **opts)


def render(graph, view="modules", fmt="svg", **opts) -> str:
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; expected svg or mermaid")
    return FORMATS[fmt](build_view(graph, view, **opts))


__all__ = ["render", "build_view", "find_node", "render_svg", "render_mermaid", "View"]
