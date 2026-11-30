"""rie_eval rendering: views, layout, SVG and Mermaid output."""
import xml.etree.ElementTree as ET

import pytest

from rie_eval.cli import main
from rie_eval.graph import Node, RepoGraph, build_graph
from rie_eval.render import build_view, find_node, render
from rie_eval.render.layout import NODE_H, layout
from rie_eval.render.mermaid import mermaid_label
from test_eval_graph_build import write_repo

SVG_NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def graph(tmp_path):
    return build_graph(write_repo(tmp_path / "proj"))


def hostile_graph():
    """Names an analysed repo could contain, aimed at breaking SVG/Mermaid output."""
    g = RepoGraph({"name": 'x"><script>alert(1)</script>'})
    g.add_node(Node("module:a", "module", "a", "a.py", 1, 5))
    g.add_node(Node('doc:README.md#evil', "doc", '<img src=x onerror=alert(1)> "q" #35; `tick`', "README.md", 1, 2))
    g.add_edge("doc:README.md#evil", "module:a", "mentions")
    return g


def test_modules_view_skips_tests_and_collapses(graph):
    v = build_view(graph, "modules")
    ids = {n.id for n in v.nodes}
    assert "tests.test_core" not in ids and "pkg.core" in ids
    assert ("pkg.core", "pkg.base") in {(e.src, e.dst) for e in v.edges}

    collapsed = build_view(graph, "modules", collapse=1)
    assert {n.id for n in collapsed.nodes} == {"pkg", "ns", "src"}
    assert ("ns", "pkg") in {(e.src, e.dst) for e in collapsed.edges}
    assert all(e.src != e.dst for e in collapsed.edges)


def test_modules_view_prefix_and_cap(graph):
    v = build_view(graph, "modules", prefix="pkg")
    assert all(n.id.startswith("pkg") for n in v.nodes)
    capped = build_view(graph, "modules", max_nodes=2)
    assert len(capped.nodes) == 2 and capped.notes


def test_classes_view_puts_bases_on_top(graph):
    v = build_view(graph, "classes")
    assert v.rank_reverse
    assert [(e.src, e.dst) for e in v.edges] == [("class:pkg.core.Engine", "class:pkg.base.Base")]


def test_neighborhood_depth_and_center(graph):
    one = build_view(graph, "neighborhood", node="Engine.run", depth=1)
    two = build_view(graph, "neighborhood", node="Engine.run", depth=2)
    assert len(two.nodes) > len(one.nodes)
    center = [n for n in one.nodes if n.highlight]
    assert [n.id for n in center] == ["method:pkg.core.Engine.run"]
    assert "function:pkg.util.helper" in {n.id for n in one.nodes}


def test_find_node(graph):
    assert find_node(graph, "class:pkg.core.Engine") == "class:pkg.core.Engine"
    assert find_node(graph, "pkg.core.Engine") == "class:pkg.core.Engine"
    assert find_node(graph, "Engine") == "class:pkg.core.Engine"
    with pytest.raises(KeyError, match="ambiguous"):
        find_node(graph, "__init__")
    with pytest.raises(KeyError, match="no node"):
        find_node(graph, "nope")


def test_layout_handles_cycles_and_rows_do_not_overlap():
    ids = [f"n{i}" for i in range(14)]
    edges = [("n0", "n1"), ("n1", "n2"), ("n2", "n0")] + [("n3", f"n{i}") for i in range(4, 14)]
    boxes, w, h = layout(ids, {i: i * 3 for i in ids}, edges, max_row=6)
    assert set(boxes) == set(ids)
    for row in {b.row for b in boxes.values()}:
        spans = sorted((b.x - b.w / 2, b.x + b.w / 2) for b in boxes.values() if b.row == row)
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert max(len([b for b in boxes.values() if b.row == r]) for r in range(10)) <= 6
    assert boxes["n4"].y > boxes["n3"].y  # edges point down
    assert h >= NODE_H and w > 0


@pytest.mark.parametrize("view, opts", [
    ("modules", {}), ("modules", {"collapse": 1}), ("classes", {}),
    ("neighborhood", {"node": "Engine", "depth": 2}),
])
def test_svg_is_valid_xml(graph, view, opts):
    root = ET.fromstring(render(graph, view, "svg", **opts))
    assert root.tag == f"{SVG_NS}svg"
    nodes = root.findall(f".//{SVG_NS}g[@class]")
    assert any("node" in g.get("class") for g in nodes)


def test_svg_escapes_repo_text():
    out = render(hostile_graph(), "neighborhood", "svg", node="module:a")
    ET.fromstring(out)  # still well-formed
    assert "<script" not in out and "<img" not in out


def test_mermaid_output(graph):
    out = render(graph, "classes", "mermaid")
    assert out.splitlines()[1] == "flowchart BT"
    assert " ==> " in out
    assert "classDef k_class" in out
    mod = render(graph, "modules", "mermaid")
    assert " -.-> " in mod and mod.splitlines()[1] == "flowchart TB"


def test_mermaid_escapes_labels():
    assert mermaid_label('a"b<c>#d`e') == "a#quot;b#lt;c#gt;#35;d#96;e"
    out = render(hostile_graph(), "neighborhood", "mermaid", node="module:a")
    for line in out.splitlines():
        if '["' in line:
            label = line.split('["', 1)[1].rsplit('"]', 1)[0]
            assert not any(c in label for c in '"<>`')


def test_cli_build_and_render(tmp_path, capsys):
    repo = write_repo(tmp_path / "proj")
    gpath = tmp_path / "out" / "g.json"
    assert main(["graph", "build", str(repo), "--name", "proj", "--out", str(gpath)]) == 0
    assert "call_resolution_rate" not in capsys.readouterr().err
    out = tmp_path / "out" / "v.svg"
    assert main(["graph", "render", str(gpath), "--view", "neighborhood", "--node", "Engine",
                 "--format", "both", "--out", str(out)]) == 0
    assert out.exists() and out.with_suffix(".mmd").exists()
    assert main(["graph", "render", str(gpath), "--view", "neighborhood", "--node", "__init__"]) == 2
