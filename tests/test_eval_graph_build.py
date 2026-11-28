"""rie_eval repo graph: nodes, spans, static resolution and docs, on a small fixture repo."""
import json
import textwrap

import pytest

from rie_eval.graph import RepoGraph, build_graph
from rie_eval.graph import build as build_mod
from rie_eval.graph.docs import split_markdown
from backend.app.services.path_safety import UnsafePathError
from conftest import make_dir_link

FILES = {
    "pkg/__init__.py": """
        from .core import Engine as Engine
        from .util import helper
    """,
    "pkg/base.py": """
        class Base:
            def __init__(self):
                self.ok = True

            def prepare(self, x):
                return x * 2
    """,
    "pkg/util.py": '''
        def helper(v):
            """Help with things.

            Second paragraph is dropped from the summary.
            """
            from .base import Base
            return Base().prepare(v)
    ''',
    "pkg/core.py": '''
        import os
        from pkg import util
        from .base import Base
        from requests import get as http_get


        class Engine(Base):
            """Runs things."""

            def __init__(self):
                super().__init__()
                self._n = None

            @property
            def name(self):
                return self._n

            @name.setter
            def name(self, v):
                self._n = v

            def run(self, x):
                y = self.prepare(x)
                util.helper(y)
                helper2()
                http_get("u")
                len(x)
                os.path.join("a", "b")
                return _local(y)

            def stop(self):
                pass


        @staticmethod
        def decorated():
            return _local(1) + 1


        def _local(v):
            return v + 1
    ''',
    "pkg/sub/__init__.py": "",
    "pkg/sub/deep.py": """
        from ..core import Engine


        def make():
            return Engine()
    """,
    "ns/tool.py": """
        from pkg.core import Engine
        from pkg import Engine as E2


        def go():
            Engine().run(1)


        def go2():
            return E2()
    """,
    "src/lib/__init__.py": "",
    "src/lib/thing.py": """
        def thing():
            return 41 + 1
    """,
    "src/app.py": """
        from lib.thing import thing


        def main():
            thing()
    """,
    "tests/test_core.py": """
        def test_run():
            assert True
    """,
    "bad.py": "def oops(:\n",
    "node_modules/dep/x.py": "def hidden(): pass\n",
    "README.md": """
        # Proj

        Use `Engine` and `pkg.util.helper()`.

        ```python
        # not a heading
        ```

        ## Usage

        Call `run()` or `not_a_symbol`.

        ## Usage

        Again, see `prepare`.
    """,
}


def write_repo(root, files=FILES):
    for rel, text in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return root


@pytest.fixture
def graph(tmp_path):
    return build_graph(write_repo(tmp_path / "proj"))


def calls_from(g, src):
    return {e.dst: e.attrs.get("resolution") for e in g.out_edges(src, "calls")}


def test_nodes_and_spans(graph):
    engine = graph.nodes["class:pkg.core.Engine"]
    assert (engine.kind, engine.path, engine.start_line) == ("class", "pkg/core.py", 7)
    assert engine.attrs["docstring"] == "Runs things."
    # A decorated definition starts at its first decorator, like the chunker.
    dec = graph.nodes["function:pkg.core.decorated"]
    assert dec.start_line == 35 and dec.attrs["decorators"] == ["staticmethod"]  # line 36 is the def
    assert graph.nodes["method:pkg.core.Engine.run"].attrs["signature"] == "(self, x)"
    assert graph.nodes["function:pkg.util.helper"].attrs["docstring"] == "Help with things."
    assert graph.nodes["module:pkg"].attrs["is_package"] is True


def test_repeated_names_keep_both_spans(graph):
    getter = graph.nodes["method:pkg.core.Engine.name"]
    setter = graph.nodes["method:pkg.core.Engine.name~2"]
    assert getter.start_line < setter.start_line


def test_flags(graph):
    assert graph.nodes["method:pkg.core.Engine.stop"].attrs["trivial"] is True
    assert graph.nodes["method:pkg.core.Engine.run"].attrs["trivial"] is False
    assert graph.nodes["function:pkg.core._local"].attrs["private"] is True
    assert graph.nodes["method:pkg.core.Engine.__init__"].attrs["private"] is False
    assert graph.nodes["function:tests.test_core.test_run"].attrs["test"] is True
    assert graph.nodes["module:tests.test_core"].attrs["test"] is True


def test_excluded_and_unparsable_files(graph):
    assert not any(n.path.startswith("node_modules/") for n in graph.nodes.values())
    assert graph.meta["stats"]["skipped"][0]["path"] == "bad.py"
    assert "SyntaxError" in graph.meta["stats"]["skipped"][0]["reason"]


def test_paths_are_relative_posix(graph):
    assert all("\\" not in n.path and not n.path.startswith("/") and ":" not in n.path for n in graph.nodes.values())


def test_contains_edges(graph):
    contained = {e.dst for e in graph.out_edges("class:pkg.core.Engine", "contains")}
    assert {"method:pkg.core.Engine.run", "method:pkg.core.Engine.stop", "method:pkg.core.Engine.name~2"} <= contained
    assert "class:pkg.core.Engine" in {e.dst for e in graph.out_edges("module:pkg.core", "contains")}


def test_import_edges(graph):
    imports = {(e.src, e.dst) for e in graph.edges_of("imports")}
    assert ("module:pkg.core", "module:pkg.util") in imports        # from pkg import util (a submodule)
    assert ("module:pkg.core", "module:pkg.base") in imports        # relative
    assert ("module:pkg.sub.deep", "module:pkg.core") in imports    # two dots up
    assert ("module:ns.tool", "module:pkg.core") in imports         # from a namespace folder
    assert ("module:src.app", "module:src.lib.thing") in imports    # src/ layout
    assert not any(dst == "module:os" or "requests" in dst for _, dst in imports)


def test_inheritance(graph):
    assert [e.dst for e in graph.out_edges("class:pkg.core.Engine", "inherits")] == ["class:pkg.base.Base"]


def test_call_resolution(graph):
    run = calls_from(graph, "method:pkg.core.Engine.run")
    assert run == {
        "method:pkg.base.Base.prepare": "self",      # inherited, found through the MRO
        "function:pkg.util.helper": "attr",          # util.helper via `from pkg import util`
        "function:pkg.core._local": "local",
    }
    assert calls_from(graph, "method:pkg.core.Engine.__init__") == {"method:pkg.base.Base.__init__": "super"}
    assert calls_from(graph, "function:pkg.sub.deep.make") == {"class:pkg.core.Engine": "import"}
    assert calls_from(graph, "function:src.app.main") == {"function:src.lib.thing.thing": "import"}
    # `from pkg import Engine as E2` follows pkg/__init__'s re-export.
    assert calls_from(graph, "function:ns.tool.go2") == {"class:pkg.core.Engine": "import"}
    assert calls_from(graph, "function:pkg.util.helper") == {"class:pkg.base.Base": "import"}


def test_call_lines_are_kept_as_evidence(graph):
    edge = graph.out_edges("method:pkg.core.Engine.run", "calls")
    lines = {e.dst: e.lines for e in edge}
    assert lines["function:pkg.core._local"] == [29]


def test_unresolved_calls_are_counted_not_guessed(graph):
    s = graph.meta["stats"]
    assert s["calls_builtin"] >= 1      # len()
    assert s["calls_external"] >= 2     # http_get(), os.path.join()
    assert s["calls_unresolved"] >= 1   # helper2()
    assert 0 < s["call_resolution_rate"] < 1
    assert all(graph.nodes[e.dst].kind in ("class", "function", "method") for e in graph.edges_of("calls"))


def test_doc_sections_and_mentions(graph):
    docs = sorted((n.id, n.start_line, n.end_line) for n in graph.nodes_of("doc"))
    assert docs == [
        ("doc:README.md#proj", 1, 7),
        ("doc:README.md#usage", 9, 11),
        ("doc:README.md#usage-2", 13, 15),
    ]
    mentions = {(e.src, e.dst) for e in graph.edges_of("mentions")}
    assert ("doc:README.md#proj", "class:pkg.core.Engine") in mentions
    assert ("doc:README.md#proj", "function:pkg.util.helper") in mentions
    assert ("doc:README.md#usage", "method:pkg.core.Engine.run") in mentions
    assert ("doc:README.md#usage-2", "method:pkg.base.Base.prepare") in mentions
    assert graph.meta["stats"]["mentions_unresolved"] >= 1  # not_a_symbol


def test_split_markdown_ignores_fenced_headings_and_keeps_heading_path():
    md = "intro\n\n# A\n```\n# no\n```\n## B\ntext\n\n\n# C\n"
    secs = split_markdown(md)
    assert [(s.title, s.level, s.start_line, s.end_line) for s in secs] == [
        ("(intro)", 0, 1, 1), ("A", 1, 3, 6), ("B", 2, 7, 8), ("C", 1, 11, 11),
    ]
    assert secs[2].heading_path == ["A", "B"]


def test_json_round_trip(graph, tmp_path):
    path = graph.save(tmp_path / "g.json")
    loaded = RepoGraph.load(path)
    assert loaded.to_dict() == json.loads(path.read_text(encoding="utf-8"))
    assert loaded.counts() == graph.counts()


def test_old_schema_is_rejected(graph):
    data = graph.to_dict()
    data["schema_version"] = 0
    with pytest.raises(ValueError, match="rebuild"):
        RepoGraph.from_dict(data)


def test_commit_recorded_only_for_the_repo_itself(tmp_path, git_identity):
    from git import Repo

    root = write_repo(tmp_path / "proj", {"a.py": "def f():\n    return 1\n"})
    assert build_graph(root).meta["commit"] is None
    repo = Repo.init(root)
    repo.git.add("a.py")
    repo.git.commit("-m", "init")
    meta = build_graph(root).meta
    assert meta["commit"] == repo.head.commit.hexsha and meta["dirty"] is False


def test_subdir_limits_scan_but_paths_stay_repo_relative(tmp_path):
    root = write_repo(tmp_path / "proj")
    g = build_graph(root, subdir="pkg")
    assert {n.path.split("/")[0] for n in g.nodes.values()} == {"pkg"}
    assert "module:pkg.core" in g.nodes
    with pytest.raises(UnsafePathError):
        build_graph(root, subdir="../")


def test_linked_folders_are_not_followed(tmp_path):
    root = write_repo(tmp_path / "proj", {"a.py": "x = 1\n"})
    outside = write_repo(tmp_path / "outside", {"secret.py": "def secret():\n    return 1\n"})
    make_dir_link(outside, root / "linked")
    assert not any("secret" in i for i in build_graph(root).nodes)


def test_excluded_dirs_match_the_chunker():
    from backend.app.services.chunking_service import EXCLUDED_DIRS

    assert build_mod.EXCLUDED_DIRS == EXCLUDED_DIRS


def test_reexports_and_span_hashes(tmp_path):
    from rie_eval.graph.model import span_hash

    root = write_repo(tmp_path / "proj")
    g = build_graph(root)
    rx = {r["name"]: r for r in g.nodes["module:pkg"].attrs["reexports"]}
    assert rx["Engine"]["target"] == "class:pkg.core.Engine" and rx["Engine"]["line"] == 1
    assert rx["helper"]["target"] == "function:pkg.util.helper"
    for n in g.nodes.values():
        lines = (root / n.path).read_text(encoding="utf-8").splitlines()
        assert n.attrs["span_sha"] == span_hash(lines, n.start_line, n.end_line), n.id
