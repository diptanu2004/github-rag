"""Build a RepoGraph from a checked-out repo.

    graph = build_graph("backend/data/repos/fastapi", subdir="fastapi")

Python modules become module/class/function/method nodes; markdown files become
doc nodes, one per heading section. Calls, imports and base classes are
resolved statically and only when the target is certain. Anything else is
counted in meta["stats"] and left out, so every edge can serve as ground truth.
"""
from __future__ import annotations

import builtins
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from backend.app.services.path_safety import is_link, is_within, resolve_subdir

from .docs import slugify, split_markdown
from .model import CODE_KINDS, Node, RepoGraph, span_hash
from .python_ast import extract_module

# Same as backend chunking_service.EXCLUDED_DIRS (a test keeps them in sync);
# not imported, because that module pulls in langchain.
EXCLUDED_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", ".agent", ".agents", "artifacts"}
DOC_EXTENSIONS = {".md", ".markdown"}
MAX_FILE_BYTES = 1_000_000
MAX_REEXPORT_HOPS = 5
BUILTIN_NAMES = set(dir(builtins))
TEST_DIRS = {"tests", "test", "testing"}


def is_test_path(path: str) -> bool:
    p = PurePosixPath(path)
    return (
        any(part in TEST_DIRS for part in p.parts[:-1])
        or p.name.startswith("test_")
        or p.name.endswith("_test.py")
        or p.name == "conftest.py"
    )


def _iter_files(repo_root, scan_root):
    """POSIX paths (relative to repo_root) of .py and markdown files, skipping
    excluded dirs, links and anything resolving outside the repo."""
    for root, dirs, files in os.walk(scan_root):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS and not is_link(os.path.join(root, d)))
        for name in sorted(files):
            ext = os.path.splitext(name)[1].lower()
            if ext != ".py" and ext not in DOC_EXTENSIONS:
                continue
            full = os.path.join(root, name)
            if is_link(full) or not os.path.isfile(full) or not is_within(repo_root, full):
                continue
            yield Path(os.path.relpath(full, repo_root)).as_posix(), full, ext


def _pathname(path):
    """Dotted name from the repo root: a/b/c.py -> a.b.c, a/b/__init__.py -> a.b."""
    parts = list(PurePosixPath(path).with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    if not parts:  # __init__.py at the repo root
        return "__init__", False
    return ".".join(parts), is_package


def _source_roots(py_paths):
    """Dirs that absolute imports start from: the repo root, plus the parent of
    every top-level package (a package whose parent isn't one), e.g. `src`."""
    pkg_dirs = {str(PurePosixPath(p).parent) for p in py_paths if p.endswith("__init__.py")}
    roots = {""}
    for d in pkg_dirs:
        parent = str(PurePosixPath(d).parent)
        if parent not in pkg_dirs:
            roots.add("" if parent == "." else parent)
    return roots


def _git_commit(repo_root):
    # Only the repo itself: a plain folder inside another checkout must not
    # report that checkout's commit.
    try:
        from git import Repo

        repo = Repo(repo_root, search_parent_directories=False)
        return repo.head.commit.hexsha, repo.is_dirty(untracked_files=False)
    except Exception:
        return None, None


class _Resolver:
    def __init__(self, graph: RepoGraph, modules: dict, roots: set):
        self.g = graph
        self.modules = modules                      # pathname -> ModuleFacts
        self.defs = defaultdict(dict)               # pathname -> {top-level name: node id}
        self.members = defaultdict(dict)            # class id -> {member name: node id}
        self.bases = defaultdict(list)              # class id -> [resolved base class ids]
        self.bindings = defaultdict(dict)           # pathname -> {local name: ImportRec}
        self.stars = defaultdict(list)              # pathname -> [ImportRec]
        self.alias = {}                             # importable dotted name -> pathname
        # Folders without __init__.py (PEP 420 namespace packages) can still be
        # imported from; they have no node but their submodules do.
        self.namespaces = {
            prefix
            for pathname in modules
            for prefix in (".".join(pathname.split(".")[:i]) for i in range(1, pathname.count(".") + 1))
            if prefix not in modules
        }
        ambiguous = set()
        for pathname in [*modules, *self.namespaces]:
            for root in roots:
                root_dotted = root.replace("/", ".")
                if root_dotted and not (pathname == root_dotted or pathname.startswith(root_dotted + ".")):
                    continue
                name = pathname[len(root_dotted) + 1 :] if root_dotted else pathname
                if not name:
                    continue
                if name in self.alias and self.alias[name] != pathname:
                    ambiguous.add(name)
                self.alias.setdefault(name, pathname)
        for name in ambiguous:
            del self.alias[name]
        self.stats = defaultdict(int)

    # -- modules ------------------------------------------------------------
    def module_for(self, rec):
        """Pathname an import refers to, or None if it isn't in the repo."""
        if rec.module is None:
            return None
        if rec.relative:
            return rec.module if rec.module in self.modules or rec.module in self.namespaces else None
        return self.alias.get(rec.module)

    def submodule(self, pathname, attr):
        child = f"{pathname}.{attr}" if pathname else attr
        return child if child in self.modules or child in self.namespaces else None

    # -- names --------------------------------------------------------------
    def module_attr(self, pathname, attr, hops=0):
        """What `attr` names inside module `pathname`: a def, a submodule, or a
        re-export followed through that module's own imports."""
        if hops > MAX_REEXPORT_HOPS:
            return None
        if attr in self.defs[pathname]:
            return self.defs[pathname][attr]
        sub = self.submodule(pathname, attr)
        if sub is not None:
            return f"module:{sub}"
        rec = self.bindings[pathname].get(attr)
        if rec is not None:
            return self.binding_target(rec, hops + 1)
        for star in self.stars[pathname]:
            target = self.module_for(star)
            if target is not None and target != pathname:
                found = self.module_attr(target, attr, hops + 1)
                if found:
                    return found
        return None

    def binding_target(self, rec, hops=0):
        if rec.name is None:  # `import a.b.c` binds `a`; `as d` binds a.b.c
            dotted = rec.module if rec.local != rec.module.split(".")[0] else rec.local
            pathname = self.alias.get(dotted)
            return f"module:{pathname}" if pathname else None
        pathname = self.module_for(rec)
        if pathname is None:
            if rec.relative and rec.module == "":
                sub = self.submodule("", rec.name)
                return f"module:{sub}" if sub else None
            return None
        return self.module_attr(pathname, rec.name, hops)

    def resolve_name(self, pathname, name):
        if name in self.defs[pathname]:
            return self.defs[pathname][name], "local"
        rec = self.bindings[pathname].get(name)
        if rec is not None:
            target = self.binding_target(rec)
            return (target, "import") if target else (None, None)
        for star in self.stars[pathname]:
            target_mod = self.module_for(star)
            if target_mod is not None:
                found = self.module_attr(target_mod, name, 1)
                if found:
                    return found, "import"
        return None, None

    def is_external(self, pathname, call):
        """The callee's head name was imported from a package outside the repo
        (starlette, pydantic, ...), so no in-repo edge is expected."""
        if call[0] == "super":
            return False
        head = call[1].split(".")[0]
        rec = self.bindings[pathname].get(head)
        if rec is None or rec.relative or rec.module is None:
            return False
        return self.alias.get(rec.module) is None and self.alias.get(rec.module.split(".")[0]) is None

    def mro(self, class_id):
        seen, order, stack = set(), [], [class_id]
        while stack:
            c = stack.pop(0)
            if c in seen:
                continue
            seen.add(c)
            order.append(c)
            stack.extend(self.bases.get(c, []))
        return order

    def member(self, class_id, attr, skip_self=False):
        for c in self.mro(class_id)[1 if skip_self else 0 :]:
            if attr in self.members[c]:
                return self.members[c][attr]
        return None

    def walk_attrs(self, target, parts):
        for attr in parts:
            if target is None:
                return None
            kind, _, qual = target.partition(":")
            if kind == "module":
                target = self.module_attr(qual, attr)
            elif kind == "class":
                target = self.member(target, attr)
            else:
                return None  # attribute of a function's return value: unknown
        return target

    def resolve_call(self, pathname, class_id, call):
        form, value = call
        if form == "super":
            if class_id is None:
                return None, None
            t = self.member(class_id, value, skip_self=True)
            return (t, "super") if t else (None, None)
        if form == "name":
            return self.resolve_name(pathname, value)
        head, *rest = value.split(".")
        if head in ("self", "cls") and class_id is not None:
            if len(rest) != 1:
                return None, None
            t = self.member(class_id, rest[0])
            return (t, "self") if t else (None, None)
        target, how = self.resolve_name(pathname, head)
        target = self.walk_attrs(target, rest)
        return (target, "attr" if how else None) if target else (None, None)


def build_graph(repo_root, subdir="", name=None, include_docs=True) -> RepoGraph:
    repo_root = os.path.abspath(repo_root)
    scan_root = resolve_subdir(repo_root, subdir)
    commit, dirty = _git_commit(repo_root)

    g = RepoGraph({
        "name": name or os.path.basename(repo_root),
        "subdir": subdir,
        "commit": commit,
        "dirty": dirty,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": "rie_eval.graph (python ast)",
    })
    skipped = []
    modules = {}
    sources = {}  # pathname -> lines, for span hashes
    doc_files = []

    for rel, full, ext in _iter_files(repo_root, scan_root):
        if os.path.getsize(full) > MAX_FILE_BYTES:
            skipped.append({"path": rel, "reason": "too large"})
            continue
        if ext in DOC_EXTENSIONS:
            doc_files.append((rel, full))
            continue
        pathname, is_package = _pathname(rel)
        try:
            source = Path(full).read_text(encoding="utf-8", errors="replace")
            modules[pathname] = extract_module(source, rel, pathname, is_package)
            sources[pathname] = source.splitlines()
        except (SyntaxError, ValueError) as e:
            skipped.append({"path": rel, "reason": f"{type(e).__name__}: {e}"[:200]})

    roots = _source_roots([m.path for m in modules.values()])
    r = _Resolver(g, modules, roots)

    # Pass 1: nodes, contains edges, symbol tables.
    def_ids = {}  # (pathname, id(DefFacts)) -> node id
    for pathname, m in modules.items():
        test = is_test_path(m.path)
        mod = g.add_node(Node(
            f"module:{pathname}", "module", pathname.rpartition(".")[2] or pathname, m.path, 1, m.n_lines,
            {"docstring": m.docstring, "is_package": m.is_package, "test": test, "generated": m.generated,
             "span_sha": span_hash(sources[pathname], 1, m.n_lines)},
        ))
        for d in m.defs:
            parent_id = def_ids.get((pathname, d.parent)) if d.parent else mod.id
            node = g.add_node(Node(
                f"{d.kind}:{pathname}.{d.qualname}", d.kind, d.name, m.path, d.start_line, d.end_line,
                {**d.attrs,
                 "test": test or d.name.startswith("test_"),
                 "private": d.name.startswith("_") and not (d.name.startswith("__") and d.name.endswith("__")),
                 "generated": m.generated,
                 "span_sha": span_hash(sources[pathname], d.start_line, d.end_line)},
            ))
            def_ids.setdefault((pathname, d.qualname), node.id)
            def_ids[(pathname, id(d))] = node.id
            if parent_id:
                g.add_edge(parent_id, node.id, "contains")
            if d.parent is None:
                r.defs[pathname].setdefault(d.name, node.id)
            elif parent_id:
                r.members[parent_id].setdefault(d.name, node.id)
        for rec in m.imports:
            if rec.local == "*":
                r.stars[pathname].append(rec)
            else:
                r.bindings[pathname].setdefault(rec.local, rec)

    # Pass 2: imports and inheritance.
    for pathname, m in modules.items():
        src = f"module:{pathname}"
        for rec in m.imports:
            target = None
            if rec.name is None:
                target = r.alias.get(rec.module)
            else:
                target = r.module_for(rec)
                if target is None and rec.relative and rec.module == "":
                    target = r.submodule("", rec.name)
                elif target is not None and rec.name != "*":
                    # `from pkg import submodule` imports the submodule itself.
                    target = r.submodule(target, rec.name) or target
            if target and target != pathname and f"module:{target}" in g.nodes:
                g.add_edge(src, f"module:{target}", "imports", line=rec.line)
        for d in m.defs:
            if d.kind != "class":
                continue
            cid = def_ids[(pathname, id(d))]
            external = []
            for base in d.bases:
                head, *rest = base.split("[")[0].split(".")
                target, _ = r.resolve_name(pathname, head)
                target = r.walk_attrs(target, rest)
                if target and target.startswith("class:") and target != cid:
                    r.bases[cid].append(target)
                    g.add_edge(cid, target, "inherits")
                elif base not in ("object",):
                    external.append(base)
            if external:
                g.nodes[cid].attrs["external_bases"] = external
        # Package re-exports (`from .core import Engine` in __init__): where a
        # name imported from the package is really defined.
        if m.is_package:
            reexports = []
            for rec in m.imports:
                if rec.name is None or rec.local == "*":
                    continue
                target = r.binding_target(rec)
                node = g.nodes.get(target) if target else None
                if node is not None and node.kind in CODE_KINDS and node.path != m.path:
                    reexports.append({"name": rec.local, "target": target, "line": rec.line,
                                      "sha": span_hash(sources[pathname], rec.line, rec.line)})
            if reexports:
                g.nodes[src].attrs["reexports"] = reexports

    # Pass 3: calls.
    for pathname, m in modules.items():
        scopes = [(f"module:{pathname}", None, m.calls)]
        for d in m.defs:
            nid = def_ids[(pathname, id(d))]
            if d.kind == "class":
                scopes.append((nid, nid, d.calls))
            else:
                owner = def_ids.get((pathname, d.parent)) if d.parent else None
                scopes.append((nid, owner, d.calls))
        for src, class_id, calls in scopes:
            for call, line in calls:
                r.stats["calls_total"] += 1
                if call[0] == "name" and call[1] in BUILTIN_NAMES and call[1] not in r.defs[pathname] \
                        and call[1] not in r.bindings[pathname]:
                    r.stats["calls_builtin"] += 1
                    continue
                target, how = r.resolve_call(pathname, class_id, call)
                if target and g.nodes.get(target) and g.nodes[target].kind in CODE_KINDS:
                    r.stats["calls_resolved"] += 1
                    g.add_edge(src, target, "calls", line=line, resolution=how)
                elif r.is_external(pathname, call):
                    r.stats["calls_external"] += 1
                else:
                    # Method calls on variables, parameters, attributes, and
                    # out-of-repo bases: needs type inference, so left out.
                    r.stats["calls_unresolved"] += 1

    # Docs: one node per heading section, plus mentions of code symbols.
    if include_docs:
        by_name, by_qual = defaultdict(list), defaultdict(list)
        for n in g.nodes.values():
            if n.kind in CODE_KINDS or n.kind == "module":
                by_name[n.name].append(n.id)
                qual = n.qualname
                parts = qual.split(".")
                for i in range(len(parts)):
                    by_qual[".".join(parts[i:])].append(n.id)
        for rel, full in doc_files:
            text = Path(full).read_text(encoding="utf-8", errors="replace")
            doc_lines = text.splitlines()
            seen = set()
            for s in split_markdown(text):
                slug = slugify(s.title)
                base_id, k = f"doc:{rel}#{slug}", 1
                while f"{base_id}{'' if k == 1 else f'-{k}'}" in seen:
                    k += 1
                doc_id = f"{base_id}{'' if k == 1 else f'-{k}'}"
                seen.add(doc_id)
                node = g.add_node(Node(
                    doc_id, "doc", s.title, rel, s.start_line, s.end_line,
                    {"level": s.level, "heading_path": " > ".join(s.heading_path), "chars": s.chars,
                     "test": is_test_path(rel), "span_sha": span_hash(doc_lines, s.start_line, s.end_line)},
                ))
                for text_ref, line in s.mentions:
                    ids = by_qual.get(text_ref, []) if "." in text_ref else by_name.get(text_ref, [])
                    if len(set(ids)) == 1:  # only unambiguous mentions become edges
                        g.add_edge(node.id, ids[0], "mentions", line=line)
                        r.stats["mentions_resolved"] += 1
                    else:
                        r.stats["mentions_unresolved"] += 1

    # Rate over calls that could land in the repo (builtins and calls into
    # imported third-party packages excluded).
    resolvable = r.stats["calls_resolved"] + r.stats["calls_unresolved"]
    g.meta["stats"] = {
        **g.counts(),
        "files": {"python": len(modules), "docs": len(doc_files), "skipped": len(skipped)},
        "skipped": skipped[:50],
        "source_roots": sorted(roots),
        **dict(r.stats),
        "call_resolution_rate": round(r.stats["calls_resolved"] / resolvable, 3) if resolvable else None,
    }
    return g
