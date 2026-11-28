"""Extract definitions, imports and call sites from one Python file.

Facts only, no cross-file resolution; build.py resolves names once every module
is parsed. Spans follow the backend chunker: a definition starts at its first
decorator line, so gold spans and chunk spans line up.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

MAX_TEXT = 300  # cap on signature/docstring text stored per node


@dataclass
class ImportRec:
    line: int
    module: str | None      # absolute dotted name, or a path-based name when relative
    relative: bool
    name: str | None        # `from module import name`; None for `import module`
    local: str              # name bound in this module ("*" for star imports)


@dataclass
class DefFacts:
    kind: str               # class | function | method
    qualname: str           # within the module, e.g. "APIRouter.get"
    name: str
    start_line: int
    end_line: int
    parent: str | None      # qualname of the enclosing class
    attrs: dict = field(default_factory=dict)
    bases: list = field(default_factory=list)
    calls: list = field(default_factory=list)   # [(target, line)]


@dataclass
class ModuleFacts:
    pathname: str           # dotted path from the repo root, e.g. "src.pkg.mod"
    path: str               # POSIX path relative to the repo root
    is_package: bool
    n_lines: int
    docstring: str
    defs: list = field(default_factory=list)
    imports: list = field(default_factory=list)
    calls: list = field(default_factory=list)   # module-level call sites
    generated: bool = False


def _short(text, limit=MAX_TEXT):
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _summary(docstring):
    """First paragraph of a docstring, whitespace-collapsed."""
    if not docstring:
        return ""
    return _short(docstring.strip().split("\n\n", 1)[0])


def _start(node):
    return min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])


def _is_docstring(stmt):
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _is_trivial(body):
    """Docstring-only, `pass`, `...`, `raise NotImplementedError`, or returning a
    bare constant/name. Such definitions make weak eval questions."""
    stmts = [s for s in body if not _is_docstring(s)]
    if not stmts:
        return True
    if len(stmts) > 1:
        return False
    s = stmts[0]
    if isinstance(s, ast.Pass):
        return True
    if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
        return True
    if isinstance(s, ast.Raise):
        exc = s.exc.func if isinstance(s.exc, ast.Call) else s.exc
        return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"
    if isinstance(s, ast.Return):
        return s.value is None or isinstance(s.value, (ast.Constant, ast.Name, ast.Attribute))
    return False


def call_target(func):
    """Normalise a call's callee: ("name", "f"), ("dotted", "a.b.f"), ("super", "m").
    None for callees static analysis can't name (`f()()`, `x[0]()`, lambdas)."""
    if isinstance(func, ast.Name):
        return ("name", func.id)
    if isinstance(func, ast.Attribute):
        v = func.value
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super":
            return ("super", func.attr)
        parts = []
        while isinstance(func, ast.Attribute):
            parts.append(func.attr)
            func = func.value
        if isinstance(func, ast.Name):
            parts.append(func.id)
            return ("dotted", ".".join(reversed(parts)))
    return None


def _calls_in(*nodes):
    out = []
    for root in nodes:
        if root is None:
            continue
        for sub in ast.walk(root):
            if isinstance(sub, ast.Call):
                target = call_target(sub.func)
                if target:
                    out.append((target, sub.lineno))
    return out


class _Visitor:
    def __init__(self, facts: ModuleFacts):
        self.facts = facts
        self.defs_by_qualname: dict[str, DefFacts] = {}

    def scope_calls(self, scope, calls):
        if scope is None:
            self.facts.calls.extend(calls)
        else:
            self.defs_by_qualname[scope].calls.extend(calls)

    def visit_block(self, stmts, scope):
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.visit_function(stmt, scope)
            elif isinstance(stmt, ast.ClassDef):
                self.visit_class(stmt, scope)
            elif any(isinstance(v, list) and v and isinstance(v[0], ast.stmt) for _, v in ast.iter_fields(stmt)):
                self.visit_compound(stmt, scope)  # if / try / with / for / match at module or class level
            else:
                self.scope_calls(scope, _calls_in(stmt))

    def visit_compound(self, node, scope):
        for _, value in ast.iter_fields(node):
            items = value if isinstance(value, list) else [value]
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                self.visit_block(value, scope)
                continue
            for item in items:
                if isinstance(item, (ast.excepthandler, ast.match_case)):
                    self.visit_compound(item, scope)
                elif isinstance(item, ast.AST):
                    self.scope_calls(scope, _calls_in(item))

    def _add(self, d: DefFacts):
        # Keep the first definition of a repeated qualname (property setters,
        # TYPE_CHECKING branches); later ones are still recorded as their own nodes.
        self.facts.defs.append(d)
        self.defs_by_qualname.setdefault(d.qualname, d)
        return d.qualname if self.defs_by_qualname[d.qualname] is d else None

    def visit_function(self, node, scope):
        parent_is_class = scope is not None and self.defs_by_qualname[scope].kind == "class"
        if scope is not None and not parent_is_class:
            return  # unreachable: functions are visited without descending into bodies
        qual = f"{scope}.{node.name}" if scope else node.name
        sig = f"({ast.unparse(node.args)})"
        if node.returns is not None:
            sig += f" -> {ast.unparse(node.returns)}"
        body_start = next((s.lineno for s in node.body if not _is_docstring(s)), node.end_lineno)
        d = DefFacts(
            kind="method" if parent_is_class else "function",
            qualname=qual,
            name=node.name,
            start_line=_start(node),
            end_line=node.end_lineno,
            parent=scope if parent_is_class else None,
            attrs={
                "signature": _short(sig),
                "docstring": _summary(ast.get_docstring(node)),
                "decorators": [_short(ast.unparse(x), 80) for x in node.decorator_list],
                "is_async": isinstance(node, ast.AsyncFunctionDef),
                "body_loc": node.end_lineno - body_start + 1,
                "trivial": _is_trivial(node.body),
            },
            # Nested functions and lambdas count as part of this definition.
            calls=_calls_in(*node.body, *node.args.defaults, *node.args.kw_defaults),
        )
        self._add(d)
        # Decorators run when the enclosing scope executes, not when this function is called.
        self.scope_calls(scope, _calls_in(*node.decorator_list))

    def visit_class(self, node, scope):
        qual = f"{scope}.{node.name}" if scope else node.name
        d = DefFacts(
            kind="class",
            qualname=qual,
            name=node.name,
            start_line=_start(node),
            end_line=node.end_lineno,
            parent=scope,
            attrs={
                "docstring": _summary(ast.get_docstring(node)),
                "decorators": [_short(ast.unparse(x), 80) for x in node.decorator_list],
                "trivial": _is_trivial(node.body),
            },
            bases=[ast.unparse(b) for b in node.bases],
        )
        key = self._add(d)
        self.scope_calls(scope, _calls_in(*node.decorator_list, *node.bases, *node.keywords))
        if key is not None:
            self.visit_block(node.body, key)


def _imports(tree, pathname, is_package):
    package = pathname if is_package else pathname.rpartition(".")[0]
    recs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                # `import a.b.c` binds `a`; `import a.b.c as d` binds `d` to a.b.c.
                local = a.asname or a.name.split(".")[0]
                recs.append(ImportRec(node.lineno, a.name, False, None, local))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                if node.level - 1 > len(parts):
                    base = None  # relative import above the repo root
                else:
                    keep = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(keep + ([node.module] if node.module else []))
                module, relative = base, True
            else:
                module, relative = node.module, False
            for a in node.names:
                local = "*" if a.name == "*" else (a.asname or a.name)
                # The alias's own line: the line naming it in a multi-line import.
                recs.append(ImportRec(getattr(a, "lineno", node.lineno), module, relative, a.name, local))
    return recs


def extract_module(source: str, path: str, pathname: str, is_package: bool) -> ModuleFacts:
    """Parse one file. Raises SyntaxError/ValueError for unparsable source."""
    tree = ast.parse(source, filename=path)
    head = "\n".join(source.splitlines()[:5]).lower()
    facts = ModuleFacts(
        pathname=pathname,
        path=path,
        is_package=is_package,
        n_lines=max(1, source.count("\n") + (0 if source.endswith("\n") else 1)),
        docstring=_summary(ast.get_docstring(tree)),
        generated="generated by" in head or "do not edit" in head,
    )
    _Visitor(facts).visit_block(tree.body, None)
    facts.imports = _imports(tree, pathname, is_package)
    return facts
