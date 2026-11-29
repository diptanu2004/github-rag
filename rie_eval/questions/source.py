"""Reading gold spans from the repo checkout.

Every span is checked against the text hash recorded when the graph was
built; a span whose text changed is never shown to an LLM. Long spans are
shown as windows (head + context around the lines that matter, e.g. a call
site), and each excerpt remembers which lines it showed so key facts can only
cite lines the generator actually saw.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from backend.app.services.path_safety import UnsafePathError, is_link, is_within

from ..graph.model import span_hash

HEAD_LINES = 25
FOCUS_CONTEXT = 25


@dataclass
class Excerpt:
    index: int                      # 1-based, as the prompts number them
    path: str
    start_line: int
    end_line: int
    shown: list = field(default_factory=list)   # [(first, last)] line ranges in the prompt
    text: str = ""

    def shows(self, a, b):
        return any(s <= a and b <= e for s, e in self.shown)

    def lines_text(self, lines, a, b):
        return "\n".join(lines[a - 1 : b])


def shown_ranges(start, end, focus=(), max_lines=150):
    if end - start + 1 <= max_lines:
        return [(start, end)]
    head = min(HEAD_LINES, max(1, max_lines // 3))  # leave room for the focus windows
    ranges = [(start, min(end, start + head - 1))]
    budget = max_lines - (ranges[0][1] - ranges[0][0] + 1)
    for f in sorted(set(focus)):
        if start <= f <= end and budget > 0:
            # Centred on the focus line, shrunk to fit what's left of the budget.
            half = min(FOCUS_CONTEXT, (budget - 1) // 2)
            a, b = max(start, f - half), min(end, f + half)
            ranges.append((a, b))
            budget -= b - a + 1
    if len(ranges) == 1:  # nothing to focus on: the first max_lines lines
        ranges = [(start, start + max_lines - 1)]
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def render_excerpt(index, path, lines, start, end, ranges):
    out = [f'<excerpt n="{index}" path="{path}" lines="{start}-{end}">']
    prev = start - 1
    for a, b in ranges:
        if a > prev + 1:
            out.append(f"      ... lines {prev + 1}-{a - 1} not shown ...")
        out.extend(f"{n:>5} | {lines[n - 1]}" for n in range(a, b + 1))
        prev = b
    if prev < end:
        out.append(f"      ... lines {prev + 1}-{end} not shown ...")
    out.append("</excerpt>")
    return "\n".join(out)


class Checkout:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"repo checkout not found: {root}")
        self._lines = {}

    def head(self):
        """(commit sha, dirty) of the checkout itself, or (None, None) if it isn't a git repo."""
        try:
            from git import Repo

            repo = Repo(self.root)
            if Path(repo.working_tree_dir).resolve() != self.root:
                return None, None  # inside some other repo
            return repo.head.commit.hexsha, repo.is_dirty()
        except Exception:  # noqa: BLE001 - not a repo, no commits, git missing
            return None, None

    def lines(self, rel_path):
        if rel_path not in self._lines:
            full = self.root / rel_path
            if not is_within(str(self.root), str(full)) or is_link(str(full)) or not full.is_file():
                raise UnsafePathError(f"evidence path is not a file inside the checkout: {rel_path}")
            self._lines[rel_path] = full.read_text(encoding="utf-8", errors="replace").splitlines()
        return self._lines[rel_path]

    def fresh(self, ev):
        """The span's text still matches the hash from graph build time."""
        try:
            lines = self.lines(ev["path"])
        except (UnsafePathError, OSError):
            return False
        return ev.get("sha") is not None and span_hash(lines, ev["start_line"], ev["end_line"]) == ev["sha"]

    def excerpt(self, index, ev, focus=(), max_lines=150) -> Excerpt:
        lines = self.lines(ev["path"])
        ranges = shown_ranges(ev["start_line"], ev["end_line"], focus, max_lines)
        text = render_excerpt(index, ev["path"], lines, ev["start_line"], ev["end_line"], ranges)
        return Excerpt(index, ev["path"], ev["start_line"], ev["end_line"], ranges, text)
