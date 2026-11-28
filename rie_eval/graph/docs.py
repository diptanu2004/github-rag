"""Split markdown into heading sections and find the code symbols they mention."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
MIN_MENTION_CHARS = 3


@dataclass
class Section:
    title: str
    level: int              # 0 for text before the first heading
    start_line: int
    end_line: int
    heading_path: list
    chars: int = 0
    mentions: list = field(default_factory=list)  # [(symbol text, line)]


def slugify(title):
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "section"


def _mentions(line, lineno):
    out = []
    for m in INLINE_CODE_RE.finditer(line):
        text = m.group(1).strip()
        if text.endswith("()"):
            text = text[:-2]
        if len(text) >= MIN_MENTION_CHARS and SYMBOL_RE.fullmatch(text):
            out.append((text, lineno))
    return out


def split_markdown(text: str) -> list[Section]:
    """One section per heading, running to the line before the next heading of
    any level. Headings inside fenced code blocks are ignored. Text before the
    first heading becomes an "(intro)" section when it isn't blank."""
    lines = text.splitlines()
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    current = Section("(intro)", 0, 1, 0, [])
    in_fence = False

    def close(end):
        # Trim trailing blank lines so the span covers only real content.
        while end >= current.start_line and not lines[end - 1].strip():
            end -= 1
        current.end_line = end
        body = lines[current.start_line - 1 : end]
        current.chars = sum(len(b) for b in body)
        if end >= current.start_line and (current.level > 0 or current.chars > 0):
            sections.append(current)

    for i, line in enumerate(lines, start=1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = HEADING_RE.match(line)
        if m:
            close(i - 1)
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current = Section(title, level, i, i, [t for _, t in stack])
            continue
        current.mentions.extend(_mentions(line, i))
    close(len(lines))
    return sections
