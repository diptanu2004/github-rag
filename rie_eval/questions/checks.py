"""Quality checks on a generated question.

Deterministic (code, run first, free):
  format      JSON shape, ends with "?", <= 45 words, not yes/no, 2-4 key facts
  grounded    each fact cites lines that were shown, and code names it quotes appear on those lines
  two-hop     at least one fact from each excerpt
  leak        two-hop questions don't name the second node; "behavioural" ones don't name their own
  ambiguous   a code name in the question matching several symbols (e.g. `__init__`) is rejected

LLM-judged (run after): answerable from the gold excerpts, not answerable from
the first excerpt alone (two-hop), and question quality (yes/no, trivial,
unclear, several questions in one).
"""
from __future__ import annotations

import builtins
import json
import keyword
import re
from collections import defaultdict

MAX_WORDS = 45
MAX_FACT_LINES = 30
YES_NO = re.compile(r"^\s*(is|are|does|do|did|can|could|should|will|would|has|have|was|were)\b", re.I)
BACKTICKS = re.compile(r"`([^`]+)`")
IDENT = re.compile(r"^[A-Za-z_][\w.]*$")
DIFFICULTIES = ("easy", "medium", "hard")
LINE_ASIDE = re.compile(r"\s*\((?:see )?lines?\s*[\d\s,\-‐-―]+\)", re.I)  # "(lines 201-205)" 


class Rejected(Exception):
    """A generated question failed a check; the message is the reason."""


# -- parsing -------------------------------------------------------------------
def parse_json(text):
    """The first JSON object in a reply (tolerates ```json fences and chatter)."""
    if not text or not text.strip():
        raise Rejected("empty reply")
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s)
    start = s.find("{")
    if start < 0:
        raise Rejected("reply has no JSON object")
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[start:])
    except json.JSONDecodeError as e:
        raise Rejected(f"invalid JSON ({e.msg})") from None
    if not isinstance(obj, dict):
        raise Rejected("reply JSON is not an object")
    return obj


# -- names -------------------------------------------------------------------------
def clean_name(token):
    t = re.sub(r"\(.*\)$", "", token.strip()).strip()
    return t if IDENT.match(t) else None


class NameIndex:
    """Code symbols by last name component, for ambiguity checks."""

    def __init__(self, graph):
        self.by_last = defaultdict(set)
        for n in graph.nodes.values():
            if n.kind == "doc":
                continue
            q = n.qualname.split("~")[0]
            self.by_last[q.rsplit(".", 1)[-1]].add(q)

    def matches(self, token):
        t = clean_name(token)
        if not t:
            return set()
        return {q for q in self.by_last.get(t.rsplit(".", 1)[-1], ()) if q == t or q.endswith("." + t)}


def names_symbol(text, name):
    """Does `text` name the symbol `name`? In code spans or as a call it always
    counts; as a plain word only when the name is distinctive (has an underscore
    or capitals), so a method `run` doesn't flag the English word "run"."""
    if not name:
        return False
    word = re.escape(name)
    for span in BACKTICKS.findall(text):
        if re.search(rf"(?<![\w]){word}(?![\w])", span):
            return True
    if re.search(rf"(?<![\w.]){word}\s*\(", text):
        return True
    distinctive = "_" in name.strip("_") or any(c.isupper() for c in name)
    return bool(distinctive and re.search(rf"(?<![\w]){word}(?![\w])", text))


# -- generation checks --------------------------------------------------------------
def item_names(item, graph):
    """Dotted names the prompt itself gives the generator (the item's nodes and
    their packages), e.g. `fastapi.security` for a re-export item whose excerpt
    is a single import line that doesn't spell the package name."""
    known = set()
    for nid in item["nodes"]:
        parts = graph.nodes[nid].qualname.split("~")[0].split(".")
        known.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
    return known


PYTHON_NAMES = set(dir(builtins)) | set(keyword.kwlist)  # `True`, `None`, `str`: not invented repo names


def _line_range(value):
    """[start, end] from [a, b], [a], "a-b" or "a" (models vary); None if unusable."""
    if isinstance(value, str):
        m = re.fullmatch(r"\s*(\d+)\s*(?:[-–]\s*(\d+))?\s*", value)
        value = [int(m.group(1)), int(m.group(2) or m.group(1))] if m else None
    if isinstance(value, list) and len(value) == 1:
        value = value * 2
    if isinstance(value, list) and len(value) == 2 and all(isinstance(x, int) for x in value):
        return value
    return None


def _given(name, known):
    return (name[: -len(".__init__")] if name.endswith(".__init__") else name) in known


def forbidden_names(item, graph):
    """Names a two-hop question must not contain: the hop the retriever has to find."""
    if item["hops"] != 2:
        return []
    second = graph.nodes[item["nodes"][1]]
    if item["kind"] == "reexport":
        q = second.qualname.split("~")[0]
        module = q.rsplit(".", 2 if second.kind == "method" else 1)[0]
        return [module, module.rsplit(".", 1)[-1]]
    return [second.name]


def check_generation(obj, item, graph, excerpts, checkout, index: NameIndex, style):
    """Validate a parsed generator reply. Returns the normalised question record
    or raises Rejected with the reason (fed back to the generator on retry)."""
    q = obj.get("question")
    if not isinstance(q, str) or not q.strip():
        raise Rejected("format: no question")
    q = " ".join(q.split())
    if not q.endswith("?"):
        raise Rejected("format: the question must end with a question mark")
    if len(q.split()) > MAX_WORDS:
        raise Rejected(f"format: the question has more than {MAX_WORDS} words")
    if YES_NO.match(q):
        raise Rejected("format: yes/no question")

    known = item_names(item, graph)
    facts = obj.get("key_facts")
    if not isinstance(facts, list) or not 2 <= len(facts) <= 4:
        raise Rejected("format: need 2 to 4 key facts")
    out_facts = []
    for f in facts:
        if not isinstance(f, dict):
            raise Rejected("format: each key fact must be an object")
        text, ex, lines = f.get("fact"), f.get("excerpt"), f.get("lines")
        if not isinstance(text, str) or not text.strip() or len(text) > 300:
            raise Rejected("format: each key fact needs a short `fact` text")
        if not isinstance(ex, int) or not 1 <= ex <= len(excerpts):
            raise Rejected(f"format: `excerpt` must be 1..{len(excerpts)}")
        lines = _line_range(lines)
        if lines is None:
            raise Rejected("format: `lines` must be [start, end]")
        a, b = lines
        e = excerpts[ex - 1]
        if a > b or b - a + 1 > MAX_FACT_LINES:
            raise Rejected(f"grounded: fact cites lines {a}-{b}; use a range of fewer than {MAX_FACT_LINES} lines")
        if not e.shows(a, b):
            raise Rejected(f"grounded: fact cites lines {a}-{b}, which excerpt {ex} does not show")
        # A quoted code name must exist in the excerpt (catches invented names).
        # It may sit a few lines outside the cited range: a fact like "`f` returns
        # X" cites the X lines, and models often cite those and not f's line.
        file_lines = checkout.lines(e.path)
        shown_text = "\n".join(e.lines_text(file_lines, s, t) for s, t in e.shown)
        for token in BACKTICKS.findall(text):
            name = clean_name(token)
            last = name.rsplit(".", 1)[-1] if name else None
            if last and last not in shown_text and not _given(name, known) and last not in PYTHON_NAMES:
                raise Rejected(f"grounded: fact quotes `{token}`, which is not in excerpt {ex}")
        fact = " ".join(LINE_ASIDE.sub("", text).split())
        out_facts.append({"fact": fact, "excerpt": ex, "path": e.path, "start_line": a, "end_line": b})

    if item["hops"] == 2 and {f["excerpt"] for f in out_facts} != {1, 2}:
        raise Rejected("two-hop: include at least one key fact from each excerpt")
    for name in forbidden_names(item, graph):
        if names_symbol(q, name):
            raise Rejected(f"leak: the question names `{name}`, which the reader should have to find")

    first = graph.nodes[item["nodes"][0]]
    actual_style = style
    if item["pool"] == "code":
        named = names_symbol(q, first.name)
        if style == "behavioural" and named:
            raise Rejected(f"leak: a behavioural question must not name `{first.name}`")
        actual_style = "named" if named else "behavioural"

    for token in BACKTICKS.findall(q):
        matches = index.matches(token)
        if len(matches) > 1:
            raise Rejected(f"ambiguous: `{token}` matches {len(matches)} symbols; qualify it "
                           f"(e.g. `{sorted(matches)[0].rsplit('.', 2)[-2]}.{clean_name(token).rsplit('.', 1)[-1]}`)")

    difficulty = obj.get("difficulty") if obj.get("difficulty") in DIFFICULTIES else "medium"
    return {"question": q, "key_facts": out_facts, "style": actual_style, "difficulty": difficulty}


# -- judge verdict -------------------------------------------------------------------
def required_facts(n):
    """All facts when there are 1-2, all but one when there are 3-4."""
    return n if n <= 2 else n - 1


def evaluate_verdict(verdict, facts, hops):
    """Judge JSON -> (summary dict). Raises Rejected with the first failing rule."""
    n = len(facts)
    answers = verdict.get("answers") if isinstance(verdict, dict) else None
    quality = verdict.get("question") if isinstance(verdict, dict) else None
    if not isinstance(answers, dict) or not isinstance(quality, dict):
        raise Rejected("judge: malformed verdict")

    def flags(label):
        v = answers.get(label)
        if not (isinstance(v, list) and len(v) == n and all(isinstance(x, bool) for x in v)):
            raise Rejected(f"judge: verdict for answer {label} is not {n} booleans")
        return v

    full = flags("A")
    summary = {"answerable": f"{sum(full)}/{n}"}
    if sum(full) < required_facts(n):
        raise Rejected(f"answerable: an answer from the gold excerpts covers only {sum(full)}/{n} key facts")
    if hops == 2:
        partial = flags("B")
        second = [i for i, f in enumerate(facts) if f["excerpt"] == 2]
        summary["first_excerpt_only"] = f"{sum(partial)}/{n}"
        if all(partial[i] for i in second):
            raise Rejected("two-hop: answerable from the first excerpt alone")
    if quality.get("yes_no") is True:
        raise Rejected("quality: yes/no question (judge)")
    if quality.get("answerable_from_name_alone") is True:
        raise Rejected("quality: answerable from names alone")
    if quality.get("clear") is False:
        raise Rejected("quality: unclear question")
    if quality.get("single_answer") is False:
        raise Rejected("quality: asks for several things")
    return summary
