"""Sample manifest -> golden question set.

For each sampled item:
  1. stale?     every evidence span must still hash to what the graph recorded
  2. generate   generator LLM writes question + key facts (one retry with the reason)
  3. check      deterministic checks (format, grounded, two-hop, leak, ambiguous)
  4. answer     checker LLM answers from all gold excerpts (A) and, for two-hop
                items, from the first excerpt only (B)
  5. judge      judge LLM marks which key facts A and B contain and rates the question
A rejected item is replaced by the next backup from its stratum (Sample.replace).
Finally near-duplicate questions are dropped and replaced the same way.
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..llm import LLMError
from . import prompts
from .checks import NameIndex, Rejected, check_generation, evaluate_verdict, parse_json
from .dedup import near_duplicates

DEDUP_ROUNDS = 3
CHARS_PER_TOKEN = 4
EST_OUTPUT = {"generator": 900, "checker": 300, "judge": 200}  # tokens per call incl. reasoning, rough


class RunRefused(RuntimeError):
    """The sample, graph and checkout don't describe the same code."""


def spread(items, n):
    """n items taken round-robin across strata, alternating pools (code,
    two-hop, docs), so a smoke run sees every kind of item."""
    if not n:
        return list(items)
    groups = defaultdict(list)
    for it in items:
        groups[it["stratum"]].append(it)
    rank = defaultdict(int)
    order = []
    for key in sorted(groups):
        pool = groups[key][0]["pool"]
        order.append((rank[pool], pool, key))
        rank[pool] += 1
    out, keys = [], [k for _, _, k in sorted(order)]
    while len(out) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop(0))
    return out


def style_for(item, named_share):
    if item["pool"] != "code":
        return "doc" if item["pool"] == "doc" else "two_hop"
    h = int(hashlib.sha1(item["id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "named" if h < named_share else "behavioural"


@dataclass
class RunResult:
    golden: list = field(default_factory=list)
    rejected: list = field(default_factory=list)       # [{id, stratum, reason, question?}]
    status: str = "complete"
    error: str | None = None
    warnings: list = field(default_factory=list)
    seconds: float = 0.0


class QuestionRun:
    def __init__(self, sample, graph, checkout, cfg, generator=None, checker=None, judge=None,
                 embed=None, log=print):
        self.sample, self.graph, self.checkout, self.cfg = sample, graph, checkout, cfg
        self.gen, self.checker, self.judge = generator, checker, judge
        self.embed = embed
        self.log = log
        self.index = NameIndex(graph)

    # -- preflight --------------------------------------------------------------
    def preflight(self):
        """Refuse when sample, graph and checkout disagree; return warnings."""
        meta, warnings = self.sample.meta, []
        if meta.get("graph") != self.graph.meta.get("name"):
            raise RunRefused(f"sample is for graph {meta.get('graph')!r}, not {self.graph.meta.get('name')!r}")
        if meta.get("commit") != self.graph.meta.get("commit"):
            raise RunRefused("sample and graph were made from different commits; resample")
        head, dirty = self.checkout.head()
        if meta.get("commit"):
            if head is None:
                raise RunRefused(f"{self.checkout.root} is not a git checkout; the sample is pinned to "
                                 f"commit {meta['commit'][:12]}")
            if head != meta["commit"]:
                raise RunRefused(f"checkout is at {head[:12]} but the sample is pinned to {meta['commit'][:12]}; "
                                 f"check out that commit or rebuild graph and sample")
            if dirty:
                warnings.append("checkout has uncommitted changes; spans whose text changed are dropped")
        else:
            warnings.append("sample is not pinned to a commit; only span hashes guard against changed code")
        if self.cfg.llm_checks and self.judge is not None and self.gen is not None \
                and self.judge.label == self.gen.label:
            warnings.append(f"judge and generator are the same model ({self.gen.label}); "
                            f"it may grade its own questions too kindly")
        return warnings

    # -- one item -----------------------------------------------------------------
    def excerpts(self, item):
        out = []
        for i, ev in enumerate(item["evidence"], 1):
            # Focus lines (call sites, mention lines) live in the first span.
            focus = item.get("focus_lines", []) if i == 1 else ()
            out.append(self.checkout.excerpt(i, ev, focus, self.cfg.max_span_lines))
        return out

    def process(self, item):
        """-> golden record; raises Rejected (item-level) or LLMError."""
        for ev in item["evidence"]:
            if not self.checkout.fresh(ev):
                raise Rejected(f"stale: {ev['path']}:{ev['start_line']}-{ev['end_line']} changed since the graph was built")
        excerpts = self.excerpts(item)
        style = style_for(item, self.cfg.named_share)
        messages = prompts.generation_messages(item, self.graph, excerpts, style)

        record, reason = None, None
        for _ in range(self.cfg.gen_attempts):
            reply = self.gen.complete(messages, json_mode=True, max_tokens=self.cfg.gen_max_tokens,
                                      temperature=self.cfg.gen_temperature)
            try:
                record = check_generation(parse_json(reply.text), item, self.graph, excerpts,
                                          self.checkout, self.index, style)
                break
            except Rejected as e:
                reason = str(e)
                messages = messages + [{"role": "assistant", "content": reply.text or "(empty)"},
                                       prompts.retry_message(reason)]
        if record is None:
            raise Rejected(reason)

        checks = {"deterministic": "passed"}
        if self.cfg.llm_checks:
            checks.update(self.llm_checks(record, item, excerpts))
        return self.golden_record(item, record, checks)

    def llm_checks(self, record, item, excerpts):
        q, facts = record["question"], record["key_facts"]
        answers = {"A": self.checker.complete(prompts.check_messages(q, excerpts),
                                              max_tokens=self.cfg.check_max_tokens).text}
        if item["hops"] == 2:
            answers["B"] = self.checker.complete(prompts.check_messages(q, excerpts[:1]),
                                                 max_tokens=self.cfg.check_max_tokens).text
        messages = prompts.judge_messages(q, facts, answers)
        for attempt in range(2):
            reply = self.judge.complete(messages, json_mode=True, max_tokens=self.cfg.judge_max_tokens)
            try:
                return evaluate_verdict(parse_json(reply.text), facts, item["hops"])
            except Rejected as e:
                # A malformed verdict (bad JSON, wrong number of booleans) is the
                # judge's mistake, not the question's: ask once more.
                if not str(e).startswith(("judge:", "invalid JSON", "reply has no JSON", "empty reply")) \
                        or attempt == 1:
                    raise
                messages = messages + [{"role": "assistant", "content": reply.text or "(empty)"},
                                       prompts.retry_message(str(e))]

    def golden_record(self, item, record, checks):
        meta = self.sample.meta
        return {
            "id": item["id"], "repo": meta.get("graph"), "commit": meta.get("commit"),
            "type": item["kind"], "pool": item["pool"], "hops": item["hops"],
            "stratum": item["stratum"], "area": item["area"], "weight": None,
            "question": record["question"], "template_question": prompts.template_question(item, self.graph),
            "style": record["style"], "difficulty": record["difficulty"],
            "key_facts": [{k: f[k] for k in ("fact", "path", "start_line", "end_line")} for f in record["key_facts"]],
            "gold_evidence": [{k: e[k] for k in ("path", "start_line", "end_line", "node")} for e in item["evidence"]],
            "nodes": item["nodes"], "label": item["label"],
            "generator": self.gen.label,
            "checker": self.checker.label if self.cfg.llm_checks else None,
            "judge": self.judge.label if self.cfg.llm_checks else None,
            "checks": checks,
        }

    # -- the run ------------------------------------------------------------------
    def run(self) -> RunResult:
        started = time.monotonic()
        result = RunResult(warnings=self.preflight())
        for w in result.warnings:
            self.log(f"warning: {w}")
        queue = spread(self.sample.items, self.cfg.limit)
        accepted = {}
        try:
            self._drain(queue, accepted, result)
            for _ in range(DEDUP_ROUNDS):
                dups = self._duplicates(accepted)
                if not dups:
                    break
                for item_id, other, sim in dups:
                    record = accepted.pop(item_id)
                    self._reject(item_id, record["stratum"], f"duplicate: {sim} similar to {other}",
                                 record["question"], queue, result)
                self._drain(queue, accepted, result)
        except LLMError as e:
            result.status, result.error = "incomplete", str(e)
            self.log(f"stopped: {e}")
        result.golden = self._weighted(list(accepted.values()))
        result.seconds = round(time.monotonic() - started, 1)
        return result

    def _drain(self, queue, accepted, result):
        while queue:
            item = queue.pop(0)
            try:
                accepted[item["id"]] = self.process(item)
                self.log(f"  ok   {item['id']}  {item['stratum']}  {accepted[item['id']]['question'][:90]}")
            except Rejected as e:
                self._reject(item["id"], item["stratum"], str(e), None, queue, result)
            except LLMError as e:
                if e.fatal:
                    queue.insert(0, item)
                    raise
                self._reject(item["id"], item["stratum"], f"llm: {e}", None, queue, result)

    def _reject(self, item_id, stratum, reason, question, queue, result):
        self.log(f"  drop {item_id}  {stratum}  {reason}")
        result.rejected.append({"id": item_id, "stratum": stratum, "reason": reason, "question": question})
        new = self.sample.replace(item_id, reason)
        if new is not None:
            queue.append(new)

    def _duplicates(self, accepted):
        if self.embed is None or len(accepted) < 2:
            return []
        ids = list(accepted)
        pairs = near_duplicates([accepted[i]["question"] for i in ids], self.embed, self.cfg.dedup_threshold)
        out, dropped = [], set()
        for i, j, sim in pairs:
            if ids[i] not in dropped and ids[j] not in dropped:
                dropped.add(ids[j])
                out.append((ids[j], ids[i], sim))
        return out

    def _weighted(self, golden):
        """weight = stratum size / accepted items in it (inverse sampling rate)."""
        eligible = {s["key"]: s["eligible"] for s in self.sample.strata}
        per = Counter(g["stratum"] for g in golden)
        for g in golden:
            g["weight"] = round(eligible[g["stratum"]] / per[g["stratum"]], 3)
        return sorted(golden, key=lambda g: (g["pool"], g["stratum"], g["id"]))

    # -- estimate (dry run) ------------------------------------------------------------
    def estimate(self):
        """Prompts and a rough token count, without calling any LLM."""
        queue = spread(self.sample.items, self.cfg.limit)
        tokens, calls, prompts_out = Counter(), Counter(), []
        for item in queue:
            if not all(self.checkout.fresh(ev) for ev in item["evidence"]):
                prompts_out.append((item, None))
                continue
            excerpts = self.excerpts(item)
            msgs = prompts.generation_messages(item, self.graph, excerpts, style_for(item, self.cfg.named_share))
            prompt_tokens = sum(len(m["content"]) for m in msgs) // CHARS_PER_TOKEN
            tokens["generator"] += prompt_tokens + EST_OUTPUT["generator"]
            calls["generator"] += 1
            if self.cfg.llm_checks:
                source = sum(len(e.text) for e in excerpts) // CHARS_PER_TOKEN
                first = len(excerpts[0].text) // CHARS_PER_TOKEN
                n_check = 2 if item["hops"] == 2 else 1
                tokens["checker"] += source + (first if n_check == 2 else 0) + n_check * (150 + EST_OUTPUT["checker"])
                calls["checker"] += n_check
                tokens["judge"] += 600 + EST_OUTPUT["judge"]
                calls["judge"] += 1
            prompts_out.append((item, msgs))
        return {"calls": dict(calls), "tokens": dict(tokens)}, prompts_out


def summarize(result: RunResult, sample, cfg, clients: dict):
    """The run report (JSON-ready)."""
    reasons = Counter(r["reason"].split(":", 1)[0] for r in result.rejected)
    by_stratum = defaultdict(lambda: {"accepted": 0, "rejected": 0})
    for g in result.golden:
        by_stratum[g["stratum"]]["accepted"] += 1
    for r in result.rejected:
        by_stratum[r["stratum"]]["rejected"] += 1
    target = cfg.limit or sample.config["n"]
    return {
        "status": result.status, "error": result.error, "warnings": result.warnings,
        "graph": sample.meta.get("graph"), "commit": sample.meta.get("commit"),
        "config": cfg.to_dict(),
        "llms": {role: c.label for role, c in clients.items() if c is not None},
        "counts": {"target": target, "accepted": len(result.golden), "rejected": len(result.rejected),
                   "accept_rate": round(len(result.golden) / max(1, len(result.golden) + len(result.rejected)), 3),
                   "hops": dict(Counter(g["hops"] for g in result.golden)),
                   "styles": dict(Counter(g["style"] for g in result.golden))},
        "rejections": dict(reasons.most_common()),
        "by_stratum": dict(sorted(by_stratum.items())),
        "usage": {c.label: dict(c.stats) for c in {id(c): c for c in clients.values() if c is not None}.values()},
        "seconds": result.seconds,
        "rejected_items": result.rejected,
    }
