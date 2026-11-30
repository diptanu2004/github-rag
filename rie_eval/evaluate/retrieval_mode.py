"""Retrieval-only evaluation: golden set -> per-question metrics + report.

No LLM is involved (unless query rewriting is turned on): every number is
computed from line overlap between retrieved chunks and the gold spans.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from .metrics import KS, breakdown, item_metrics, summarize

METRICS = (["rr"] + [f"hit@{k}" for k in KS] + [f"full@{k}" for k in KS] + [f"file_recall@{k}" for k in KS]
           + ["ctx_hit", "ctx_full", "fact_coverage"])
BREAKDOWN_METRICS = ("hit@1", "hit@5", "hit@20", "rr", "full@5", "ctx_hit", "ctx_full", "fact_coverage")
BREAKDOWN_KEYS = ("hops", "type", "style", "area", "difficulty", "file_filter")


class EvalRefused(RuntimeError):
    pass


def load_golden(path):
    items = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not items:
        raise EvalRefused(f"{path} has no items")
    commits = {i.get("commit") for i in items}
    repos = {i.get("repo") for i in items}
    if len(commits) != 1 or len(repos) != 1:
        raise EvalRefused("a golden set must come from one repo at one commit")
    return items


def run(items, retriever, log=print):
    rows = []
    started = time.monotonic()
    for n, item in enumerate(items, 1):
        candidates, context, info = retriever.retrieve(item["question"])
        m = item_metrics(candidates, context, item)
        rows.append({
            "id": item["id"], "question": item["question"], "type": item["type"], "pool": item["pool"],
            "hops": item["hops"], "style": item["style"], "area": item["area"], "stratum": item["stratum"],
            "difficulty": item.get("difficulty"), "weight": item.get("weight") or 1.0,
            "file_filter": "on" if info.get("detected_file") else "off",
            "detected_file": info.get("detected_file"), "rewritten_query": info.get("rewritten_query"),
            "context_tokens": info.get("context_tokens"),
            "gold": [{k: s[k] for k in ("path", "start_line", "end_line")} for s in item["gold_evidence"]],
            "top": [asdict(c) for c in candidates[:5]],
            "context": [asdict(c) for c in context],
            **m,
        })
        if n % 20 == 0:
            log(f"  {n}/{len(items)} questions")
    seconds = round(time.monotonic() - started, 1)
    return rows, seconds


def build_report(rows, meta):
    report = {
        **meta,
        "questions": len(rows),
        "overall": summarize(rows, METRICS),
        "by": {key: breakdown(rows, key, BREAKDOWN_METRICS) for key in BREAKDOWN_KEYS},
        "misses": [{"id": r["id"], "question": r["question"], "type": r["type"], "gold": r["gold"],
                    "top3": [f"{c['path']}:{c['start_line']}-{c['end_line']}" for c in r["top"][:3]],
                    "detected_file": r["detected_file"]}
                   for r in rows if r["rank"] is None],
    }
    two_hop = [r for r in rows if r["hops"] == 2]
    if two_hop:
        report["two_hop"] = summarize(two_hop, [f"full@{k}" for k in KS] + ["ctx_full"])
    return report


def _fmt(entry, weighted=False):
    if entry is None:
        return "-"
    v = entry["weighted" if weighted else "mean"]
    ci = entry.get("weighted_ci" if weighted else "ci")
    return f"{v:.3f}" + (f" ({ci[0]:.2f}-{ci[1]:.2f})" if ci else "")


def render_markdown(report):
    o = report["overall"]
    lines = [
        f"# Retrieval-only evaluation: {report['repo']} @ {report['commit'][:12]}",
        "",
        f"{report['questions']} questions from `{report['golden']}`; repo id `{report['repo_id']}`; "
        f"query rewrite {'on' if report['rewrite'] else 'off'}; index spot check "
        f"{report['index_check']['matched']}/{report['index_check']['checked']} chunks match the checkout.",
        "",
        "A hit is a retrieved chunk from the gold file whose lines overlap a gold span. "
        "Candidates are the top 20 from Chroma; context is what `merge_node` passes to the answering LLM. "
        "95% bootstrap intervals in brackets; weighted = repo-weighted by stratum.",
        "",
        "| Metric | Mean | Weighted |",
        "|---|---|---|",
    ]
    for m in ("hit@1", "hit@3", "hit@5", "hit@10", "hit@20", "rr", "file_recall@5", "full@5", "full@20",
              "ctx_hit", "ctx_full", "fact_coverage"):
        if m in o:
            name = "MRR@20" if m == "rr" else m
            lines.append(f"| {name} | {_fmt(o[m])} | {_fmt(o[m], True)} |")
    if "two_hop" in report:
        t = report["two_hop"]
        lines += ["", f"Two-hop questions ({t['full@5']['n']}): every gold span retrieved: "
                      f"full@5 {t['full@5']['mean']:.3f}, full@20 {t['full@20']['mean']:.3f}, "
                      f"in context {t['ctx_full']['mean']:.3f}."]
    for key in ("hops", "type", "style", "area", "file_filter"):
        rows = report["by"][key]
        lines += ["", f"## By {key}", "", "| " + key + " | n | hit@1 | hit@5 | hit@20 | MRR | full@5 | ctx_hit | ctx_full | fact cov. |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for g, r in rows.items():
            lines.append(f"| {g} | {r['n']} | {r['hit@1']:.2f} | {r['hit@5']:.2f} | {r['hit@20']:.2f} | {r['rr']:.2f} | "
                         f"{r['full@5']:.2f} | {r['ctx_hit']:.2f} | {r['ctx_full']:.2f} | "
                         f"{(r['fact_coverage'] if r['fact_coverage'] is not None else 0):.2f} |")
    misses = report["misses"]
    lines += ["", f"## Misses: no gold span in the top 20 ({len(misses)})", ""]
    for m in misses[:40]:
        gold = ", ".join(f"{g['path']}:{g['start_line']}-{g['end_line']}" for g in m["gold"])
        lines.append(f"- **{m['type']}** {m['question']}  \n  gold: `{gold}`; top 3: "
                     + ", ".join(f"`{t}`" for t in m["top3"]))
    return "\n".join(lines) + "\n"
