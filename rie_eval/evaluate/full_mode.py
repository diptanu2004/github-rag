"""Full-pipeline evaluation: retrieval -> the backend's generation (answerer of
choice) -> judge. Two passes share one cache, so the GPU answerer can be shut
down before the (slower, rate-limited) judging:

  phase "answer": retrieve + answer every question (needs the answerer)
  phase "all":    answer (from the cache when already done) + judge
"""
from __future__ import annotations

import statistics
import time
from collections import Counter

from ..llm import LLMError
from ..questions.checks import Rejected
from . import judging
from .metrics import breakdown, item_metrics, summarize

ANSWER_METRICS = ("completeness", "correct", "claim_accuracy", "faithfulness", "relevance", "refusal",
                  "answer_ok", "cites", "citation_in_context", "cites_gold")
RETRIEVAL_METRICS = ("hit@5", "ctx_hit", "ctx_full", "fact_coverage")
CI_METRICS = ("completeness", "correct", "faithfulness", "answer_ok", "ctx_full")
BREAKDOWN_METRICS = ("completeness", "correct", "faithfulness", "answer_ok", "ctx_full", "refusal")


def gold_text(checkout, item, max_lines=150):
    return "\n\n".join(checkout.excerpt(i, ev, max_lines=max_lines).text
                       for i, ev in enumerate(item["gold_evidence"], 1))


def run(items, answerer, judge_client, checkout, phase="all", judge_max_tokens=2048, log=print):
    """-> (rows, status, error, seconds). A fatal LLM error stops the run and
    keeps the rows done so far (every finished call is cached)."""
    rows, started = [], time.monotonic()
    status, error = "complete", None
    for n, item in enumerate(items, 1):
        try:
            a = answerer.answer(item["question"])
        except LLMError as e:
            status, error = "incomplete", f"answerer: {e}"
            break
        m = item_metrics(a["candidates"], a["context"], item)
        gold_paths = {s["path"] for s in item["gold_evidence"]}
        context_paths = {c.path for c in a["context"] if c.path}
        row = {
            "id": item["id"], "question": item["question"], "type": item["type"], "hops": item["hops"],
            "style": item["style"], "area": item["area"], "weight": item.get("weight") or 1.0,
            "key_facts": [f["fact"] for f in item["key_facts"]],
            "answer": a["answer"], "answer_seconds": a["seconds"], "answer_error": a["error"],
            "degraded": a["degraded"], "context_chunks": a["context_chunks"],
            **{k: m[k] for k in ("rank", "hit@5", "ctx_hit", "ctx_full", "fact_coverage")},
            **judging.citation_scores(a["answer"], context_paths, gold_paths),
            "judged": False,
        }
        if phase == "all" and not a["error"]:
            try:
                verdict, sc = judging.judge(judge_client, item["question"], a["context_text"],
                                            gold_text(checkout, item), item["key_facts"], a["answer"],
                                            max_tokens=judge_max_tokens)
                row.update(sc, verdict=verdict, judged=True)
            except Rejected as e:
                row["judge_error"] = str(e)
            except LLMError as e:
                if e.fatal:
                    rows.append(row)
                    status, error = "incomplete", f"judge: {e}"
                    break
                row["judge_error"] = f"llm: {e}"
        rows.append(row)
        log(f"  {n}/{len(items)} {item['id']}" + (
            f"  completeness {row['completeness']:.2f} correct {row['correct']:.0f} ctx_full {row['ctx_full']:.0f}"
            if row["judged"] else ("  answer error" if row["answer_error"] else "")))
    return rows, status, error, round(time.monotonic() - started, 1)


def attribution(rows):
    """Where wrong answers come from: retrieval (gold code not all in the
    context) or generation (it was there and the answer still fell short)."""
    judged = [r for r in rows if r["judged"]]
    cells = Counter()
    for r in judged:
        retrieved = "retrieval ok" if r["ctx_full"] == 1 else "retrieval missed"
        answered = "answer ok" if r["answer_ok"] == 1 else "answer wrong"
        cells[f"{retrieved}, {answered}"] += 1
    return {"judged": len(judged), **dict(sorted(cells.items()))}


def build_report(rows, meta):
    judged = [r for r in rows if r["judged"]]
    times = [r["answer_seconds"] for r in rows if r.get("answer_seconds") is not None]
    report = {
        **meta,
        "questions": len(rows),
        "judged": len(judged),
        "answer_errors": sum(bool(r["answer_error"]) for r in rows),
        "judge_errors": sum("judge_error" in r for r in rows),
        "degraded": sum(r["degraded"] for r in rows),
        "answer_seconds": {"median": round(statistics.median(times), 1) if times else None,
                           "p90": round(sorted(times)[int(0.9 * (len(times) - 1))], 1) if times else None},
        "overall": summarize(judged, ANSWER_METRICS + RETRIEVAL_METRICS, ci=CI_METRICS),
        "attribution": attribution(rows),
        "by": {key: breakdown(judged, key, BREAKDOWN_METRICS) for key in ("hops", "style", "type")},
        "generation_failures": [
            {"id": r["id"], "question": r["question"], "completeness": r["completeness"],
             "missing": [f for f, lab in zip(r["key_facts"], r["verdict"]["key_facts"]) if lab != "stated"],
             "refused": bool(r["refusal"])}
            for r in judged if r["ctx_full"] == 1 and r["answer_ok"] == 0],
    }
    return report


def _cell(entry, key="mean"):
    if not entry:
        return "-"
    ci = entry.get("ci") if key == "mean" else entry.get("weighted_ci")
    return f"{entry[key]:.3f}" + (f" ({ci[0]:.2f}-{ci[1]:.2f})" if ci else "")


def render_markdown(report):
    o = report["overall"]
    lines = [
        f"# Full-pipeline evaluation: {report['repo']} @ {report['commit'][:12]}",
        "",
        f"{report['questions']} questions ({report['judged']} judged) from `{report['golden']}`. "
        f"Answerer `{report['answerer']}` through the backend's own generation node; judge `{report['judge']}`. "
        f"Answer errors {report['answer_errors']}, judge errors {report['judge_errors']}, "
        f"context halved {report['degraded']}; answer time median {report['answer_seconds']['median']} s, "
        f"p90 {report['answer_seconds']['p90']} s.",
        "",
        "The judge labels key facts and claims; scores are computed from its labels. "
        "Brackets: 95% bootstrap interval.",
        "",
        "| Metric | Mean | Weighted |",
        "|---|---|---|",
    ]
    names = {"answer_ok": "answer ok (complete and correct)", "ctx_full": "all gold code in context",
             "cites": "answer cites a file", "citation_in_context": "cited files that were in context",
             "cites_gold": "cites a gold file"}
    for m in ("answer_ok", "completeness", "correct", "claim_accuracy", "faithfulness", "relevance", "refusal",
              "cites", "citation_in_context", "cites_gold", "ctx_full", "fact_coverage"):
        if m in o:
            lines.append(f"| {names.get(m, m)} | {_cell(o[m])} | {_cell(o[m], 'weighted')} |")
    att = report["attribution"]
    lines += ["", "## Where wrong answers come from", "",
              "| | answer ok | answer wrong |", "|---|---|---|"]
    for ret in ("retrieval ok", "retrieval missed"):
        lines.append(f"| {ret} (all gold code in context: {'yes' if ret == 'retrieval ok' else 'no'}) | "
                     f"{att.get(f'{ret}, answer ok', 0)} | {att.get(f'{ret}, answer wrong', 0)} |")
    for key in ("hops", "style", "type"):
        lines += ["", f"## By {key}", "",
                  f"| {key} | n | answer ok | completeness | correct | faithfulness | all gold in context | refusal |",
                  "|---|---|---|---|---|---|---|---|"]
        for g, r in report["by"][key].items():
            def f(v):
                return "-" if v is None else f"{v:.2f}"
            lines.append(f"| {g} | {r['n']} | {f(r['answer_ok'])} | {f(r['completeness'])} | {f(r['correct'])} | "
                         f"{f(r['faithfulness'])} | {f(r['ctx_full'])} | {f(r['refusal'])} |")
    fails = report["generation_failures"]
    lines += ["", f"## Generation failures: gold code was in context, answer fell short ({len(fails)})", ""]
    for g in fails[:30]:
        lines.append(f"- {g['question']}  \n  completeness {g['completeness']:.2f}"
                     + ("; refused" if g["refused"] else "")
                     + ("; not stated: " + "; ".join(g["missing"][:3]) if g["missing"] else ""))
    return "\n".join(lines) + "\n"
