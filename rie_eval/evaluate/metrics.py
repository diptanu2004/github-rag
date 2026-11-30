"""Retrieval metrics, computed in code (never by an LLM).

A retrieved chunk "hits" a gold span when it is from the same file and their
line ranges overlap. Matching on lines rather than chunk ids keeps scores
comparable when chunking changes.

Per question, over the ranked candidates (top 20) and over the merged context
(what the answering LLM actually sees):
  hit@k              any gold span is among the first k chunks
  rr                 1 / rank of the first hit (0 if none): averages to MRR
  full@k             every gold span is covered within the first k (two-hop)
  file_recall@k      share of gold files among the first k chunks' files
  ctx_hit/ctx_full   any / every gold span is in the context
  fact_coverage      share of key-fact line ranges the context covers: did the
                     lines holding the answer make it in, not just some part
                     of a 300-line class
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

KS = (1, 3, 5, 10, 20)


@dataclass(frozen=True)
class Chunk:
    path: str | None        # repo-relative POSIX path (None: outside the repo)
    start_line: int | None
    end_line: int | None
    distance: float = 0.0
    symbol: str = ""


def overlaps(chunk: Chunk, path, start, end):
    if chunk.path != path:
        return False
    if chunk.start_line is None or chunk.end_line is None:
        return True  # no line info (e.g. doc chunks today): the file counts
    return chunk.start_line <= end and start <= chunk.end_line


def first_hit_rank(chunks, spans):
    for rank, c in enumerate(chunks, 1):
        if any(overlaps(c, s["path"], s["start_line"], s["end_line"]) for s in spans):
            return rank
    return None


def covered(chunks, spans):
    """Indexes of the spans that some chunk overlaps."""
    return {i for i, s in enumerate(spans)
            if any(overlaps(c, s["path"], s["start_line"], s["end_line"]) for c in chunks)}


def item_metrics(candidates, context, item, ks=KS):
    spans = item["gold_evidence"]
    facts = item.get("key_facts", [])
    gold_files = {s["path"] for s in spans}
    rank = first_hit_rank(candidates, spans)
    out = {"rank": rank, "rr": 1.0 / rank if rank else 0.0}
    for k in ks:
        top = candidates[:k]
        out[f"hit@{k}"] = float(rank is not None and rank <= k)
        out[f"full@{k}"] = float(len(covered(top, spans)) == len(spans))
        out[f"file_recall@{k}"] = len(gold_files & {c.path for c in top}) / len(gold_files)
    ctx_cov = covered(context, spans)
    out["ctx_hit"] = float(bool(ctx_cov))
    out["ctx_full"] = float(len(ctx_cov) == len(spans))
    out["ctx_rank"] = first_hit_rank(context, spans)
    out["fact_coverage"] = (len(covered(context, facts)) / len(facts)) if facts else None
    return out


# -- aggregation -----------------------------------------------------------------------
def mean(values, weights=None):
    pairs = [(v, w) for v, w in zip(values, weights or [1.0] * len(values)) if v is not None]
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if total else None


def bootstrap_ci(values, weights=None, n=2000, seed=0, level=0.95):
    """Percentile bootstrap CI of the (weighted) mean, resampling questions."""
    pairs = [(v, w) for v, w in zip(values, weights or [1.0] * len(values)) if v is not None]
    if len(pairs) < 2:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        total = sum(w for _, w in sample)
        stats.append(sum(v * w for v, w in sample) / total)
    stats.sort()
    lo, hi = stats[int((1 - level) / 2 * n)], stats[int((1 + level) / 2 * n) - 1]
    return round(lo, 4), round(hi, 4)


HEADLINE = ("hit@1", "hit@5", "hit@20", "rr", "full@5", "file_recall@5", "ctx_hit", "ctx_full", "fact_coverage")


def summarize(rows, metric_names, weight_key="weight", ci=HEADLINE):
    """rows: [{metrics..., weight}] -> {metric: {mean, weighted, ci, weighted_ci, n}}"""
    out = {}
    weights = [r.get(weight_key) or 1.0 for r in rows]
    for m in metric_names:
        values = [r.get(m) for r in rows]
        present = [v for v in values if v is not None]
        if not present:
            continue
        entry = {"n": len(present), "mean": round(mean(values), 4), "weighted": round(mean(values, weights), 4)}
        if m in ci:
            entry["ci"] = bootstrap_ci(values)
            entry["weighted_ci"] = bootstrap_ci(values, weights)
        out[m] = entry
    return out


def breakdown(rows, key, metric_names):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(key)].append(r)
    def r4(v):
        return None if v is None else round(v, 4)

    return {str(g): {"n": len(rs), **{m: r4(mean([r.get(m) for r in rs])) for m in metric_names}}
            for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0]))}
