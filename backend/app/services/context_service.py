"""Ranking, de-duplication and token budgeting for the context handed to the LLM.

The served models are small (the Colab Llama-3.1-8B endpoint exposes a 10k token
window), so the number of chunks is never a safe unit of measurement - one
oversized chunk can blow the window on its own. Everything here works in
estimated tokens instead.
"""

import os

# Rough char->token ratio. Code tokenizes denser than prose, so we deliberately
# under-estimate the ratio (i.e. over-estimate the token count) to stay safe.
CHARS_PER_TOKEN = 3.0

# Full window of the serving model.
MODEL_CONTEXT_TOKENS = int(os.getenv("LLM_CONTEXT_TOKENS", "10000"))

# Share of the window the retrieved context may occupy. The rest is left for the
# prompt template, the chat history and the generated answer.
CONTEXT_TOKEN_BUDGET = int(os.getenv("LLM_CONTEXT_BUDGET", str(MODEL_CONTEXT_TOKENS // 2)))

# Never send more than this many chunks even if they are tiny.
MAX_CONTEXT_CHUNKS = int(os.getenv("LLM_MAX_CONTEXT_CHUNKS", "8"))


def estimate_tokens(text):
    if not text:
        return 0
    return int(len(text) / CHARS_PER_TOKEN) + 1


def _span(chunk):
    """(source, start_line, end_line) of a chunk, with unknown lines as None."""
    meta = chunk.get("metadata", {})
    source = str(meta.get("source") or meta.get("filename") or "unknown")

    def as_int(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    return source, as_int(meta.get("start_line")), as_int(meta.get("end_line"))


def rank_chunks(chunks):
    """Global ranking by vector distance (ascending = most similar first).

    Chunks arrive concatenated per repository, so without this the ordering is
    'all of repo A, then all of repo B' rather than by relevance. README chunks
    keep a small tie-break advantage, which is what the old merge step was
    reaching for before it overrode the distance ordering entirely.
    """
    def key(chunk):
        distance = chunk.get("distance")
        if distance is None:
            distance = 1.0
        is_readme = bool(chunk.get("metadata", {}).get("is_readme", False))
        return (float(distance), 0 if is_readme else 1)

    return sorted(chunks, key=key)


def dedupe_chunks(chunks):
    """Drop chunks whose line span is already covered by a higher-ranked chunk.

    AST chunking emits a method both on its own and inside its enclosing class
    header, and the filename-filtered and semantic passes can return the same
    chunk twice, so near-duplicates are common and waste the budget.
    """
    kept = []
    seen_ids = set()
    spans_by_source = {}

    for chunk in chunks:
        chunk_id = chunk.get("metadata", {}).get("chunk_id")
        if chunk_id and chunk_id in seen_ids:
            continue

        source, start, end = _span(chunk)

        if start is not None and end is not None:
            covered = False
            for prev_start, prev_end in spans_by_source.get(source, []):
                # containment in either direction counts as a duplicate
                if start >= prev_start and end <= prev_end:
                    covered = True
                    break
            if covered:
                continue
            spans_by_source.setdefault(source, []).append((start, end))

        if chunk_id:
            seen_ids.add(chunk_id)
        kept.append(chunk)

    return kept


def fit_to_budget(chunks, budget=None, max_chunks=None):
    """Take chunks in rank order while they fit in the token budget.

    A chunk that doesn't fit is skipped, not treated as the end: smaller,
    lower-ranked chunks after it can still use the remaining budget.

    Returns (kept_chunks, tokens_used, dropped_count). If the top-ranked chunk
    alone is larger than the whole budget it is truncated rather than dropped,
    so a question whose only good hit is one big chunk still gets an answer.
    """
    budget = CONTEXT_TOKEN_BUDGET if budget is None else budget
    max_chunks = MAX_CONTEXT_CHUNKS if max_chunks is None else max_chunks

    kept = []
    used = 0

    for chunk in chunks:
        if len(kept) >= max_chunks:
            break

        cost = estimate_tokens(chunk.get("content", ""))
        remaining = budget - used

        if cost <= remaining:
            kept.append(chunk)
            used += cost
            continue

        # Top-ranked chunk alone overflows the budget -> truncate it. That uses
        # the whole budget, so nothing else can follow.
        if not kept and remaining > 0:
            marker = "\n... [truncated]"
            # estimate_tokens is len/CHARS_PER_TOKEN + 1, so leave room for the
            # marker and for that rounding term.
            limit = max(0, int((remaining - 1) * CHARS_PER_TOKEN) - len(marker))
            truncated = dict(chunk)
            truncated["content"] = chunk.get("content", "")[:limit] + marker
            truncated["metadata"] = dict(chunk.get("metadata", {}))
            truncated["metadata"]["truncated"] = True
            kept.append(truncated)
            used += remaining
            break

        # Too big for what's left: skip it and try the smaller ones after it.

    return kept, used, len(chunks) - len(kept)
