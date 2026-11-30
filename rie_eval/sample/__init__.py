"""Sampler: graph JSON + config + seed -> sample manifest, before any LLM call.

    from rie_eval.sample import SampleConfig, sample_graph
    sample = sample_graph(RepoGraph.load("eval_artifacts/graphs/fastapi.json"), SampleConfig(n=100, seed=7))

Same graph + config + seed -> same sample.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from datetime import datetime, timezone

from ..graph.model import SCHEMA_VERSION
from .allocate import allocate_pool, split_pools
from .candidates import POOLS, build_candidates, by_stratum
from .config import SampleConfig
from .manifest import Sample, coverage, make_item
from .select import Selector

__all__ = ["SampleConfig", "Sample", "sample_graph"]


def _pool_of(stratum):
    return stratum.split(":", 1)[0]


def _top_up(sel, groups, picked, pool, short):
    """Draw up to `short` more items from `pool`'s strata; returns what is still short."""
    while short > 0:
        options = [s for s in groups if _pool_of(s) == pool
                   and any(c.id not in sel.taken and sel.caps.fits(c) for c in groups[s])]
        if not options:
            break
        s = max(options, key=lambda s: (math.sqrt(len(groups[s])) / (len(picked.get(s, [])) + 1), s))
        c = sel.draw(groups[s])
        sel.take(c)
        picked.setdefault(s, []).append(c)
        short -= 1
    return short


def sample_graph(graph, cfg: SampleConfig) -> Sample:
    rng = random.Random(cfg.seed)
    cands, rejected, depths = build_candidates(graph, cfg)
    groups = by_stratum(cands)
    pool_cands = {p: [c for c in cands if c.pool == p] for p in POOLS}
    pool_q, notes = split_pools(cfg, {p: len(v) for p, v in pool_cands.items()})

    quota = {}
    for p in POOLS:
        if pool_cands[p]:
            alloc, n = allocate_pool(pool_cands[p], pool_q[p], rng)
            quota.update(alloc)
            notes += n

    # A file may anchor max(file_cap, its fair share): the pool quota scaled by
    # the file's share of that pool's candidates. Stops clustering without
    # starving a pool that lives in few files (a README with 40 sections).
    share = Counter()
    for p, cs in pool_cands.items():
        for c in cs:
            share[c.anchor_path] += pool_q[p] / len(cs)
    file_caps = {f: math.ceil(v) for f, v in sorted(share.items()) if math.ceil(v) > cfg.file_cap}

    sel = Selector(graph, cfg, rng, file_caps)
    picked = sel.fill(groups, quota)

    # Caps can leave a stratum short (e.g. one __init__ re-exporting 30 names):
    # its slots go to the pool's other strata, most under-sampled first; what a
    # pool can't place goes to its sibling, then to the other family.
    order = {"code": ("code_2hop", "doc", "doc_2hop"), "code_2hop": ("code", "doc_2hop", "doc"),
             "doc": ("doc_2hop", "code", "code_2hop"), "doc_2hop": ("doc", "code", "code_2hop")}
    unplaced = 0
    for p in POOLS:
        short = _top_up(sel, groups, picked, p, pool_q[p] - sum(len(v) for s, v in picked.items() if _pool_of(s) == p))
        for other in order[p]:
            if short <= 0:
                break
            before = short
            short = _top_up(sel, groups, picked, other, short)
            if before > short:
                notes.append(f"{p}: {before - short} slot(s) moved to {other}; caps left no candidate in {p}")
        unplaced += max(short, 0)
    if unplaced:
        notes.append(f"{unplaced} slot(s) unfilled: no candidate anywhere fits the caps")

    extra = {s: math.ceil(len(v) * cfg.overdraw) - len(v) for s, v in picked.items() if v}
    backups = sel.fill(groups, extra, backups=True)

    items = [make_item(graph, c, "primary") for s in sorted(picked) for c in picked[s]]
    backup_items = [make_item(graph, c, "backup", rank=i + 1) for s in sorted(backups) for i, c in enumerate(backups[s])]

    strata = []
    for s in sorted(groups):
        c0 = groups[s][0]
        strata.append({"key": s, "pool": c0.pool, "area": c0.area, "kind": c0.kind, "eligible": len(groups[s]),
                       "quota": quota.get(s, 0), "picked": len(picked.get(s, [])),
                       "backups": len(backups.get(s, []))})
    pools = {p: {"quota": pool_q[p], "eligible": len(pool_cands[p]),
                 "picked": sum(len(v) for s, v in picked.items() if _pool_of(s) == p),
                 "rejected": rejected[p]} for p in POOLS}

    meta = {
        "graph": graph.meta.get("name"), "subdir": graph.meta.get("subdir"),
        "commit": graph.meta.get("commit"), "dirty": graph.meta.get("dirty"),
        "graph_built_at": graph.meta.get("built_at"), "graph_schema": SCHEMA_VERSION,
        "area_depth": depths, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if not meta["commit"] or meta["dirty"]:
        notes.insert(0, "graph has no clean commit: ground truth is not pinned to a version of the repo")

    sample = Sample(meta, cfg.to_dict(), pools, strata, items, backup_items, {}, notes, file_caps=file_caps)
    sample.reweight()
    sample.coverage = coverage(graph, cands, items)
    return sample
