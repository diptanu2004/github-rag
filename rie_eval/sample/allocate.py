"""How many items each pool, area and stratum gets.

Within a pool, areas first and then strata inside each area: at least 1 each,
the rest proportional to sqrt(size) by a divisor method (the next slot goes to
the group with the highest sqrt(size) / (slots + 1)), never more than the
candidates available. sqrt keeps a big folder from taking most of the set while
small folders still get a question.
"""
from __future__ import annotations

import math
from collections import Counter


def round_half_up(x):
    return int(math.floor(x + 0.5))


def weighted_order(keys, weights, rng):
    """Seeded weighted order without replacement (Efraimidis-Spirakis keys)."""
    keyed = [(rng.random() ** (1 / w) if w > 0 else 0.0, k) for k, w in zip(keys, weights)]
    return [k for _, k in sorted(keyed, key=lambda t: (-t[0], t[1]))]


def divide(sizes: dict, q: int, rng):
    """{group: capacity}, quota -> {group: slots}; sum is min(q, total capacity)."""
    alloc = dict.fromkeys(sizes, 0)
    keys = sorted(k for k, v in sizes.items() if v > 0)
    if q <= 0 or not keys:
        return alloc
    if q < len(keys):
        for k in weighted_order(keys, [math.sqrt(sizes[k]) for k in keys], rng)[:q]:
            alloc[k] = 1
        return alloc
    for k in keys:
        alloc[k] = 1
    for _ in range(q - len(keys)):
        open_ = [k for k in keys if alloc[k] < sizes[k]]
        if not open_:
            break
        best = max(open_, key=lambda k: (math.sqrt(sizes[k]) / (alloc[k] + 1), sizes[k], k))
        alloc[best] += 1
    return alloc


def split_pools(cfg, capacity: dict):
    """N -> {pool: quota}, plus notes on any shortfall. A two-hop pool short of
    candidates passes the rest to its single-hop sibling and back; docs short of
    candidates pass the rest to code and back."""
    notes = []
    n_doc = round_half_up(cfg.n * cfg.doc_share)
    n_code = cfg.n - n_doc
    q = {
        "doc_2hop": round_half_up(n_doc * cfg.hop_share),
        "code_2hop": round_half_up(n_code * cfg.hop_share),
    }
    q["doc"] = n_doc - q["doc_2hop"]
    q["code"] = n_code - q["code_2hop"]

    def spill(src, dst):
        extra = q[src] - capacity.get(src, 0)
        if extra > 0:
            room = max(0, capacity.get(dst, 0) - q[dst])
            moved = min(extra, room)
            q[src] -= extra
            q[dst] += moved
            if moved:
                notes.append(f"{src}: {extra} short of candidates, {moved} moved to {dst}")
            return extra - moved
        return 0

    for family in ("code", "doc"):
        two, one = f"{family}_2hop", family
        left = spill(two, one) + spill(one, two)
        other = "code" if family == "doc" else "doc"
        for dst in (other, f"{other}_2hop"):
            if left <= 0:
                break
            room = max(0, capacity.get(dst, 0) - q[dst])
            moved = min(left, room)
            q[dst] += moved
            left -= moved
            if moved:
                notes.append(f"{family}: {moved} moved to {dst}")
        if left > 0:
            notes.append(f"{family}: {left} item(s) could not be placed; the repo has too few candidates")
    return q, notes


def allocate_pool(cands, q, rng):
    """Candidates of one pool, quota -> ({stratum: slots}, notes)."""
    area_size = Counter(c.area for c in cands)
    area_alloc = divide(dict(area_size), q, rng)
    alloc, notes = {}, []
    uncovered = sorted(a for a, k in area_alloc.items() if k == 0)
    if uncovered and q > 0:
        notes.append(f"{cands[0].pool}: quota {q} < {len(area_size)} areas; no item from {', '.join(uncovered)}")
    for area, k in sorted(area_alloc.items()):
        inside = Counter(c.stratum for c in cands if c.area == area)
        alloc.update(divide(dict(inside), k, rng))
    return alloc, notes
