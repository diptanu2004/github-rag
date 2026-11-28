"""Seeded, coverage-aware selection within strata.

Each draw is weighted: the candidate's own weight, times `same_file_penalty`
per earlier pick touching the same file, times `neighbour_penalty` per picked
node one graph hop away. Hard caps: a node is in at most `max_per_node` items
and a file anchors at most max(`file_cap`, its fair share) items. Strata take turns (round-robin in
a seeded order), so caps can't let one stratum starve the others.
"""
from __future__ import annotations

import math
from collections import Counter

PENALTY_EDGES = ("calls", "inherits", "contains", "mentions")


class Caps:
    """Node-use and file-anchor counts for a set of items."""

    def __init__(self, max_per_node, file_cap, file_caps=None):
        self.max_per_node = max_per_node
        self.file_cap = file_cap
        self.file_caps = file_caps or {}    # per-file overrides (fair share above file_cap)
        self.node_uses = Counter()
        self.anchors = Counter()

    def cap_for(self, path):
        return self.file_caps.get(path, self.file_cap)

    def fits(self, c):
        return (all(self.node_uses[n] < self.max_per_node for n in c.nodes)
                and self.anchors[c.anchor_path] < self.cap_for(c.anchor_path))

    def add(self, c):
        self.node_uses.update(c.nodes)
        self.anchors[c.anchor_path] += 1


class Selector:
    def __init__(self, graph, cfg, rng, file_caps=None):
        self.cfg = cfg
        self.rng = rng
        self.adj = graph.adjacency(*PENALTY_EDGES)
        self.caps = Caps(cfg.max_per_node, cfg.file_cap, file_caps)
        self.file_picks = Counter()     # every evidence file of every pick (penalty only)
        self.picked_nodes = set()
        self.taken = set()              # candidate ids already used (primary or backup)
        self._near = {}

    def near(self, c):
        if c.id not in self._near:
            out = set()
            for n in c.nodes:
                out |= self.adj.get(n, set())
            self._near[c.id] = out - set(c.nodes)
        return self._near[c.id]

    def score(self, c):
        same_file = sum(self.file_picks[f] for f in c.files)
        neighbours = len(self.near(c) & self.picked_nodes)
        return c.weight * self.cfg.same_file_penalty ** same_file * self.cfg.neighbour_penalty ** neighbours

    def draw(self, cands, check_caps=True):
        """One seeded weighted pick from cands (that fit the caps), or None."""
        open_ = [c for c in cands if c.id not in self.taken and (not check_caps or self.caps.fits(c))]
        if not open_:
            return None
        weights = [self.score(c) for c in open_]
        total = math.fsum(weights)
        x = self.rng.random() * total
        for c, w in zip(open_, weights):
            x -= w
            if x <= 0:
                return c
        return open_[-1]

    def take(self, c, count_caps=True):
        self.taken.add(c.id)
        if count_caps:
            self.caps.add(c)
        self.file_picks.update(c.files)
        self.picked_nodes.update(c.nodes)

    def fill(self, groups: dict, quota: dict, backups=False):
        """Round-robin draws until each stratum has its quota or runs out.
        Backups ignore the caps (Sample.replace checks them when promoting one,
        after the dropped item has freed its file and nodes) and don't count
        towards them. -> {stratum: [candidates in pick order]}"""
        picked = {s: [] for s in quota}
        active = sorted(s for s, q in quota.items() if q > 0)
        while active:
            self.rng.shuffle(active)
            still = []
            for s in active:
                c = self.draw(groups.get(s, []), check_caps=not backups)
                if c is None:
                    continue
                self.take(c, count_caps=not backups)
                picked[s].append(c)
                if len(picked[s]) < quota[s]:
                    still.append(s)
            active = sorted(still)
        return picked
