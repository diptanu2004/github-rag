"""The sample manifest: picks, ranked backups, per-pool/stratum counts and
coverage. Question generation reads it; `replace()` swaps a rejected item for
the next backup from the same stratum."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .candidates import HOPS
from .select import Caps

MANIFEST_VERSION = 1
COVERAGE_EDGES = ("calls", "inherits", "mentions")


class _AsCandidate:
    """An item dict seen through the Candidate fields Caps reads."""

    def __init__(self, item):
        self.nodes = item["nodes"]
        self.anchor_path = item["evidence"][0]["path"]


def item_id(candidate_id):
    """Stable across seeds and configs: the same candidate always gets the same id."""
    return "i" + hashlib.sha1(candidate_id.encode("utf-8")).hexdigest()[:10]


def _label(graph, node_ids):
    out = []
    for nid in node_ids:
        n = graph.nodes[nid]
        out.append(f"{n.path} § {n.name}" if n.kind == "doc" else n.qualname)
    return " -> ".join(out)


def make_item(graph, c, status, rank=None):
    item = {
        "id": item_id(c.id), "candidate": c.id, "status": status, "pool": c.pool, "hops": HOPS[c.pool],
        "kind": c.kind, "area": c.area, "stratum": c.stratum, "label": _label(graph, c.nodes),
        "nodes": list(c.nodes), "evidence": c.evidence, "focus_lines": c.focus_lines, "weight": None,
    }
    if rank is not None:
        item["rank"] = rank
    return item


def coverage(graph, cands, items):
    singles = [c for c in cands if c.pool in ("code", "doc")]
    eligible = {c.nodes[0] for c in singles}
    picked = {n for it in items for n in it["nodes"]}
    adj = graph.adjacency(*COVERAGE_EDGES)
    near = set(picked)
    for p in picked:
        near |= adj.get(p, set())

    strata_all = {c.stratum for c in cands}
    strata_hit = {it["stratum"] for it in items}
    areas = {}
    for family in ("code", "doc"):
        all_ = {c.area for c in cands if c.pool.startswith(family)}
        hit = {it["area"] for it in items if it["pool"].startswith(family)}
        areas[family] = {"eligible": len(all_), "covered": len(hit & all_), "missing": sorted(all_ - hit)}

    files_all = {c.anchor_path for c in singles}
    touched = {e["path"] for it in items for e in it["evidence"]} & files_all
    anchors = Counter(it["evidence"][0]["path"] for it in items)
    top_file, top_n = anchors.most_common(1)[0] if anchors else (None, 0)

    mix = {}
    for pool in ("code", "code_2hop", "doc", "doc_2hop"):
        pop = Counter(c.kind for c in cands if c.pool == pool)
        got = Counter(it["kind"] for it in items if it["pool"] == pool)
        if pop:
            tp, tg = sum(pop.values()), sum(got.values()) or 1
            mix[pool] = {k: {"repo": round(pop[k] / tp, 3), "sample": round(got[k] / tg, 3)} for k in sorted(pop)}

    def ratio(a, b):
        return round(a / b, 3) if b else None

    return {
        "strata": {"eligible": len(strata_all), "covered": len(strata_hit & strata_all),
                   "missing": sorted(strata_all - strata_hit)},
        "areas": areas,
        "files": {"eligible": len(files_all), "touched": len(touched), "rate": ratio(len(touched), len(files_all)),
                  "top": top_file, "top_share": ratio(top_n, len(items))},
        "nodes": {"eligible": len(eligible), "picked": len(picked & eligible),
                  "rate": ratio(len(picked & eligible), len(eligible)),
                  "within_one_hop": len(near & eligible), "graph_rate": ratio(len(near & eligible), len(eligible))},
        "mix": mix,
    }


@dataclass
class Sample:
    meta: dict
    config: dict
    pools: dict
    strata: list
    items: list
    backups: list
    coverage: dict
    notes: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    file_caps: dict = field(default_factory=dict)   # files allowed more than config.file_cap

    # -- weights ------------------------------------------------------------
    def reweight(self):
        """weight = stratum size / items in that stratum: the inverse sampling
        rate, so the report can give repo-weighted metrics."""
        eligible = {s["key"]: s["eligible"] for s in self.strata}
        per = Counter(it["stratum"] for it in self.items)
        for it in self.items:
            it["weight"] = round(eligible[it["stratum"]] / per[it["stratum"]], 3)
        for s in self.strata:
            s["picked"] = per.get(s["key"], 0)

    # -- replacing rejected items --------------------------------------------
    def replace(self, item_id, reason):
        """Drop an item and promote the first backup from its stratum that still
        fits the caps. Returns the new item, or None if the stratum ran out."""
        idx = next((i for i, it in enumerate(self.items) if it["id"] == item_id), None)
        if idx is None:
            raise KeyError(f"no item {item_id!r}")
        old = self.items.pop(idx)
        self.dropped.append({**old, "status": "dropped", "reason": reason})
        caps = Caps(self.config["max_per_node"], self.config["file_cap"], self.file_caps)
        for it in self.items:
            caps.add(_AsCandidate(it))
        new = None
        for i, b in enumerate(self.backups):
            if b["stratum"] == old["stratum"] and caps.fits(_AsCandidate(b)):
                new = self.backups.pop(i)
                new["status"] = "primary"
                new.pop("rank", None)
                new["replaces"] = old["id"]
                self.items.append(new)
                break
        if new is None:
            self.notes.append(f"{old['stratum']}: no backup left to replace {old['id']}")
        self.reweight()
        self.coverage["stale"] = True  # recompute with refresh_coverage(graph)
        return new

    def refresh_coverage(self, graph):
        from .candidates import build_candidates
        from .config import SampleConfig

        cfg = SampleConfig(**{k: v for k, v in self.config.items() if k != "file_cap"})
        self.coverage = coverage(graph, build_candidates(graph, cfg)[0], self.items)

    # -- JSON ---------------------------------------------------------------
    def to_dict(self):
        return {"manifest_version": MANIFEST_VERSION, "meta": self.meta, "config": self.config,
                "pools": self.pools, "strata": self.strata, "coverage": self.coverage, "notes": self.notes,
                "file_caps": self.file_caps, "items": self.items, "backups": self.backups, "dropped": self.dropped}

    @classmethod
    def from_dict(cls, d):
        if d.get("manifest_version") != MANIFEST_VERSION:
            raise ValueError(f"manifest version {d.get('manifest_version')}, expected {MANIFEST_VERSION}; resample")
        return cls(d["meta"], d["config"], d["pools"], d["strata"], d["items"], d["backups"],
                   d["coverage"], d.get("notes", []), d.get("dropped", []), d.get("file_caps", {}))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
