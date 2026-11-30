"""Export one evaluation (golden set + retrieval run + full-pipeline run) as the
static data bundle the showcase site (eval_site/) reads.

Everything the site shows is in the bundle, including the gold code lines, so
the site needs neither the repo nor a backend. Only what's listed here is
exported; run folders stay in the gitignored eval_artifacts/.

  meta.json       repo, commit, run settings, sample/graph stats
  reports.json    the retrieval and full-pipeline reports
  questions.json  one record per question: gold code, key facts + judge labels,
                  retrieved chunks (hit or miss), the answer, the claims
  graph.json      module graph with per-module coverage and outcomes, plus the
                  definitions and their call/inheritance edges
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .evaluate.metrics import Chunk, overlaps
from .graph.model import CODE_KINDS

MAX_CODE_LINES = 220


# Windows homes (any case), or macOS /Users/<name>/ and Linux /home/<name>/ followed by
# more path. Case-sensitive on POSIX so web routes like "/users/me" in code aren't hit.
HOME_PATH = re.compile(r"\b[A-Za-z]:[\\/]+(?i:users|documents and settings)[\\/]+[^\\/\s`'\"]+"
                       r"|(?<![\w.])/(?:home|Users)/[^/\s`'\"]+(?=/)")


def redact_paths(text, roots=()):
    """Remove machine-local paths from exported text. The backend's prompt shows
    the model absolute file paths (c:\\Users\\<name>\\...), and answers quote
    them; the published site must not. Paths under a checkout root become
    repo-relative; any other home-folder path becomes `~`."""
    if not text:
        return text
    for root in roots:
        parts = [re.escape(p) for p in re.split(r"[\\/]+", str(root).rstrip("\\/")) if p]
        if parts:
            text = re.sub(r"(?i)[\\/]*" + r"[\\/]+".join(parts) + r"[\\/]+", "", text)
    return HOME_PATH.sub("~", text)


def _read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _hit(chunk, spans):
    c = Chunk(chunk.get("path"), chunk.get("start_line"), chunk.get("end_line"))
    return any(overlaps(c, s["path"], s["start_line"], s["end_line"]) for s in spans)


def _chunks(chunks, spans):
    return [{"path": c.get("path"), "start_line": c.get("start_line"), "end_line": c.get("end_line"),
             "symbol": c.get("symbol", ""), "score": round(1 - float(c.get("distance", 1.0)), 3),
             "hit": _hit(c, spans)} for c in chunks]


def build_questions(golden, retrieval_rows, full_rows, read_lines, redact_roots=()):
    ret = {r["id"]: r for r in retrieval_rows}
    full = {r["id"]: r for r in full_rows}
    out = []
    for g in golden:
        spans = g["gold_evidence"]
        r, f = ret.get(g["id"]), full.get(g["id"])
        gold = []
        for s in spans:
            lines = read_lines(s["path"])
            end = min(s["end_line"], s["start_line"] + MAX_CODE_LINES - 1)
            gold.append({**{k: s[k] for k in ("path", "start_line", "end_line", "node")},
                         "code": lines[s["start_line"] - 1:end], "truncated": end < s["end_line"]})
        labels = (f or {}).get("verdict", {}).get("key_facts") or [None] * len(g["key_facts"])
        rec = {k: g.get(k) for k in ("id", "question", "template_question", "type", "pool", "hops", "style",
                                     "area", "stratum", "difficulty", "weight", "nodes", "label")}
        rec["gold"] = gold
        rec["key_facts"] = [{**kf, "label": lab} for kf, lab in zip(g["key_facts"], labels)]
        if r:
            rec["retrieval"] = {k: r.get(k) for k in ("rank", "rr", "hit@1", "hit@5", "hit@20", "full@5", "full@20",
                                                      "ctx_hit", "ctx_full", "fact_coverage", "detected_file",
                                                      "context_tokens")}
            rec["retrieval"]["top"] = _chunks(r.get("top", []), spans)
            rec["retrieval"]["context"] = _chunks(r.get("context", []), spans)
        if f:
            rec["full"] = {k: f.get(k) for k in ("answer", "answer_ok", "completeness", "correct", "claim_accuracy",
                                                 "faithfulness", "relevance", "refusal", "cites",
                                                 "citation_in_context", "cites_gold", "judged")}
            rec["full"]["answer"] = redact_paths(rec["full"]["answer"], redact_roots)
            rec["full"]["claims"] = [{**c, "claim": redact_paths(c.get("claim", ""), redact_roots)}
                                     for c in (f.get("verdict") or {}).get("claims", [])]
        out.append(rec)
    return out


def build_graph(graph, questions):
    """Module graph (nodes = modules) with coverage/outcomes, plus definitions."""
    by_node = defaultdict(list)
    for q in questions:
        for n in q.get("nodes") or []:
            by_node[n].append(q["id"])
    outcome = {q["id"]: q.get("full", {}).get("answer_ok") for q in questions}
    parent = {e.dst: e.src for e in graph.edges_of("contains")}

    def module_of(node_id):
        cur = node_id
        while cur in parent and not cur.startswith("module:"):
            cur = parent[cur]
        return cur if cur.startswith("module:") else None

    modules = {}
    for m in graph.nodes_of("module"):
        if m.attrs.get("test"):
            continue
        modules[m.id] = {"id": m.id, "name": m.qualname, "path": m.path, "lines": m.end_line,
                         "defs": [], "questions": []}
    for n in graph.nodes.values():
        if n.kind not in CODE_KINDS or n.attrs.get("test"):
            continue
        mod = module_of(n.id)
        if mod not in modules:
            continue
        qids = by_node.get(n.id, [])
        modules[mod]["defs"].append({"id": n.id, "kind": n.kind, "name": n.qualname.split("~")[0].removeprefix(
            modules[mod]["name"] + "."), "start_line": n.start_line, "end_line": n.end_line,
            "signature": n.attrs.get("signature"), "docstring": n.attrs.get("docstring"), "questions": qids})
        modules[mod]["questions"].extend(q for q in qids if q not in modules[mod]["questions"])
    for m in modules.values():
        m["defs"].sort(key=lambda d: d["start_line"])
        results = [outcome[q] for q in m["questions"] if outcome.get(q) is not None]
        m["answer_ok"] = round(sum(results) / len(results), 3) if results else None
        m["eligible_defs"] = len(m["defs"])
        m["sampled_defs"] = sum(bool(d["questions"]) for d in m["defs"])

    weights = Counter()
    for e in graph.edges_of("imports"):
        if e.src in modules and e.dst in modules and e.src != e.dst:
            weights[(e.src, e.dst)] += e.count
    def_ids = {d["id"] for m in modules.values() for d in m["defs"]}
    def_edges = [{"src": e.src, "dst": e.dst, "kind": e.kind, "count": e.count}
                 for e in graph.edges_of("calls", "inherits") if e.src in def_ids and e.dst in def_ids]
    return {"modules": sorted(modules.values(), key=lambda m: m["name"]),
            "imports": [{"src": a, "dst": b, "weight": w} for (a, b), w in sorted(weights.items())],
            "def_edges": def_edges}


def export(golden_path, retrieval_dir, full_dir, graph, read_lines, out_dir, sample=None, redact_roots=()):
    golden = _read_jsonl(golden_path)
    retrieval_rows = _read_jsonl(Path(retrieval_dir) / "results.jsonl")
    full_rows = _read_jsonl(Path(full_dir) / "results.jsonl")
    retrieval_report = json.loads((Path(retrieval_dir) / "report.json").read_text(encoding="utf-8"))
    full_report = json.loads((Path(full_dir) / "report.json").read_text(encoding="utf-8"))
    questions = build_questions(golden, retrieval_rows, full_rows, read_lines, redact_roots)
    graph_data = build_graph(graph, questions)
    stats = graph.meta.get("stats", {})
    meta = {
        "repo": golden[0]["repo"], "commit": golden[0]["commit"], "subdir": graph.meta.get("subdir"),
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "questions": len(questions), "hops": dict(Counter(str(q["hops"]) for q in questions)),
        "generator": golden[0].get("generator"), "checker": golden[0].get("checker"), "judge": golden[0].get("judge"),
        "retrieval_run": {k: retrieval_report.get(k) for k in ("created_at", "rewrite", "index_check", "repo_id")},
        "full_run": {k: full_report.get(k) for k in ("created_at", "answerer", "judge", "answer_seconds")},
        "graph": {"nodes": stats.get("nodes"), "edges": stats.get("edges"),
                  "call_resolution_rate": stats.get("call_resolution_rate")},
        "sample": {k: (sample or {}).get("config", {}).get(k) for k in ("n", "seed", "doc_share", "hop_share")}
                  | {"coverage": (sample or {}).get("coverage")},
    }
    reports = {"retrieval": {k: retrieval_report.get(k) for k in ("overall", "by", "two_hop", "misses", "questions")},
               "full": {k: full_report.get(k) for k in ("overall", "attribution", "by", "generation_failures",
                                                        "questions", "judged", "answer_seconds")}}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sizes = {}
    leftover = [name for name, data in (("meta", meta), ("reports", reports), ("questions", questions),
                                        ("graph", graph_data)) if HOME_PATH.search(json.dumps(data))]
    if leftover:
        raise ValueError(f"local paths would be published in {leftover}; extend redact_paths")
    for name, data in (("meta", meta), ("reports", reports), ("questions", questions), ("graph", graph_data)):
        path = out / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        sizes[name] = path.stat().st_size
    return sizes
