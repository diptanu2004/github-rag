"""rie_eval retrieval-only evaluation: line-overlap metrics, aggregation, path
mapping, the index spot check, and the report (with a fake retriever)."""
import json

import pytest

from rie_eval.evaluate import backend
from rie_eval.evaluate import retrieval_mode as rm
from rie_eval.evaluate.metrics import Chunk, bootstrap_ci, covered, first_hit_rank, item_metrics, mean, summarize


def span(path, a, b):
    return {"path": path, "start_line": a, "end_line": b}


def item(gold, facts=(), hops=None, **kw):
    return {"id": kw.get("id", "i1"), "question": kw.get("question", "q?"), "type": kw.get("type", "function"),
            "pool": "code" if len(gold) == 1 else "code_2hop", "hops": hops or len(gold),
            "style": kw.get("style", "named"), "area": kw.get("area", "pkg"), "stratum": "s",
            "difficulty": "medium", "weight": kw.get("weight", 1.0), "commit": "c", "repo": "r",
            "gold_evidence": list(gold), "key_facts": list(facts)}


def test_overlap_rank_and_coverage():
    chunks = [Chunk("a.py", 1, 10), Chunk("b.py", 40, 60), Chunk("a.py", 50, 70)]
    assert first_hit_rank(chunks, [span("a.py", 55, 58)]) == 3
    assert first_hit_rank(chunks, [span("a.py", 11, 49)]) is None      # touches neither range
    assert first_hit_rank(chunks, [span("b.py", 60, 80)]) == 2          # overlap on one line counts
    assert covered(chunks, [span("a.py", 5, 5), span("c.py", 1, 2)]) == {0}
    assert first_hit_rank([Chunk("d.md", None, None)], [span("d.md", 3, 9)]) == 1  # no lines: file counts


def test_item_metrics_single_and_two_hop():
    cands = [Chunk("x.py", 1, 5), Chunk("a.py", 10, 20), Chunk("b.py", 1, 9), Chunk("b.py", 30, 40)]
    m = item_metrics(cands, cands[:2], item([span("a.py", 12, 14)], facts=[span("a.py", 13, 13), span("a.py", 90, 95)]))
    assert m["rank"] == 2 and m["rr"] == 0.5 and m["hit@1"] == 0 and m["hit@3"] == 1
    assert m["ctx_hit"] == 1 and m["fact_coverage"] == 0.5
    two = item([span("a.py", 12, 14), span("b.py", 35, 36)])
    m2 = item_metrics(cands, cands[:2], two)
    assert m2["full@3"] == 0 and m2["full@5"] == 1                    # second span only at rank 4
    assert m2["file_recall@1"] == 0 and m2["file_recall@3"] == 1
    assert m2["ctx_hit"] == 1 and m2["ctx_full"] == 0


def test_weighted_mean_ci_and_summary():
    assert mean([1, 0, None], [3, 1, 5]) == 0.75
    ci = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1])
    assert 0 <= ci[0] <= 0.75 <= ci[1] <= 1
    s = summarize([{"hit@1": 1.0, "weight": 1}, {"hit@1": 0.0, "weight": 3}], ["hit@1"])
    assert s["hit@1"]["mean"] == 0.5 and s["hit@1"]["weighted"] == 0.25 and s["hit@1"]["ci"]


def test_relative_path(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    assert backend.relative_path(str(root / "pkg" / "m.py"), str(root)) == "pkg/m.py"
    assert backend.relative_path(str(tmp_path / "other" / "m.py"), str(root)) is None
    assert backend.relative_path(None, str(root)) is None


class FakeCollection:
    def __init__(self, metas, docs):
        self.data = {"metadatas": metas, "documents": docs}

    def get(self, include=None):
        return self.data


def test_index_freshness(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "m.py").write_text("def f():\n    return 1\n\ndef g():\n    return 2\n", encoding="utf-8")
    metas = [{"source": str(root / "m.py"), "start_line": 1, "end_line": 2},
             {"source": str(root / "m.py"), "start_line": 4, "end_line": 5},
             {"source": str(root / "m.py"), "start_line": 4, "end_line": 5}]
    docs = ["class C:\n    ...\ndef f():\n    return 1", "def g():\n    return 2\n", "def g():\n    return 3"]
    checked, matched, bad = backend.index_freshness("r", str(root), get_collection=lambda _: FakeCollection(metas, docs))
    assert (checked, matched) == (3, 2) and bad == ["m.py:5"]


def test_find_repo_id(monkeypatch):
    reg = {"repos": [{"repo_id": "a1", "repo_url": "https://github.com/tiangolo/fastapi.git", "subdir": "fastapi"},
                     {"repo_id": "b2", "repo_url": "https://github.com/x/fastapi", "subdir": ""}]}
    monkeypatch.setattr("backend.data.repos.repos_manager.load_registry", lambda: reg)
    assert backend.find_repo_id("fastapi", "fastapi") == "a1"
    with pytest.raises(backend.BackendError):
        backend.find_repo_id("flask")


class FakeRetriever:
    def __init__(self, answers):
        self.answers = answers

    def retrieve(self, question):
        cands = self.answers[question]
        return cands, cands[:2], {"detected_file": "a.py" if "a.py" in question else None}


def test_run_report_and_markdown(tmp_path):
    items = [item([span("a.py", 1, 5)], id="i1", question="where in a.py?", facts=[span("a.py", 2, 2)]),
             item([span("a.py", 1, 5), span("b.py", 7, 9)], id="i2", question="two hop?", style="two_hop"),
             item([span("z.py", 1, 5)], id="i3", question="missed?", style="behavioural", weight=4.0)]
    answers = {"where in a.py?": [Chunk("a.py", 1, 3)],
               "two hop?": [Chunk("a.py", 4, 9), Chunk("c.py", 1, 2), Chunk("b.py", 8, 8)],
               "missed?": [Chunk("y.py", 1, 9)]}
    rows, _ = rm.run(items, FakeRetriever(answers), log=lambda *a: None)
    meta = {"golden": "g.jsonl", "repo": "r", "commit": "c" * 40, "repo_id": "id", "rewrite": False,
            "index_check": {"checked": 10, "matched": 10}}
    report = rm.build_report(rows, meta)
    assert report["overall"]["hit@1"]["mean"] == pytest.approx(2 / 3, abs=1e-4)
    assert report["overall"]["hit@1"]["weighted"] == pytest.approx(2 / 6, abs=1e-4)   # the miss weighs 4
    assert report["two_hop"]["full@3"]["mean"] == 1.0 and report["two_hop"]["ctx_full"]["mean"] == 0.0
    assert [m["id"] for m in report["misses"]] == ["i3"]
    assert report["by"]["file_filter"]["on"]["n"] == 1
    md = rm.render_markdown(report)
    assert "| hit@5 |" in md and "Misses" in md and "z.py:1-5" in md


def test_load_golden_refuses_mixed_sets(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text(json.dumps(item([span("a.py", 1, 2)])) + "\n" + json.dumps({**item([span("a.py", 1, 2)]), "commit": "d"}) + "\n")
    with pytest.raises(rm.EvalRefused, match="one commit"):
        rm.load_golden(p)
