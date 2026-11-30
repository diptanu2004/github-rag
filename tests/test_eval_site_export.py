"""rie_eval site export: question records (gold code, hit flags, judge labels)
and the module graph with coverage."""
import json

from rie_eval.graph import Node, RepoGraph
from rie_eval.site_export import build_graph, build_questions, export

FILE = ["def f(x):", "    return g(x)", "", "def g(x):", "    return x + 1"]


def golden(**kw):
    return {"id": "i1", "question": "What does f return?", "template_question": "What does `f` do?", "type": "calls",
            "pool": "code_2hop", "hops": 2, "style": "two_hop", "area": "pkg", "stratum": "s", "difficulty": "easy",
            "weight": 2.0, "nodes": ["function:pkg.m.f", "function:pkg.m.g"], "label": "pkg.m.f -> pkg.m.g",
            "repo": "proj", "commit": "c" * 40, "generator": "gen", "checker": "chk", "judge": "jdg",
            "gold_evidence": [{"path": "pkg/m.py", "start_line": 1, "end_line": 2, "node": "function:pkg.m.f"},
                              {"path": "pkg/m.py", "start_line": 4, "end_line": 5, "node": "function:pkg.m.g"}],
            "key_facts": [{"fact": "f calls g", "path": "pkg/m.py", "start_line": 2, "end_line": 2},
                          {"fact": "g adds one", "path": "pkg/m.py", "start_line": 5, "end_line": 5}], **kw}


RET = {"id": "i1", "rank": 1, "rr": 1.0, "hit@1": 1.0, "hit@5": 1.0, "hit@20": 1.0, "full@5": 0.0, "full@20": 0.0,
       "ctx_hit": 1.0, "ctx_full": 0.0, "fact_coverage": 0.5, "detected_file": None, "context_tokens": 300,
       "top": [{"path": "pkg/m.py", "start_line": 1, "end_line": 2, "distance": 0.2, "symbol": "f"},
               {"path": "other.py", "start_line": 1, "end_line": 9, "distance": 0.4, "symbol": "h"}],
       "context": [{"path": "pkg/m.py", "start_line": 1, "end_line": 2, "distance": 0.2, "symbol": "f"}]}
FULL = {"id": "i1", "answer": "f returns g(x).", "answer_ok": 0.0, "completeness": 0.5, "correct": 1.0,
        "claim_accuracy": 1.0, "faithfulness": 1.0, "relevance": 1.0, "refusal": 0.0, "cites": 0.0,
        "citation_in_context": None, "cites_gold": None, "judged": True,
        "verdict": {"key_facts": ["stated", "missing"], "claims": [{"claim": "f returns g(x)", "in_context": True,
                                                                     "correct": True}]}}


def test_question_records_join_all_three_sources():
    [q] = build_questions([golden()], [RET], [FULL], lambda path: FILE)
    assert [g["code"] for g in q["gold"]] == [FILE[0:2], FILE[3:5]]
    assert [k["label"] for k in q["key_facts"]] == ["stated", "missing"]
    assert [c["hit"] for c in q["retrieval"]["top"]] == [True, False]
    assert q["retrieval"]["top"][0]["score"] == 0.8
    assert q["full"]["answer"] == "f returns g(x)." and q["full"]["claims"][0]["in_context"] is True
    assert "commit" not in q and "generator" not in q   # per-run fields live in meta.json


def test_questions_without_runs_still_export():
    [q] = build_questions([golden()], [], [], lambda path: FILE)
    assert "retrieval" not in q and "full" not in q and q["key_facts"][0]["label"] is None


def tiny_graph():
    g = RepoGraph({"name": "proj", "subdir": "", "stats": {"nodes": {"module": 2}, "call_resolution_rate": 0.5}})
    g.add_node(Node("module:pkg.m", "module", "m", "pkg/m.py", 1, 5))
    g.add_node(Node("module:pkg.n", "module", "n", "pkg/n.py", 1, 3))
    g.add_node(Node("module:tests.t", "module", "t", "tests/t.py", 1, 3, {"test": True}))
    g.add_node(Node("function:pkg.m.f", "function", "f", "pkg/m.py", 1, 2, {"signature": "(x)"}))
    g.add_node(Node("function:pkg.m.g", "function", "g", "pkg/m.py", 4, 5))
    for d in ("function:pkg.m.f", "function:pkg.m.g"):
        g.add_edge("module:pkg.m", d, "contains")
    g.add_edge("module:pkg.n", "module:pkg.m", "imports")
    g.add_edge("function:pkg.m.f", "function:pkg.m.g", "calls")
    return g


def test_graph_has_coverage_and_outcomes():
    questions = build_questions([golden()], [RET], [FULL], lambda path: FILE)
    data = build_graph(tiny_graph(), questions)
    mods = {m["id"]: m for m in data["modules"]}
    assert "module:tests.t" not in mods                   # tests are left out
    m = mods["module:pkg.m"]
    assert m["eligible_defs"] == 2 and m["sampled_defs"] == 2 and m["questions"] == ["i1"] and m["answer_ok"] == 0.0
    assert [d["name"] for d in m["defs"]] == ["f", "g"]
    assert data["imports"] == [{"src": "module:pkg.n", "dst": "module:pkg.m", "weight": 1}]
    assert data["def_edges"] == [{"src": "function:pkg.m.f", "dst": "function:pkg.m.g", "kind": "calls", "count": 1}]
    assert mods["module:pkg.n"]["answer_ok"] is None


def test_export_writes_the_bundle(tmp_path):
    gold = tmp_path / "g.jsonl"
    gold.write_text(json.dumps(golden()) + "\n", encoding="utf-8")
    for name, row, report in (("ret", RET, {"overall": {}, "by": {}, "questions": 1}),
                              ("full", FULL, {"overall": {}, "attribution": {}, "answerer": "kaggle:m", "judge": "groq:j"})):
        d = tmp_path / name
        d.mkdir()
        (d / "results.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (d / "report.json").write_text(json.dumps(report), encoding="utf-8")
    sizes = export(gold, tmp_path / "ret", tmp_path / "full", tiny_graph(), lambda p: FILE, tmp_path / "out",
                   sample={"config": {"n": 1, "seed": 7}, "coverage": {"strata": {"covered": 1, "eligible": 1}}})
    assert set(sizes) == {"meta", "reports", "questions", "graph"}
    meta = json.loads((tmp_path / "out" / "meta.json").read_text(encoding="utf-8"))
    assert meta["repo"] == "proj" and meta["hops"] == {"2": 1} and meta["full_run"]["answerer"] == "kaggle:m"
    assert meta["sample"]["seed"] == 7 and meta["sample"]["coverage"]["strata"]["covered"] == 1


def test_local_paths_are_redacted():
    from rie_eval.site_export import redact_paths

    root = r"c:\Users\someone\work\repo\backend\data\repos\fastapi"
    text = (r"See `c:\Users\someone\work\repo\backend\data\repos\fastapi\fastapi\routing.py` "
            r"and C:/Users/someone/work/repo/backend/data/repos/fastapi/fastapi/params.py, "
            r"plus C:\Users\someone\other\x.py")
    out = redact_paths(text, [root])
    assert r"`fastapi\routing.py`" in out and " fastapi/params.py" in out
    assert "someone" not in out and r"~\other\x.py" in out
    assert redact_paths("nothing local", [root]) == "nothing local"


def test_export_refuses_to_publish_local_paths(tmp_path):
    import pytest

    leaky = dict(FULL, verdict={"key_facts": ["stated", "stated"], "claims": []})
    gold = tmp_path / "g.jsonl"
    gold.write_text(json.dumps(golden(question=r"In D:\Users\bob\x.py?")) + "\n", encoding="utf-8")
    for name, row in (("ret", RET), ("full", leaky)):
        d = tmp_path / name
        d.mkdir()
        (d / "results.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (d / "report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="local paths"):
        export(gold, tmp_path / "ret", tmp_path / "full", tiny_graph(), lambda p: FILE, tmp_path / "out")
