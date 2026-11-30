"""rie_eval question generation: excerpts, checks, the run loop, outputs.
LLMs are scripted fakes; the checkout is a real git repo."""
import json
import re
from collections import Counter

import pytest

from rie_eval.cli import main
from rie_eval.graph import build_graph
from rie_eval.llm import LLMError, Reply
from rie_eval.questions import Checkout, GenConfig, QuestionRun, RunRefused, summarize
from rie_eval.questions.checks import (NameIndex, Rejected, check_generation, evaluate_verdict, names_symbol,
                                       parse_json)
from rie_eval.questions.source import Excerpt, shown_ranges
from rie_eval.sample import SampleConfig, sample_graph
from test_eval_graph_build import write_repo

EXCERPT = re.compile(r'<excerpt n="(\d+)" path="[^"]+" lines="(\d+)-(\d+)">')
LOOSE = dict(min_loc=1, min_doc_chars=1)


class FakeLLM:
    def __init__(self, label, respond):
        self.label = label
        self.respond = respond
        self.calls = []
        self.stats = Counter()

    def complete(self, messages, json_mode=False, max_tokens=1024, temperature=0.0):
        self.calls.append(messages)
        self.stats["calls"] += 1
        return Reply(self.respond(messages))


def good_generation(messages, question="How does this code turn its input into a result?"):
    """Cites the first line of every excerpt in the (first) user message."""
    found = EXCERPT.findall(messages[1]["content"])
    facts = [{"fact": f"Fact from excerpt {n}.", "excerpt": int(n), "lines": [int(a), int(a)]} for n, a, _ in found]
    if len(facts) == 1:
        facts.append(dict(facts[0], fact="Another fact."))
    return json.dumps({"question": question, "difficulty": "medium", "key_facts": facts})


def facts_in(messages):
    return len(re.findall(r"^\d+\. ", messages[1]["content"], re.M))


def judge_ok(messages):
    n = facts_in(messages)
    answers = {"A": [True] * n}
    if "<answer B>" in messages[1]["content"]:
        answers["B"] = [True] + [False] * (n - 1)
    return json.dumps({"answers": answers, "question": {"yes_no": False, "answerable_from_name_alone": False,
                                                        "clear": True, "single_answer": True}})


def fakes(gen=good_generation, judge=judge_ok):
    return (FakeLLM("fake:gen", gen), FakeLLM("fake:checker", lambda m: "An answer."), FakeLLM("fake:judge", judge))


@pytest.fixture
def setup(tmp_path, git_identity):
    from git import Repo

    root = write_repo(tmp_path / "proj")
    repo = Repo.init(root)
    repo.git.add(A=True)
    repo.git.commit("-m", "init")
    graph = build_graph(root)
    sample = sample_graph(graph, SampleConfig(n=8, seed=0, **LOOSE))
    return root, graph, sample


def make_run(setup, cfg=None, gen=good_generation, judge=judge_ok, embed=None):
    root, graph, sample = setup
    g, c, j = fakes(gen, judge)
    run = QuestionRun(sample, graph, Checkout(root), cfg or GenConfig(), g, c, j, embed=embed, log=lambda *_: None)
    return run, (g, c, j)


# -- excerpts ---------------------------------------------------------------------------
def test_shown_ranges_window_long_spans():
    assert shown_ranges(10, 50, max_lines=150) == [(10, 50)]
    r = shown_ranges(1, 400, focus=[300], max_lines=150)
    assert r[0] == (1, 25) and any(a <= 300 <= b for a, b in r)
    assert sum(b - a + 1 for a, b in r) <= 150
    assert shown_ranges(1, 400, max_lines=150) == [(1, 150)]


def test_excerpt_numbers_lines_and_marks_gaps(setup):
    root, graph, _ = setup
    ev = {"path": "pkg/core.py", "start_line": 1, "end_line": 41}
    e = Checkout(root).excerpt(1, ev, focus=[30], max_lines=20)
    assert '<excerpt n="1" path="pkg/core.py" lines="1-41">' in e.text
    assert "   30 |" in e.text and "not shown" in e.text
    assert e.shows(30, 30) and not e.shows(1, 41)


def test_checkout_refuses_paths_outside_it(setup):
    root, _, _ = setup
    assert not Checkout(root).fresh({"path": "../outside.py", "start_line": 1, "end_line": 1, "sha": "x"})


# -- deterministic checks --------------------------------------------------------------------
def test_names_symbol():
    assert not names_symbol("How does the engine run its jobs?", "run")
    assert names_symbol("What does `Engine.run` return?", "run")
    assert names_symbol("What happens when run() fails?", "run")
    assert names_symbol("What does field_annotation_is_sequence check?", "field_annotation_is_sequence")
    assert not names_symbol("What does field_annotation_is_scalar_sequence check?", "field_annotation_is_sequence")
    assert names_symbol("How is APIRouter configured?", "APIRouter")


def test_parse_json_tolerates_fences_and_chatter():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    for bad in ("", "no json here", '{"a": '):
        with pytest.raises(Rejected):
            parse_json(bad)


def _item(sample, kind):
    return next(it for it in sample.items + sample.backups if it["kind"] == kind)


def _check(setup, item, obj, style="two_hop"):
    root, graph, _ = setup
    co = Checkout(root)
    ex = [co.excerpt(i, ev) for i, ev in enumerate(item["evidence"], 1)]
    return check_generation(obj, item, graph, ex, co, NameIndex(graph), style)


def test_generation_checks(setup):
    root, graph, sample = setup
    calls = _item(sample, "calls")
    e1, e2 = calls["evidence"]
    good = {"question": "How does the caller prepare its value?", "key_facts": [
        {"fact": "a", "excerpt": 1, "lines": [e1["start_line"]] * 2},
        {"fact": "b", "excerpt": 2, "lines": [e2["start_line"]] * 2}]}
    assert _check(setup, calls, good)["key_facts"][1]["path"] == e2["path"]

    callee = graph.nodes[calls["nodes"][1]].name
    cases = {
        "leak": dict(good, question=f"What does `{callee}` do for the caller?"),
        "yes/no": dict(good, question="Does the caller prepare its value?"),
        "question mark": dict(good, question="Explain the caller."),
        "each excerpt": dict(good, key_facts=[good["key_facts"][0], good["key_facts"][0]]),
        "does not show": dict(good, key_facts=[{"fact": "a", "excerpt": 1, "lines": [900, 900]},
                                               good["key_facts"][1]]),
        "not in excerpt": dict(good, key_facts=[{"fact": "uses `zzz_missing`", "excerpt": 1,
                                               "lines": [e1["start_line"]] * 2}, good["key_facts"][1]]),
        "2 to 4": dict(good, key_facts=good["key_facts"][:1]),
    }
    for expected, obj in cases.items():
        with pytest.raises(Rejected, match=expected):
            _check(setup, calls, obj)


def test_ambiguous_names_must_be_qualified(setup):
    _, _, sample = setup
    item = _item(sample, "calls")
    e1, e2 = item["evidence"]
    facts = [{"fact": "a", "excerpt": 1, "lines": [e1["start_line"]] * 2},
             {"fact": "b", "excerpt": 2, "lines": [e2["start_line"]] * 2}]
    with pytest.raises(Rejected, match="ambiguous"):
        _check(setup, item, {"question": "Why does `__init__` set a flag here?", "key_facts": facts})
    _check(setup, item, {"question": "Why does `Engine.__init__` set a flag here?", "key_facts": facts})


def test_style_is_detected_and_behavioural_must_not_name(setup):
    _, graph, sample = setup
    item = next(it for it in sample.items + sample.backups if it["pool"] == "code")
    name = graph.nodes[item["nodes"][0]].name
    ev = item["evidence"][0]
    facts = [{"fact": "a", "excerpt": 1, "lines": [ev["start_line"]] * 2},
             {"fact": "b", "excerpt": 1, "lines": [ev["end_line"]] * 2}]
    named = {"question": f"What does `{name}` compute from its input?", "key_facts": facts}
    assert _check(setup, item, named, style="named")["style"] == "named"
    with pytest.raises(Rejected, match="behavioural"):
        _check(setup, item, named, style="behavioural")
    plain = {"question": "Which helper computes a value from its input?", "key_facts": facts}
    assert _check(setup, item, plain, style="named")["style"] == "behavioural"


def test_evaluate_verdict_rules():
    facts = [{"excerpt": 1}, {"excerpt": 1}, {"excerpt": 2}]
    q = {"yes_no": False, "answerable_from_name_alone": False, "clear": True, "single_answer": True}
    ok = {"answers": {"A": [True, True, False], "B": [True, False, False]}, "question": q}
    assert evaluate_verdict(ok, facts, 2) == {"answerable": "2/3", "first_excerpt_only": "1/3"}
    bad = {
        "answerable": {"answers": {"A": [True, False, False], "B": [False] * 3}, "question": q},
        "first excerpt alone": {"answers": {"A": [True] * 3, "B": [False, False, True]}, "question": q},
        "names alone": {"answers": {"A": [True] * 3, "B": [False] * 3},
                        "question": dict(q, answerable_from_name_alone=True)},
        "not 3 booleans": {"answers": {"A": [True]}, "question": q},
    }
    for expected, verdict in bad.items():
        with pytest.raises(Rejected, match=expected):
            evaluate_verdict(verdict, facts, 2)


# -- the run ------------------------------------------------------------------------------------
def test_run_accepts_good_items_with_full_records(setup):
    run, (g, c, j) = make_run(setup)
    result = run.run()
    _, graph, sample = setup
    assert result.status == "complete" and not result.rejected
    assert len(result.golden) == sample.config["n"]
    for rec in result.golden:
        assert rec["commit"] == sample.meta["commit"] and rec["generator"] == "fake:gen"
        assert rec["template_question"].endswith("?") and rec["checks"]["answerable"]
        for f in rec["key_facts"]:
            assert any(f["path"] == e["path"] and e["start_line"] <= f["start_line"] <= f["end_line"] <= e["end_line"]
                       for e in rec["gold_evidence"])
        assert rec["weight"] > 0
    two_hop = sum(r["hops"] == 2 for r in result.golden)
    assert len(c.calls) == len(result.golden) + two_hop  # B answers only for two-hop items
    assert all(len(m) == 2 for m in c.calls)


def test_retry_feeds_the_reason_back(setup):
    seen = []

    def gen(messages):
        seen.append(len(messages))
        return "not json" if len(messages) == 2 and len(seen) == 1 else good_generation(messages)

    run, (g, _, _) = make_run(setup, gen=gen)
    result = run.run()
    assert not result.rejected
    assert seen[:2] == [2, 4]
    assert g.calls[1][-1]["content"].startswith("That reply was rejected: reply has no JSON object")


def test_rejected_items_are_replaced_from_the_same_stratum(setup):
    def judge(messages):
        verdict = json.loads(judge_ok(messages))
        if "B" in verdict["answers"]:
            verdict["answers"]["B"] = [True] * len(verdict["answers"]["B"])  # answerable from excerpt 1
        return json.dumps(verdict)

    run, _ = make_run(setup, judge=judge)
    result = run.run()
    _, _, sample = setup
    reasons = Counter(r["reason"].split(":")[0] for r in result.rejected)
    assert reasons and set(reasons) == {"two-hop"}
    assert all(r["hops"] == 1 for r in result.golden)
    replaced = [it for it in sample.items if "replaces" in it]
    dropped = {d["id"]: d for d in sample.dropped}
    assert all(dropped[it["replaces"]]["stratum"] == it["stratum"] for it in replaced)


def test_stale_spans_are_dropped(setup):
    root, graph, sample = setup
    target = sample.items[0]
    ev = target["evidence"][0]
    p = root / ev["path"]
    lines = p.read_text(encoding="utf-8").splitlines()
    lines[ev["start_line"] - 1] += "  # edited after the graph was built"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = make_run(setup)[0].run()
    stale = [r for r in result.rejected if r["reason"].startswith("stale")]
    assert target["id"] in {r["id"] for r in stale}
    assert target["id"] not in {g["id"] for g in result.golden}
    assert "uncommitted changes" in " ".join(result.warnings)


def test_preflight_refuses_mismatched_checkout(setup):
    from git import Repo

    root, graph, sample = setup
    (root / "new.py").write_text("x = 1\n", encoding="utf-8")
    repo = Repo(root)
    repo.git.add("new.py")
    repo.git.commit("-m", "later")
    run, _ = make_run(setup)
    with pytest.raises(RunRefused, match="pinned"):
        run.run()

    other = build_graph(root, name="other")
    with pytest.raises(RunRefused, match="graph"):
        QuestionRun(sample, other, Checkout(root), GenConfig(), log=lambda *_: None).preflight()


def test_fatal_llm_error_stops_and_keeps_what_was_done(setup):
    n = [0]

    def gen(messages):
        n[0] += 1
        if n[0] == 3:
            raise LLMError("groq: rate limit or daily quota still exhausted")
        return good_generation(messages)

    run, _ = make_run(setup, gen=gen)
    result = run.run()
    assert result.status == "incomplete" and "quota" in result.error
    assert len(result.golden) == 2


def test_per_item_llm_error_drops_only_that_item(setup):
    n = [0]

    def gen(messages):
        n[0] += 1
        if n[0] == 1:
            raise LLMError("gemini: request rejected: prompt is too long", fatal=False)
        return good_generation(messages)

    result = make_run(setup, gen=gen)[0].run()
    assert result.status == "complete" and result.rejected[0]["reason"].startswith("llm")


def test_near_duplicates_are_replaced(setup):
    dims = {}

    def embed(texts):  # "same" questions share a vector; every other question gets its own
        out = []
        for t in texts:
            key = "same" if "same" in t else t
            dims.setdefault(key, len(dims))
            out.append([1.0 if i == dims[key] else 0.0 for i in range(64)])
        return out

    n = [0]

    def gen(messages):
        n[0] += 1
        q = "Which same thing happens here?" if n[0] <= 2 else f"How does variant {n[0]} behave?"
        return good_generation(messages, question=q)

    result = make_run(setup, gen=gen, embed=embed)[0].run()
    assert [r["reason"].split(":")[0] for r in result.rejected] == ["duplicate"]
    assert sum("same" in g["question"] for g in result.golden) == 1


def test_deterministic_only_mode_skips_check_models(setup):
    run, (g, c, j) = make_run(setup, cfg=GenConfig(llm_checks=False))
    result = run.run()
    assert len(result.golden) == 8 and not c.calls and not j.calls
    assert result.golden[0]["checker"] is None


def test_summary_counts(setup):
    run, (g, c, j) = make_run(setup, cfg=GenConfig(limit=3))
    result = run.run()
    report = summarize(result, setup[2], GenConfig(limit=3), {"generator": g, "checker": c, "judge": j})
    assert report["counts"]["target"] == 3 and report["counts"]["accepted"] == 3
    assert report["llms"] == {"generator": "fake:gen", "checker": "fake:checker", "judge": "fake:judge"}


def test_cli_dry_run_calls_no_llm(setup, tmp_path, capsys, monkeypatch):
    root, graph, sample = setup
    gpath = graph.save(tmp_path / "g.json")
    spath = sample.save(tmp_path / "s.json")
    for var in ("GROQ_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("rie_eval.cli._load_env", lambda: None)
    out = tmp_path / "out"
    assert main(["questions", str(spath), "--repo", str(root), "--graph", str(gpath), "--dry-run",
                 "--out-dir", str(out)]) == 0
    text = capsys.readouterr().out
    assert "no LLM called" in text and "generator" in text
    prompts = (out / "s.prompts.md").read_text(encoding="utf-8")
    assert prompts.count("## i") == 8 and "<excerpt" in prompts
    # Without keys, a real run stops before calling anything.
    assert main(["questions", str(spath), "--repo", str(root), "--graph", str(gpath), "--out-dir", str(out)]) == 2


def test_limit_spreads_across_strata(setup):
    from rie_eval.questions.pipeline import spread

    _, _, sample = setup
    picked = spread(sample.items, 4)
    strata = {it["stratum"] for it in sample.items}
    assert len(picked) == 4 and len({it["stratum"] for it in picked}) == min(4, len(strata))
    assert {it["pool"] for it in picked} == {it["pool"] for it in sample.items}  # every pool, not just code
    assert spread(sample.items, None) == sample.items


def test_quoted_names_may_sit_outside_the_cited_lines_but_not_outside_the_excerpt(setup):
    _, graph, sample = setup
    item = _item(sample, "calls")
    e1, e2 = item["evidence"]
    callee = graph.nodes[item["nodes"][1]].name
    lines = Checkout(setup[0]).lines(e1["path"])
    wrong = next(n for n in range(e1["start_line"], e1["end_line"] + 1) if callee not in lines[n - 1])
    facts = [{"fact": f"it calls `{callee}`", "excerpt": 1, "lines": [wrong, wrong]},
             {"fact": "b", "excerpt": 2, "lines": [e2["start_line"]] * 2}]
    _check(setup, item, {"question": "How does the caller use its value?", "key_facts": facts})
    facts[0]["fact"] = "it calls `made_up_helper`"
    with pytest.raises(Rejected, match="not in excerpt 1"):
        _check(setup, item, {"question": "How does the caller use its value?", "key_facts": facts})


def test_line_asides_are_stripped_from_facts(setup):
    _, _, sample = setup
    item = _item(sample, "calls")
    e1, e2 = item["evidence"]
    obj = {"question": "How does the caller use its value?", "key_facts": [
        {"fact": f"It runs first (line {e1['start_line']}).", "excerpt": 1, "lines": [e1["start_line"]] * 2},
        {"fact": "b (lines 1-2)", "excerpt": 2, "lines": [e2["start_line"]] * 2}]}
    facts = _check(setup, item, obj)["key_facts"]
    assert [f["fact"] for f in facts] == ["It runs first.", "b"]


def test_cli_interrupted_run_writes_partial_files_and_keeps_finished_ones(setup, tmp_path, monkeypatch):
    root, graph, sample = setup
    gpath, spath = graph.save(tmp_path / "g.json"), sample.save(tmp_path / "s.json")
    out = tmp_path / "out"
    out.mkdir()
    (out / "s.jsonl").write_text('{"finished": true}\n', encoding="utf-8")

    def quota(messages):
        raise LLMError("gemini: quota exhausted")

    clients = {"groq": FakeLLM("fake:gen", good_generation), "gemini": FakeLLM("fake:judge", quota)}
    monkeypatch.setattr("rie_eval.cli._load_env", lambda: None)
    monkeypatch.setattr("rie_eval.llm.get_client", lambda spec, cache=None: clients[str(spec).split(":")[0]])
    monkeypatch.setattr("rie_eval.cli.LLM_CACHE", tmp_path / "cache.sqlite")
    code = main(["questions", str(spath), "--repo", str(root), "--graph", str(gpath), "--no-dedup",
                 "--out-dir", str(out)])
    assert code == 1
    assert (out / "s.jsonl").read_text(encoding="utf-8") == '{"finished": true}\n'
    report = json.loads((out / "s.partial.report.json").read_text(encoding="utf-8"))
    assert report["status"] == "incomplete" and "quota" in report["error"]
    assert (out / "s.partial.jsonl").exists()


def test_reexport_facts_may_quote_the_package_name(setup):
    from rie_eval.sample.candidates import build_candidates
    from rie_eval.sample.manifest import make_item

    _, graph, _ = setup
    cand = next(c for c in build_candidates(graph, SampleConfig(n=8, **LOOSE))[0] if c.kind == "reexport")
    item = make_item(graph, cand, "primary")
    e1, e2 = item["evidence"]
    pkg = graph.nodes[item["nodes"][0]].qualname
    facts = [{"fact": f"`{pkg}` exposes it", "excerpt": 1, "lines": [e1["start_line"]] * 2},
             {"fact": f"`{pkg}.__init__` imports it", "excerpt": 1, "lines": [e1["start_line"]] * 2},
             {"fact": "b", "excerpt": 2, "lines": [e2["start_line"]] * 2}]
    _check(setup, item, {"question": "How does the exported engine behave?", "key_facts": facts})


def test_line_ranges_in_several_shapes_and_python_names_allowed(setup):
    from rie_eval.questions.checks import _line_range

    assert _line_range([3, 5]) == [3, 5] and _line_range([4]) == [4, 4]
    assert _line_range("3-5") == [3, 5] and _line_range("7") == [7, 7]
    assert _line_range("x") is None and _line_range([1, "2"]) is None
    _, _, sample = setup
    item = _item(sample, "calls")
    e1, e2 = item["evidence"]
    obj = {"question": "How does the caller use its value?", "key_facts": [
        {"fact": "it returns `True` or `None`", "excerpt": 1, "lines": f"{e1['start_line']}-{e1['start_line']}"},
        {"fact": "b", "excerpt": 2, "lines": [e2["start_line"]]}]}
    _check(setup, item, obj)


def test_a_malformed_judge_verdict_gets_one_retry(setup):
    calls = [0]

    def judge(messages):
        calls[0] += 1
        if calls[0] == 1:
            return json.dumps({"answers": {"A": [True]}, "question": {}})  # wrong number of booleans
        return judge_ok(messages)

    run, _ = make_run(setup, judge=judge, cfg=GenConfig(limit=1))
    result = run.run()
    assert len(result.golden) == 1 and not result.rejected
