"""rie_eval full-pipeline evaluation: the judge's verdict rules and scores,
citations, the answer pass through the backend's real generation node (with a
fake model), the run loop, failure attribution and the report."""
import json
from collections import Counter

import pytest

from rie_eval.evaluate import full_mode as fm
from rie_eval.evaluate import judging
from rie_eval.evaluate.answering import BackendAnswerer, ClientLLM, context_of
from rie_eval.evaluate.metrics import Chunk
from rie_eval.llm import LLMError, Reply
from rie_eval.questions.checks import Rejected


class FakeClient:
    def __init__(self, respond, label="fake:m"):
        self.respond, self.label, self.spec = respond, label, label
        self.calls, self.stats = [], Counter()

    def complete(self, messages, json_mode=False, max_tokens=1024, temperature=0.0):
        self.calls.append(messages)
        return Reply(self.respond(messages))


def verdict(facts=("stated", "stated"), claims=None, relevance=5, refusal=False):
    claims = claims if claims is not None else [{"claim": "c", "in_context": True, "correct": True}]
    return {"key_facts": list(facts), "claims": claims, "relevance": relevance, "refusal": refusal}


# -- judge rules ------------------------------------------------------------------------
def test_scores_from_labels():
    s = judging.scores(verdict(("stated", "partial", "missing", "stated"),
                               [{"claim": "a", "in_context": True, "correct": True},
                                {"claim": "b", "in_context": False, "correct": None},
                                {"claim": "c", "in_context": True, "correct": None}], relevance=4))
    assert s["completeness"] == pytest.approx(2.5 / 4) and s["correct"] == 1.0
    assert s["faithfulness"] == pytest.approx(2 / 3) and s["claim_accuracy"] == 1.0
    assert s["relevance"] == 0.75 and s["answer_ok"] == 0.0          # 0.625 < 0.75
    wrong = judging.scores(verdict(("stated", "contradicted")))
    assert wrong["correct"] == 0.0 and wrong["answer_ok"] == 0.0
    refuted = judging.scores(verdict(claims=[{"claim": "x", "in_context": True, "correct": False}]))
    assert refuted["correct"] == 0.0 and refuted["claim_accuracy"] == 0.0


@pytest.mark.parametrize("bad", [
    verdict(("stated",)),                                   # wrong number of fact labels
    verdict(("stated", "maybe")),                           # unknown label
    verdict(claims=[{"claim": "x", "in_context": "yes", "correct": True}]),
    verdict(relevance=9),
    {**verdict(), "refusal": "no"},
])
def test_malformed_verdicts_are_rejected(bad):
    with pytest.raises(Rejected, match="judge:"):
        judging.validate(bad, 2)


def test_judge_retries_a_malformed_verdict_once():
    replies = iter([json.dumps(verdict(("stated",))), json.dumps(verdict())])
    client = FakeClient(lambda m: next(replies))
    v, s = judging.judge(client, "q?", "ctx", "gold", [{"fact": "a"}, {"fact": "b"}], "answer")
    assert s["answer_ok"] == 1.0 and len(client.calls) == 2
    assert "rejected" in client.calls[1][-1]["content"]
    user = client.calls[0][1]["content"]
    assert "<context>\nctx\n</context>" in user and "<gold>\ngold\n</gold>" in user and "1. a" in user


def test_citations_match_absolute_and_relative_paths():
    answer = ("See `C:\\work\\repos\\fastapi\\fastapi\\routing.py` and `fastapi/params.py`, "
              "also some_other.py.")
    s = judging.citation_scores(answer, {"fastapi/routing.py"}, {"fastapi/params.py"})
    assert s["cites"] == 1.0 and s["cites_gold"] == 1.0
    assert s["citation_in_context"] == pytest.approx(1 / 3)     # routing.py of routing, params, ?some_other
    assert judging.citation_scores("no files here", {"a.py"}, {"a.py"})["cites"] == 0.0


# -- the answer pass, through the backend's real generation node ------------------------------
class FakeRetriever:
    def retrieve_with_state(self, question):
        chunk = {"content": "def helper():\n    return 42", "distance": 0.1,
                 "metadata": {"source": "/repo/pkg/a.py", "start_line": 3, "end_line": 4, "repo_id": "r"}}
        state = {"query": question, "retrieved_chunks": [chunk], "chat_history": [], "telemetry": {}}
        return [Chunk("pkg/a.py", 3, 4)], [Chunk("pkg/a.py", 3, 4)], {"detected_file": None}, state


def test_answer_pass_uses_the_backend_prompt_and_captures_its_context():
    client = FakeClient(lambda m: "It returns 42 (pkg/a.py).")
    a = BackendAnswerer(FakeRetriever(), client).answer("What does helper return?")
    assert a["answer"] == "It returns 42 (pkg/a.py)." and not a["error"]
    prompt = client.calls[0][0]["content"]
    assert "You are a senior software engineer assistant." in prompt   # the backend's own template
    assert "return 42" in a["context_text"] and "What does helper return?" not in a["context_text"]
    assert "(Lines 3-4)" in a["context_text"]


def test_a_fatal_answerer_error_stops_instead_of_being_swallowed():
    def boom(m):
        raise LLMError("kaggle: no response (APIConnectionError)")

    with pytest.raises(LLMError, match="no response"):
        BackendAnswerer(FakeRetriever(), FakeClient(boom)).answer("q?")
    soft = BackendAnswerer(FakeRetriever(), FakeClient(lambda m: (_ for _ in ()).throw(
        LLMError("kaggle: request rejected", fatal=False))))
    assert soft.answer("q?")["error"]   # per-item errors become a failed answer, the run goes on


def test_context_of():
    assert context_of("x\nContext:\nAAA\nBBB\n\nQuestion:\nq?\n") == "AAA\nBBB"
    assert context_of("no sections") == ""
    llm = ClientLLM(FakeClient(lambda m: "hi"))
    assert llm.invoke("p").content == "hi" and llm.prompts == ["p"]


# -- the run ------------------------------------------------------------------------------
def item(i, gold, hops=1):
    return {"id": f"i{i}", "question": f"q{i}?", "type": "function", "pool": "code", "hops": hops,
            "style": "named", "area": "pkg", "stratum": "s", "weight": 1.0,
            "gold_evidence": [{"path": p, "start_line": a, "end_line": b, "node": "n"} for p, a, b in gold],
            "key_facts": [{"fact": "f1", "path": gold[0][0], "start_line": gold[0][1], "end_line": gold[0][1]},
                          {"fact": "f2", "path": gold[0][0], "start_line": gold[0][1], "end_line": gold[0][1]}]}


class FakeAnswerer:
    def __init__(self, contexts):
        self.contexts = contexts

    def answer(self, question):
        ctx = self.contexts[question]
        return {"candidates": ctx, "context": ctx, "info": {}, "answer": f"answer to {question} in pkg/a.py",
                "context_text": "ctx", "seconds": 1.5, "error": None, "degraded": False, "context_chunks": len(ctx)}


class FakeCheckout:
    def excerpt(self, i, ev, focus=(), max_lines=150):
        from types import SimpleNamespace
        return SimpleNamespace(text=f"<excerpt {ev['path']}>")


def test_run_attribution_and_report():
    items = [item(1, [("pkg/a.py", 1, 5)]), item(2, [("pkg/a.py", 1, 5)]), item(3, [("pkg/b.py", 1, 5)])]
    contexts = {"q1?": [Chunk("pkg/a.py", 1, 5)], "q2?": [Chunk("pkg/a.py", 2, 3)], "q3?": [Chunk("pkg/x.py", 1, 5)]}
    labels = {"q1?": ("stated", "stated"), "q2?": ("stated", "missing"), "q3?": ("stated", "stated")}

    def judge_reply(messages):
        q = messages[1]["content"].split("\n", 1)[0].removeprefix("QUESTION: ")
        return json.dumps(verdict(labels[q]))

    judge_client = FakeClient(judge_reply)
    rows, status, error, _ = fm.run(items, FakeAnswerer(contexts), judge_client, FakeCheckout(), log=lambda *a: None)
    assert status == "complete" and [r["answer_ok"] for r in rows] == [1.0, 0.0, 1.0]
    assert "<excerpt pkg/a.py>" in judge_client.calls[0][1]["content"]
    report = fm.build_report(rows, {"golden": "g", "repo": "r", "commit": "c" * 40, "answerer": "a", "judge": "j"})
    assert report["attribution"] == {"judged": 3, "retrieval missed, answer ok": 1,
                                     "retrieval ok, answer ok": 1, "retrieval ok, answer wrong": 1}
    assert [g["id"] for g in report["generation_failures"]] == ["i2"]
    assert report["generation_failures"][0]["missing"] == ["f2"]
    md = fm.render_markdown(report)
    assert "Where wrong answers come from" in md and "| answer ok (complete and correct) |" in md


def test_answer_phase_skips_the_judge_and_a_fatal_judge_error_keeps_the_rows():
    items = [item(1, [("pkg/a.py", 1, 5)]), item(2, [("pkg/a.py", 1, 5)])]
    contexts = {"q1?": [Chunk("pkg/a.py", 1, 5)], "q2?": [Chunk("pkg/a.py", 1, 5)]}
    rows, status, _, _ = fm.run(items, FakeAnswerer(contexts), None, FakeCheckout(), phase="answer", log=lambda *a: None)
    assert status == "complete" and not any(r["judged"] for r in rows)

    def quota(messages):
        raise LLMError("groq: rate limit or quota still exhausted")

    rows, status, error, _ = fm.run(items, FakeAnswerer(contexts), FakeClient(quota), FakeCheckout(), log=lambda *a: None)
    assert status == "incomplete" and "quota" in error and len(rows) == 1 and rows[0]["answer"]
