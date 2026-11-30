"""Regression tests for the PR #1 code-review findings."""
from rie_eval.evaluate import judging
from rie_eval.evaluate.answering import BackendAnswerer, context_of
from rie_eval.evaluate.metrics import Chunk
from rie_eval.site_export import HOME_PATH, redact_paths


def test_citations_match_whole_path_segments_only():
    # `fastapi/domain.py` is not a citation of `main.py`
    assert judging.cited_files("see fastapi/domain.py", {"main.py"}) == {"?domain.py"}
    assert judging.cited_files("see pkg/main.py", {"main.py"}) == {"main.py"}
    assert judging.cited_files("see main.py", {"pkg/main.py"}) == {"pkg/main.py"}


def test_citations_keep_leading_dots_of_real_paths():
    found = judging.cited_files("see .github/workflows/ci.yml and ./pkg/a.py", {".github/workflows/ci.yml", "pkg/a.py"})
    assert found == {".github/workflows/ci.yml", "pkg/a.py"}


def test_context_ends_at_the_templates_question_section():
    prompt = "Chat\nContext:\nchunk one\n\nQuestion:\nan FAQ line inside a chunk\nchunk two\n\nQuestion:\nreal q?\n"
    assert context_of(prompt) == "chunk one\n\nQuestion:\nan FAQ line inside a chunk\nchunk two"


class TwoChunkRetriever:
    def retrieve_with_state(self, question):
        ctx = [Chunk("a.py", 1, 5), Chunk("b.py", 1, 5)]
        return ctx, ctx, {}, {"query": question, "retrieved_chunks": [], "telemetry": {}}


def test_halved_context_is_what_gets_scored():
    answerer = BackendAnswerer.__new__(BackendAnswerer)
    answerer.retriever, answerer.client, answerer.max_tokens = TwoChunkRetriever(), None, 10
    answerer._generate = lambda state, llm: {"answer": "x", "telemetry": {"context_chunks": 1,
                                                                          "generation_degraded": True}}
    a = answerer.answer("q?")
    assert [c.path for c in a["context"]] == ["a.py"] and a["degraded"]
    assert len(a["candidates"]) == 2   # the top-k list itself is unchanged


def test_posix_home_paths_are_redacted():
    assert redact_paths("see /home/alice/repo/x.py", ["/home/alice/repo"]) == "see x.py"
    assert redact_paths("and /Users/bob/other/y.py") == "and ~/other/y.py"
    assert HOME_PATH.search("/home/carol/z") and not HOME_PATH.search("fastapi/home/views.py")
    # web routes in code are not home folders
    assert not HOME_PATH.search('@app.get("/users/me")') and not HOME_PATH.search('"/home/"')
    assert HOME_PATH.search(r"C:\USERS\dan\x.py") and HOME_PATH.search(r"c:/users/dan/x.py")


def test_generation_config_errors_become_a_failed_answer(monkeypatch):
    import backend.app.graph.nodes.generation_node as gen

    def broken():
        raise RuntimeError("GOOGLE_API_KEY is not set")

    monkeypatch.setattr(gen, "_default_llm", broken)
    chunk = {"content": "def f(): pass", "distance": 0.1, "metadata": {"source": "a.py", "start_line": 1, "end_line": 1}}
    out = gen.generation_node({"query": "q?", "retrieved_chunks": [chunk], "chat_history": [], "telemetry": {}})
    assert "could not generate" in out["answer"]
    assert "GOOGLE_API_KEY" in out["telemetry"]["generation_error"]
