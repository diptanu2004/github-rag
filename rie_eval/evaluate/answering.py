"""Answer pass: the backend's own retrieval, merge and generation nodes, with
the answering model swapped for one of rie_eval's providers.

generation_node builds the real prompt (template, context formatting, token
budget, the halve-the-context retry); `ClientLLM` only replaces the model call
and records the exact prompt, so the judge later sees precisely the context the
answer was written from.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

from ..llm import LLMError
from .backend import BackendRetriever, _quiet

CONTEXT_START = "\nContext:\n"
CONTEXT_END = "\n\nQuestion:\n"


class ClientLLM:
    """Duck-types the LangChain chat model generation_node calls."""

    def __init__(self, client, max_tokens=1536, temperature=0.0):
        self.client = client
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.prompts = []
        self.fatal = None

    def invoke(self, prompt_text):
        self.prompts.append(prompt_text)
        try:
            reply = self.client.complete([{"role": "user", "content": prompt_text}],
                                         max_tokens=self.max_tokens, temperature=self.temperature)
        except LLMError as e:
            if e.fatal:
                self.fatal = e   # generation_node swallows errors; the run must still stop
            raise
        return SimpleNamespace(content=reply.text, usage=reply.usage)


def context_of(prompt_text):
    """The context section of generation_node's prompt."""
    start = prompt_text.find(CONTEXT_START)
    end = prompt_text.rfind(CONTEXT_END)  # last: a retrieved chunk may contain the same text
    if start < 0 or end < 0:
        return ""
    return prompt_text[start + len(CONTEXT_START):end].strip()


class BackendAnswerer:
    def __init__(self, retriever: BackendRetriever, client, max_tokens=1536):
        self.retriever = retriever
        self.client = client
        self.max_tokens = max_tokens
        with _quiet():
            from backend.app.graph.nodes.generation_node import generation_node

        self._generate = generation_node

    def answer(self, question):
        """-> dict(candidates, context, info, answer, context_text, seconds, error, degraded)"""
        candidates, context, info, merged_state = self.retriever.retrieve_with_state(question)
        llm = ClientLLM(self.client, max_tokens=self.max_tokens)
        started = time.monotonic()
        with _quiet():
            out = self._generate(merged_state, llm=llm)
        if llm.fatal is not None:
            raise llm.fatal
        telemetry = out.get("telemetry", {})
        # generation_node may have halved the context after a context-length
        # error; score against the chunks the model was actually sent.
        sent = telemetry.get("context_chunks")
        if isinstance(sent, int) and 0 <= sent < len(context):
            context = context[:sent]
        return {
            "candidates": candidates, "context": context, "info": info,
            "answer": out.get("answer", ""),
            "context_text": context_of(llm.prompts[-1]) if llm.prompts else "",
            "seconds": round(time.monotonic() - started, 2),
            "error": telemetry.get("generation_error"),
            "degraded": bool(telemetry.get("generation_degraded")),
            "context_chunks": telemetry.get("context_chunks"),
        }
