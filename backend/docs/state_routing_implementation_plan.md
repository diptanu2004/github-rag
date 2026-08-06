# Implementation Plan: Conversation-Aware Routing Layer for GitHub RAG

## Objective

Extend the existing GitHub RAG system to support conversational interactions by introducing an LLM-based routing layer that intelligently decides whether a new user message requires fresh retrieval or can be answered using previously retrieved context.

The implementation should be modular, production-oriented, and compatible with the existing LangGraph workflow.

---

# High-Level Goals

Current workflow:

User Query
→ Repository Selection
→ Vector Retrieval
→ Context Builder
→ LLM
→ Response

Target workflow:

User Query
→ Conversation Router
→ (Reuse Context | Retrieve | Rewrite & Retrieve)
→ Context Builder
→ LLM
→ Response

The repository selection logic should remain unchanged.

---

# Phase 1: Conversation State

Extend the graph state to support conversational retrieval.

The state should contain:

* chat history
* current query
* previous retrieved documents
* routing decision
* rewritten query (if applicable)
* final context

The previous retrieved documents should persist between turns and be available to the router.

---

# Phase 2: Router Agent

Create a dedicated router node.

Responsibilities:

Input:

* conversation history
* latest user message
* metadata of previously retrieved documents

Output:

{
"action": "reuse_context"
}

or

{
"action": "retrieve"
}

or

{
"action": "rewrite_and_retrieve",
"rewritten_query": "..."
}

The router should not answer user questions.

It should only decide the execution path.

---

# Phase 3: Rewrite Agent

Only invoked when the router selects rewrite_and_retrieve.

Responsibilities:

Convert ambiguous follow-up questions into standalone retrieval queries.

Example:

"What happens after that?"

↓

"What happens after the repository indexing stage?"

This node should never generate an answer.

Only rewrite.

---

# Phase 4: Retrieval

Reuse the existing retrieval pipeline.

No changes should be made to:

* repository routing
* vector search
* metadata filtering

Only replace the query with the rewritten query if present.

After retrieval:

Store retrieved documents inside conversation state.

---

# Phase 5: Context Reuse

If the router selects reuse_context:

Skip repository selection.

Skip vector retrieval.

Reuse the retrieved documents from the previous turn.

Pass them directly to the context builder.

---

# Phase 6: LangGraph

Refactor the graph into conditional branches.

Conversation Router

↓

reuse_context
↓

Generation

---

retrieve
↓

Repository Selection

↓

Retriever

↓

Generation

---

rewrite_and_retrieve
↓

Rewrite Agent

↓

Repository Selection

↓

Retriever

↓

Generation

The graph should use conditional edges rather than placing routing logic inside a single node.

---

# Phase 7: Prompt Engineering

Router prompt should include:

* previous conversation
* latest user message
* previously retrieved filenames
* previous assistant response

Return JSON only.

The rewrite prompt should explicitly instruct the model to rewrite only.

---

# Phase 8: Logging

Add structured logs for debugging.

Example:

Conversation Router

Action:
reuse_context

Reason:
User requested clarification about previous answer.

Confidence:
0.93

Also log:

* retrieval latency
* generation latency
* retrieved files
* rewritten query (if any)

---

# Phase 9: API

The external API should remain unchanged.

The frontend should not require modifications.

Conversation routing should be completely internal to the backend.

---

# Phase 10: Testing

Validate the following scenarios.

Scenario 1

User:
Explain repository indexing.

User:
Can you explain the second step?

Expected:

Reuse previous context.

No retrieval.

---

Scenario 2

User:
Explain repository indexing.

User:
How does authentication work?

Expected:

Fresh retrieval.

---

Scenario 3

User:
Explain embeddings.

User:
Why is that necessary?

Expected:

Rewrite query.

Retrieve.

---

Scenario 4

User:
Explain repository indexing.

User:
Summarize your previous answer.

Expected:

Reuse previous context.

No retrieval.

---

# Non-Functional Requirements

* Keep router implementation modular.
* Do not modify existing repository routing logic.
* Keep retrieval service reusable.
* Avoid duplicated logic.
* Ensure all routing decisions are observable through logs.
* Maintain backward compatibility with the existing API.
* Design the implementation so additional routing actions can be added later (e.g., summarize, compare, explain code, etc.).
