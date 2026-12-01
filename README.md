# RIE: Repository Intelligence Engine

Ask questions about a GitHub repository and get answers grounded in its code and docs. RIE clones a repo, splits it
into code-aware chunks, embeds them, and answers through a LangGraph pipeline that retrieves the relevant code and
cites the files it used. It also includes an **evaluation harness** that measures how well that works, using questions
grounded in the repo's AST rather than in an LLM's opinion.

**[See the evaluation results →](https://diptanu2004.github.io/github-rag/)**

| fastapi, 97 questions | |
|---|---|
| Gold code retrieved in the top 5 | **92%** (MRR@20 0.82) |
| Answers complete and correct | **78%**: 93% when retrieval found all the code, 12% when it didn't |
| Two-hop questions (code + what it calls) with all their code retrieved in the top 5 | **33%** |

## How it works

```mermaid
flowchart LR
    q([question]) --> router{conversation<br/>router}
    router -->|follow-up needing new code| rewrite[rewrite as a<br/>standalone query]
    router -->|new topic| select[select repos]
    router -->|clarify the last answer| gen
    rewrite --> select --> retrieve[retrieve<br/>top 20 per repo] --> merge[rank, de-duplicate,<br/>fit token budget] --> gen[generate answer<br/>with citations]
```

- **Indexing** (`POST /repos/add`):
  - clones the repo, optionally only a subfolder, with symlinks disabled;
  - splits Python by function and class, keeping real line numbers;
  - splits docs and notebooks separately;
  - embeds the chunks with `all-MiniLM-L6-v2` into a per-repo ChromaDB collection (cosine distance).
- **Chat** (`POST /chat`): a LangGraph pipeline with a SQLite checkpointer:
  1. A router decides whether to answer from the previous turn's context, rewrite a follow-up into a standalone
     query, or retrieve for a new question.
  2. Retrieval fetches the top 20 chunks per repo. If the question names a file, it filters to that file.
  3. A merge step ranks, de-duplicates and fits the chunks into a token budget.
  4. The generator answers in Markdown and cites files.
- **LLM providers:** Gemini (default), Groq, or an OpenAI-compatible vLLM endpoint, chosen by `LLM_PROVIDER`
  (`backend/app/services/llm_factory.py`).

## Quickstart

Requirements: Python 3.12+ with [uv](https://docs.astral.sh/uv/), Node 20+, git.

```bash
# backend
uv sync
cp .env.example .env          # then fill in your keys (see Configuration)
uv run uvicorn backend.app.main:app --reload --port 8000

# frontend (another terminal)
cd frontend
npm install
npm run dev                   # http://localhost:5173
```

Index a repo from the UI, or through the API:

```bash
curl -X POST localhost:8000/repos/add -H "Content-Type: application/json" \
     -d '{"repo_url": "https://github.com/tiangolo/fastapi", "subdir": "fastapi"}'
```

The API docs are at `http://localhost:8000/docs`.

### Configuration (`.env`)

| Variable | Used for |
|---|---|
| `LLM_PROVIDER` | `gemini` (default), `groq` or `colab` (an OpenAI-compatible vLLM URL) |
| `GOOGLE_API_KEY` | Gemini |
| `GROQ_API_KEY`, `GROQ_MODEL` | Groq (default model `openai/gpt-oss-120b`) |
| `COLAB_BASE_URL` | the vLLM endpoint for `LLM_PROVIDER=colab` |
| `HF_TOKEN` | optional; faster Hugging Face downloads |
| `FRONTEND_ORIGINS` | CORS origins (default: the local Vite ports) |
| `LLM_CONTEXT_TOKENS`, `LLM_CONTEXT_BUDGET`, `LLM_MAX_CONTEXT_CHUNKS` | context budgeting (`backend/app/services/context_service.py`) |
| `KAGGLE_VLLM_KEY` | eval harness only: the API key of the Kaggle vLLM server |

### API

| Route | Does |
|---|---|
| `POST /repos/add` | register and index a repo (`repo_url`, optional `subdir`) |
| `GET /repos/` | list registered repos |
| `DELETE /delete/{repo_id}` | remove a repo's index and registry entry (the clone stays on disk) |
| `POST /chat/` | ask a question: `{"query", "chat_id", "repo_ids"}` (no `repo_ids`: all indexed repos) |
| `GET/POST /chats/`, `GET/DELETE /chats/{chat_id}` | chat history |

## Evaluation harness

`rie_eval/` measures retrieval and answer quality against a golden question set built from the code itself:

1. **Repo graph:** an AST walk gives every function, class, method and doc section a file and line span, plus the
   call, import and inheritance links between them.
2. **Sampling:** a seeded, stratified sample across folders and kinds, including **two-hop** items that need two
   pieces of code (a function and what it calls, a class and its base).
3. **Question generation:** an LLM writes each question and its key facts. Code checks grounding and leaks; separate
   LLMs check the question is answerable and that two-hop items really need both pieces.
4. **Retrieval evaluation:** the backend's own retrieval is scored by line overlap with the gold code: hit@k, MRR,
   all-gold-code recall, and what reached the LLM's context.
5. **Full-pipeline evaluation:** the backend's own generation step answers; an LLM judge from a different model
   family labels key facts and claims, and completeness, correctness and faithfulness are computed from those labels,
   along with whether retrieval or generation caused each wrong answer.

The LLM steps can run on Groq, Gemini, or a 32B model on a free Kaggle GPU (`rie_eval kaggle up`). Results are
published as a static site from `eval_site/`.

→ **[rie_eval/README.md](rie_eval/README.md)** has the full guide and commands.
→ **[rie_eval/RESULTS.md](rie_eval/RESULTS.md)** logs each run's numbers.

## Repository layout

```
backend/app/         FastAPI app: routes, LangGraph graph and nodes, services (chunking, embedding, retrieval, LLMs)
backend/data/        runtime data: repo registry, clones, vector store, chat DBs (gitignored, except repos_manager.py)
frontend/            React + Vite + Tailwind chat UI
rie_eval/            evaluation harness (graph, sample, questions, llm, evaluate, render)
eval_site/           static results site (deployed to GitHub Pages)
tests/               pytest suite for the backend's path safety and the eval harness
```

## Tests

```bash
uv run pytest            # 213 tests; two symlink tests skip on Windows without admin rights
```

## Security notes

- **Indexing:** subfolders are normalised and must stay inside the clone. Clones go to per-repo folders named by repo
  id, with symlinks checked out as plain files. Linked or out-of-repo files are never indexed.
- **Not yet hardened for a public deployment:** there is no authentication or rate limiting on the API. Repo text
  reaches LLM prompts unfiltered.
