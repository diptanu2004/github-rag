# Question generation

Turns a **sample manifest** into a **golden question set**: questions about the
repository, each with key facts and the exact file/line spans that answer it.
The golden set is what the RAG pipeline is scored against.

## The rule this design follows

**Code decides what is true; the LLM only phrases it.**

- The gold evidence for every question is a graph node's file and line span,
  taken from the AST walk (`rie_eval/graph`). The LLM never picks it.
- The LLM writes the question and key facts. Everything it writes is then
  checked, first by code and then by two other LLM roles, before it is accepted.

## Where it sits

```mermaid
flowchart LR
    checkout[(Repo checkout<br/>at a pinned commit)] --> gbuild[graph build<br/>AST walk]
    gbuild --> sampler[sample<br/>which nodes and edges]
    sampler --> qgen[questions<br/>this package]
    checkout --> qgen
    qgen --> golden[(golden .jsonl)]
    golden --> retrieval[retrieval mode<br/>hit@k, MRR]
    golden --> full[full-pipeline mode<br/>LLM-judged answers]
```

The sampler (`rie_eval/sample`) has already chosen *what* each question is about:
- **Single-hop:** one function, method, class or doc section.
- **Two-hop:** a call, an inheritance link, a package re-export, or a doc
  section that mentions a symbol. Its answer needs two spans.

The sampler also keeps ranked backups for each stratum (folder × kind).

## Architecture

```mermaid
flowchart TD
    start([sample.json + graph.json + checkout]) --> pre{{"Preflight: sample, graph and<br/>checkout at the same commit?"}}
    pre -- no --> refused([Refused, exit 2])
    pre -- yes --> queue["Work queue<br/>sample items, or --limit N<br/>round-robin across strata"]
    queue --> stale{{"Span text still matches<br/>the hash from graph build?"}}
    stale -- no --> reject
    stale -- yes --> excerpt[Build excerpts<br/>numbered lines; long spans windowed<br/>around call sites / mentions]
    excerpt --> gen[GENERATOR LLM<br/>question + 2-4 key facts as JSON]
    gen --> det{{"Deterministic checks<br/>format, grounded, two-hop, leak, ambiguous"}}
    det -- fail, first try --> gen
    det -- fail again --> reject
    det -- pass --> check[CHECKER LLM<br/>A: answer from all excerpts<br/>B: answer from excerpt 1 only, two-hop items]
    check --> judge[JUDGE LLM<br/>which key facts A and B contain;<br/>rate the question]
    judge --> rules{{"Accept rules"}}
    rules -- fail --> reject[Reject<br/>Sample.replace: next backup<br/>from the same stratum]
    reject -- backup found --> queue
    rules -- pass --> accepted[(Accepted)]
    accepted --> dedup{{"Near-duplicate questions?<br/>MiniLM cosine &ge; 0.9"}}
    dedup -- yes: drop the later one --> reject
    dedup -- no --> out([golden.jsonl<br/>report.json<br/>sample.json after replacements])
```

### One item, step by step

| Step | Who | What happens |
|---|---|---|
| 1. Stale check | code | Each evidence span is re-read from the checkout and hashed. If it no longer matches the hash recorded at graph build, the item is dropped (`stale`). |
| 2. Excerpts | code | Spans are rendered with line numbers inside `<excerpt>` tags. A span over 150 lines is shown as its head plus windows around the lines that matter (the call site, the mention line). Each excerpt records which lines it showed. |
| 3. Generate | generator LLM | Gets a kind-specific task plus the excerpts. Returns `{question, difficulty, key_facts: [{fact, excerpt, lines}]}`. If the checks in step 4 fail, it gets one retry that includes the rejection reason. |
| 4. Deterministic checks | code | See the table below. These run before the other LLM roles, so a bad question costs no extra calls. |
| 5. Answer | checker LLM | Answers the question from all gold excerpts (answer A). For two-hop items, it also answers from excerpt 1 alone (answer B). |
| 6. Judge | judge LLM | For each answer, marks which key facts it contains. Also rates the question: yes/no, answerable from names alone, clear, single answer. |
| 7. Decide | code | Applies the accept rules. A rejected item is replaced by the next backup in its stratum. |

### Checks

| Check | Kind | Rejects when |
|---|---|---|
| format | code | No question, missing `?`, over 45 words, starts like a yes/no question, or not 2–4 well-formed key facts. |
| grounded | code | A fact cites lines its excerpt did not show, or cites 30 or more lines. Also when a fact quotes a code name that appears nowhere in the excerpt and is not one of the item's own names. |
| two-hop | code | A two-hop item lacks a key fact from each excerpt. |
| leak | code | A two-hop question names the second hop (the callee, the base class, the defining module, or the mentioned symbol). Also when a *behavioural* question names its own symbol. |
| ambiguous | code | A code name in the question matches several symbols (e.g. a bare `__init__`). |
| answerable | judge | Answer A covers fewer than all key facts. With 3–4 facts, one may be missing. |
| really two-hop | judge | Answer B, from excerpt 1 only, still covers every fact from excerpt 2. |
| quality | judge | The judge flags the question as yes/no, answerable from names alone, unclear, or several questions in one. |
| duplicate | embeddings | Two accepted questions have cosine similarity ≥ 0.9. The later one is dropped. |

**Name matching.** The leak and ambiguity checks count a symbol as "named" in
three cases: it appears in backticks, it appears as a call (`run(`), or the name
is distinctive (has an underscore or capitals). So a method called `run` does not
flag the English word "run".

**Question styles.** Single-hop code questions are split 50/50 (by a hash of the
item id):
- **named:** the question may name the symbol.
- **behavioural:** the question describes what the code does without naming it,
  which is harder for retrieval.

Results can then be reported per style.

## LLM roles and providers

There are three roles. Each can use any of three providers through one
OpenAI-compatible client (`rie_eval/llm`):

| Provider | Needs (in `.env`) | Default model |
|---|---|---|
| `groq` | `GROQ_API_KEY` | `GROQ_MODEL`, else `openai/gpt-oss-120b` |
| `gemini` | `GOOGLE_API_KEY` | `gemini-2.5-flash` |
| `kaggle` | `KAGGLE_VLLM_KEY`; the URL comes from `rie_eval kaggle up` (or `KAGGLE_BASE_URL`) | `KAGGLE_MODEL`, else the served model. See [`../llm/KAGGLE.md`](../llm/KAGGLE.md). |

- **Choosing a model:** a role is set with `provider[:model]`, e.g.
  `--judge groq:qwen/qwen3.8-27b`. The checker defaults to the judge's model.
- **Use different model families:** pick a judge from a different family than
  the generator. If they're the same model, the run prints a warning, because a
  model tends to grade its own questions kindly.
- **What the client does:**
  - paces requests (Groq 25 rpm, Gemini 8 rpm), and lets the SDK retry 429s and
    server errors;
  - asks for JSON mode, and falls back to plain text once if the server rejects
    it;
  - caches every reply in `eval_artifacts/llm_cache.sqlite`.
- **Prompt injection:** repository text can contain instructions aimed at the
  model. Every prompt tells the model to treat excerpts as data, and the
  deterministic checks catch output that ignores the excerpts anyway.

## Output

All output goes to `eval_artifacts/golden/` (gitignored), one file each per sample:

- `<sample>.jsonl`: the golden set, one record per line:

```json
{
  "id": "i48b472882e", "repo": "fastapi", "commit": "f336ff8...",
  "type": "calls", "pool": "code_2hop", "hops": 2,
  "stratum": "code_2hop:fastapi/_compat|calls", "area": "fastapi/_compat", "weight": 16.0,
  "question": "What does `field_annotation_is_scalar_sequence` verify after calling the sequence helper, and how does that helper decide whether a given annotation is considered a sequence?",
  "template_question": "What does `field_annotation_is_scalar_sequence` do, including the code it calls at line 128?",
  "style": "two_hop", "difficulty": "medium",
  "key_facts": [{"fact": "...", "path": "fastapi/_compat/shared.py", "start_line": 128, "end_line": 130}],
  "gold_evidence": [{"path": "fastapi/_compat/shared.py", "start_line": 113, "end_line": 131, "node": "function:..."}],
  "generator": "groq:openai/gpt-oss-120b", "checker": "...", "judge": "...",
  "checks": {"deterministic": "passed", "answerable": "2/2", "first_excerpt_only": "1/2"}
}
```

  - `gold_evidence` is what retrieval is scored against: a hit is a retrieved
    chunk from the same file whose lines overlap a gold span.
  - `weight` is the stratum size divided by the accepted items in that stratum,
    so the report can give repo-weighted metrics.

- `<sample>.report.json`: the run summary:
  - status and models used
  - counts and accept rate
  - rejections by reason and by stratum
  - token usage per model
  - every rejected item with its reason
- `<sample>.sample.json`: the sample after replacements, including which items
  were dropped and why.
- With `--limit N`, file names get a `-limitN` suffix.
- An interrupted run writes `.partial` files instead, so it never overwrites a
  finished set.

## Usage

```bash
# Check a provider works
uv run python -m rie_eval llm ping groq

# See every prompt and a token estimate, without calling any LLM
uv run python -m rie_eval questions eval_artifacts/samples/fastapi-n100-s7.json \
    --repo backend/data/repos/fastapi --dry-run

# Smoke run: 12 items spread across strata
uv run python -m rie_eval questions eval_artifacts/samples/fastapi-n100-s7.json \
    --repo backend/data/repos/fastapi --generator groq --judge groq:qwen/qwen3.8-27b --limit 12

# Cheap mode: deterministic checks only, no checker/judge calls
uv run python -m rie_eval questions <sample.json> --repo <checkout> --no-llm-checks
```

**Exit codes:**
- `0`: the run completed.
- `1`: the run stopped early (quota used up, tunnel down). Rerun the same command
  to continue; finished calls come from the cache.
- `2`: the run was refused (commit mismatch, missing key, bad config).

## Errors

| Error | Effect |
|---|---|
| Sample, graph and checkout disagree on the commit | Refused before any LLM call. |
| Span text changed since the graph was built | That item is dropped (`stale`) and replaced. |
| Bad key, quota used up, tunnel down, model not found | The run stops. Accepted items are written to `.partial` files and the cache keeps every finished call. |
| One request rejected (e.g. prompt too long) | That item is dropped (`llm`) and replaced. |
| A stratum runs out of backups | The run continues with fewer items; the report shows the shortfall. |

## Settings (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `generator`, `judge`, `checker` | `groq`, `gemini`, the judge's model | LLM per role |
| `llm_checks` | `True` | `False` runs the deterministic checks only |
| `gen_attempts` | 2 | First try plus one retry with the rejection reason |
| `max_span_lines` | 150 | Longer spans are shown as windows |
| `named_share` | 0.5 | Share of single-hop code questions that may name their symbol |
| `gen_temperature` | 0.3 | Checker and judge use 0 |
| `gen_max_tokens` / `check_max_tokens` / `judge_max_tokens` | 2048 / 1024 / 1024 | Reasoning models spend part of this on thinking |
| `dedup_threshold` | 0.9 | Cosine similarity for near-duplicates |
| `limit` | none | Only N items, round-robin across pools and strata |

## Modules

| File | Role |
|---|---|
| `pipeline.py` | `QuestionRun`: preflight, per-item processing, replacement and dedup loop, dry-run estimate, report summary |
| `source.py` | `Checkout`: safe file reads inside the checkout, span hash checks, excerpt windowing and rendering |
| `prompts.py` | System prompts for the three roles, kind-specific tasks, template questions |
| `checks.py` | JSON parsing, deterministic checks, `NameIndex` for ambiguity, judge verdict rules |
| `dedup.py` | Near-duplicate detection with the backend's embedding model |
| `config.py` | `GenConfig` |
| `../llm/` | Providers, client (pacing, JSON-mode fallback, error classes), reply cache |

Tests:
- `tests/test_eval_questions.py`: the pipeline, with scripted fake LLMs and a
  real git checkout.
- `tests/test_eval_llm.py`: the client, against a mock HTTP transport.

## Known limits

- **Two-hop items are accepted less often.** In the full fastapi run, single-hop
  items were accepted far more often than two-hop ones. Re-exports yield worst,
  and their key facts tend to include trivia ("made importable from …").
- **Key facts can be broader than the question.** Some answers covered what was
  asked but missed a neighbouring branch the generator listed as a key fact, which
  counts against completeness. Trimming key facts to the question's scope is a
  planned improvement.
- **Free tiers run out quickly.** A full N=100 run is roughly 100 generator calls
  plus about 220 checker and judge calls. A free Gemini key ran out after about 22
  calls, and Groq allows 200k tokens a day per account. Use `--dry-run` to see the
  estimate. The Kaggle server (`KAGGLE.md`) has no token limit, only GPU time.
- **The judge is an LLM.** Its verdicts should be calibrated against
  hand-labelled answers before its scores are trusted.
- **The generator and the answerer were the same model family** in the first
  full run (Qwen2.5-32B), which may favour the answerer.
- **Doc spans are matched by file only** until the indexer stores line numbers
  for doc chunks (planned backend change).
