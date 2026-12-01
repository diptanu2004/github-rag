# rie_eval: evaluation harness

Measures how well the RAG pipeline retrieves and answers, against a golden question set built from the repository
itself. **Results:** [live site](https://diptanu2004.github.io/github-rag/) · [RESULTS.md](RESULTS.md).

**Principle:** code decides what is true. Every gold answer is a file and line range from an AST walk. LLMs only
phrase questions and label answers, and every metric is computed in code from those labels.

```mermaid
flowchart LR
    repo[(repo checkout<br/>pinned commit)] --> gbuild[graph build<br/>AST walk]
    gbuild --> sample[sample<br/>stratified, seeded]
    sample --> questions[questions<br/>generate + check]
    questions --> golden[(golden set)]
    golden --> retrieval[eval retrieval<br/>hit@k, MRR, coverage]
    golden --> full[eval full<br/>answers + LLM judge]
    retrieval --> export[export]
    full --> export --> site[eval_site<br/>GitHub Pages]
```

## Stages

| Stage | Command | Code | Output |
|---|---|---|---|
| Repo graph | `graph build` | `graph/` | `eval_artifacts/graphs/<repo>.json` |
| Rendering (optional) | `graph render` | `render/` | SVG / Mermaid |
| Sampling | `sample` | `sample/` | `eval_artifacts/samples/<repo>-n<N>-s<seed>.json` |
| Question generation | `questions` | `questions/` | `eval_artifacts/golden/<sample>.jsonl` + report |
| Retrieval evaluation | `eval retrieval` | `evaluate/retrieval_mode.py` | `eval_artifacts/runs/<golden>-retrieval/` |
| Full-pipeline evaluation | `eval full` | `evaluate/full_mode.py` | `eval_artifacts/runs/<golden>-full/` |
| Site data | `export` | `site_export.py` | `eval_site/public/data/` |

Everything under `eval_artifacts/` is gitignored. Only `export` produces something meant for publishing.

1. **Repo graph.** Python `ast` produces:
   - **Nodes:** modules, classes, functions and methods, plus markdown sections. Each has a repo-relative path, a line
     span and a hash of its text.
   - **Edges:** `contains`, `imports`, `inherits`, `calls` and `mentions`, resolved statically only. Calls that can't be
     resolved are counted, never guessed. For fastapi, 58% of in-repo calls resolve.
2. **Sampling** is deterministic for a given seed.
   - Groups are folder × kind, with quotas proportional to the square root of group size.
   - Penalties for picking from the same file or a graph neighbour spread the picks out.
   - Caps limit how often a node or file can appear.
   - Ranked backups replace rejected items, and each item carries a weight for repo-weighted scores.
   - Single-hop items are a function, method, class or doc section. Two-hop items are a call, a base class, a
     re-export or a doc mention.
3. **Question generation.** See [questions/README.md](questions/README.md).
   - The generator LLM writes a question and 2–4 key facts that cite lines.
   - Deterministic checks: format, grounding, two-hop coverage, name leaks, ambiguity.
   - A checker LLM answers from the gold code. For two-hop items it also answers from the first excerpt alone, which
     has to fail.
   - A judge LLM checks the facts and the question's quality.
   - Rejected items are replaced from the same group, and near-duplicates are removed.
4. **Retrieval evaluation** runs the backend's own `retrieval_node` and `merge_node`. A hit is a retrieved chunk from
   the gold file whose lines overlap a gold span. Matching on lines rather than chunk IDs keeps runs comparable when
   chunking changes.
5. **Full-pipeline evaluation** runs the backend's own `generation_node` with the answering model swapped in. One judge
   call per answer labels the key facts and claims.

**Safety checks:**
- Runs refuse a golden set pinned to a different commit than the indexed checkout.
- The index is spot-checked against the checkout.
- Gold spans are hash-checked before any LLM sees them.
- `export` redacts machine-local paths and refuses to write a bundle that still contains one.

## End to end

```bash
R="uv run python -m rie_eval"

$R graph build backend/data/repos/fastapi --subdir fastapi --name fastapi
$R sample eval_artifacts/graphs/fastapi.json -n 100 --seed 7 --overdraw 3 --render
$R questions eval_artifacts/samples/fastapi-n100-s7.json --repo backend/data/repos/fastapi \
    --generator kaggle --checker groq:qwen/qwen3.8-27b --judge groq      # --dry-run first to see the cost
$R eval retrieval eval_artifacts/golden/fastapi-n100-s7.jsonl
$R eval full eval_artifacts/golden/fastapi-n100-s7.jsonl --answerer kaggle --phase answer
$R kaggle down                                                          # free the GPU before judging
$R eval full eval_artifacts/golden/fastapi-n100-s7.jsonl --answerer kaggle --judge groq
$R export eval_artifacts/golden/fastapi-n100-s7.jsonl                  # then commit eval_site/public/data
```

The repo must already be indexed by the backend (`POST /repos/add`), at the commit the graph was built from.

## LLM providers

Every LLM step takes `provider[:model]`: `groq`, `gemini` or `kaggle`.

| Provider | Needs | Default model |
|---|---|---|
| `groq` | `GROQ_API_KEY` | `openai/gpt-oss-120b` (`GROQ_MODEL`) |
| `gemini` | `GOOGLE_API_KEY` | `gemini-2.5-flash` |
| `kaggle` | `KAGGLE_VLLM_KEY` and `rie_eval kaggle up` | `Qwen/Qwen2.5-32B-Instruct-AWQ` on a Kaggle T4 x2 |

- **The client:**
  - paces requests (including Groq's 8k tokens-per-minute limit per model);
  - uses JSON mode, with a fallback if the server rejects it;
  - streams requests through the Kaggle tunnel.
- **Caching:** every reply is cached in `eval_artifacts/llm_cache.sqlite`, so a stopped run resumes where it stopped
  and rescoring a finished run is free.
- **Model families:** pick a judge from a different family than the generator or answerer; the run warns when they
  match.
- **Groq quotas are per account.** A run that hits the daily limit stops cleanly; rerun the same command after the
  reset, or with a key from another account.

The Kaggle server has its own commands, `kaggle setup | up | attach | status | down | log`. The setup, the caching and
the known issues are in [llm/KAGGLE.md](llm/KAGGLE.md).

## Metrics

**Retrieval** (top 20 chunks, and the context after merging). Every metric comes raw and repo-weighted, with
bootstrap 95% intervals, broken down by hops, type, style, folder and the filename filter.

| Metric | Meaning |
|---|---|
| hit@k | Some gold code is among the top k (k = 1, 3, 5, 10, 20) |
| MRR@20 | 1 / rank of the first hit, averaged |
| file recall@k | Share of gold files among the top k |
| full@k | **Every** gold span is in the top k: the two-hop test |
| any / all gold code in context | What reached the answering LLM |
| key-fact coverage | The key facts' exact lines reached the context |

**Answers** (judge labels in, scores computed in code)

| Metric | Meaning |
|---|---|
| completeness | Key facts stated (1), partly stated (½), or missing / contradicted (0), averaged |
| correct | No key fact contradicted, and no claim refuted by the gold code |
| claim accuracy | Claims the gold code confirms, out of those it confirms or refutes |
| faithfulness | Claims the context supports |
| relevance, refusal | The judge's rating; whether the answer declined |
| answer OK | Completeness ≥ 0.75 and correct |
| citations | Answer cites a file; cited files were in context; cites a gold file |
| attribution | For each wrong answer: did retrieval miss gold code, or was it there and generation fell short? |

## Code map

```
graph/       model.py (nodes, edges, JSON), python_ast.py, docs.py (markdown sections), build.py (resolver)
render/      views.py, layout.py, svg.py, mermaid.py
sample/      candidates, filters, strata, allocate, select, manifest
questions/   prompts, checks, source (checkout + excerpts), dedup, pipeline        (README.md)
llm/         providers, client, cache, kaggle/ (control, notebook, build_notebook) (KAGGLE.md)
evaluate/    metrics, backend (retriever adapter), retrieval_mode, answering, judging, full_mode
site_export.py, cli.py, paths.py
```

Tests: `tests/test_eval_*.py` (`uv run pytest`). LLMs are faked, and the Kaggle CLI and HTTP are mocked.
