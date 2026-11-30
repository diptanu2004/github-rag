# RIE eval harness: results site

A static site that shows one evaluation of the RAG pipeline. It has four views:
- **Results:** headline metrics, one-hop vs two-hop, where wrong answers come from, and breakdowns.
- **Questions:** each question with its gold code, key facts, what retrieval returned, the answer and the judge's verdict.
- **Repo graph:** an interactive module and definition graph, coloured by how each module's questions were answered.
- **How it works:** the harness explained.

It needs no backend. Everything comes from a data bundle in `public/data/`.

## Build the data bundle

From the repo root, after a retrieval run and a full-pipeline run:

```bash
uv run python -m rie_eval eval retrieval eval_artifacts/golden/fastapi-n100-s7.jsonl
uv run python -m rie_eval eval full eval_artifacts/golden/fastapi-n100-s7.jsonl --answerer kaggle --judge groq
uv run python -m rie_eval export eval_artifacts/golden/fastapi-n100-s7.jsonl
```

`export` writes `meta.json`, `reports.json`, `questions.json` and `graph.json`, about 850 KB in total. It includes the gold
code lines, so the site doesn't need the repo. It refuses to run if the checkout isn't at the golden set's commit.

## Develop and build

```bash
cd eval_site
npm install
npm run dev       # http://localhost:5173
npm run build     # static files in dist/
```

`vite.config.js` sets `base: './'`, so `dist/` can be served from any path, including GitHub Pages and other static hosts.
Routing uses URL hashes (`#/questions/<id>`), so deep links work without server rewrites.
