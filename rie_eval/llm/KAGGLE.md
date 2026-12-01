# Running the eval's LLM on a Kaggle GPU

`rie_eval kaggle` serves **Qwen2.5-32B-Instruct-AWQ** with vLLM 0.7.3 on a
private Kaggle notebook with **GPU T4 x2** (tensor parallel over both T4s),
behind a Cloudflare quick tunnel. The `kaggle` LLM provider uses it. Kaggle is a
good fit for the generator, which uses the most tokens, while a different model
family judges:

```bash
uv run python -m rie_eval kaggle up
uv run python -m rie_eval questions <sample.json> --repo <checkout> --generator kaggle --judge groq
uv run python -m rie_eval kaggle down
```

## How it works

```mermaid
flowchart LR
    setup["kaggle setup"] --> sec[("private dataset<br/>rie-vllm-secrets<br/>(vLLM key only)")]
    setup --> build["CPU notebook<br/>rie-vllm-…-build<br/>(no GPU quota)"]
    build --> tar[("output: rie-env.tar<br/>Python 3.12 + vLLM<br/>+ cloudflared")]
    up["kaggle up"] -->|push, T4 x2| nb["GPU notebook<br/>rie-vllm-server"]
    sec --> nb
    tar --> nb
    hf[(Hugging Face<br/>Qwen2.5-32B AWQ)] --> nb
    nb --> smoke{{"smoke test:<br/>output usable?"}}
    smoke -->|yes| tunnel[Cloudflare tunnel]
    tunnel -->|RIE_ENDPOINT line in live log| up
    up --> ep[(kaggle_endpoint.json)]
    ep --> client["kaggle provider<br/>(streamed requests)"]
    client --> tunnel
    down["kaggle down"] -->|POST /rie/stop + key| tunnel
```

- **No Kaggle credential goes into a notebook.** Kaggle Secrets don't reach
  notebook versions pushed through the API, so the vLLM API key lives in a
  private dataset that holds only that key.
- **Build cache.** Kaggle's image runs Python 3.13, which is too new for
  vLLM 0.7.3. A CPU-only build notebook therefore makes a Python 3.12
  environment with uv. It resolves every dependency as of 2025-03-01
  (`--exclude-newer`), because vLLM 0.7.3 breaks with today's `transformers`.
  It then saves the environment as one tar in its output. The server notebook
  unpacks it in about 40 s. The cache's name records vLLM version, Python and
  date, so a changed recipe always rebuilds.
- **Model.** The AWQ model is downloaded from Hugging Face in each session
  (about 80 s on Kaggle). The GPTQ-Int4 build on Kaggle Models outputs only "!!!!" on T4s,
  a known vLLM bug on pre-Ampere GPUs. `--kaggle-model` can attach a Kaggle
  Models path instead.
- **Smoke test.** Right after vLLM starts, the notebook sends itself one
  request. If the output is unusable, the session stops at once.
- **Ending the session, to save quota.** It ends after 30 min with no requests
  (`--idle-minutes`), after 8 h (`--max-hours`), on `kaggle down`, or if vLLM
  or the tunnel dies. Finishing the script ends the session.
- **Waiting.** `up` waits for as long as the session sits in Kaggle's GPU queue
  (up to 8 h). The 75-minute start timeout only counts once it's running. A
  session that leaves the queue with nobody attached would idle away about
  35 min of quota before stopping. If `up` was interrupted anyway,
  `kaggle attach` re-attaches to the last pushed session.

## One-time setup

1. **Phone-verify your Kaggle account.** Notebooks need it for GPU and internet
   access.
2. **Log the local CLI in** with `uv run kaggle auth login`. Alternatively,
   save an API token to `~/.kaggle/access_token`.
3. **Run `uv run python -m rie_eval kaggle setup`.** It:
   - adds a random `KAGGLE_VLLM_KEY` to `.env` (not printed);
   - uploads the private secrets dataset;
   - runs the CPU build notebook, about 3 min, once per recipe.

## Commands

| Command | What it does |
|---|---|
| `kaggle setup` | vLLM key, secrets dataset, build cache |
| `kaggle up [--model M] [--kaggle-model PATH] [--idle-minutes N] [--max-hours H]` | Pushes the GPU notebook, waits through the queue, saves the endpoint |
| `kaggle attach` | Re-attaches to the last pushed session without pushing again |
| `kaggle status` | Shows the server and build notebooks, the secrets dataset and the saved endpoint |
| `kaggle down` | Stops the session now |
| `kaggle log [--build] [--tail N]` | Shows the notebook's log |
| `llm ping kaggle` | Checks the endpoint answers |

## Measured (2026-11-29/30, Qwen2.5-32B-Instruct-AWQ, T4 x2)

- **Ready about 5 min after the session starts:** unpack 40 s, model download
  80 s, vLLM start with CUDA graphs about 2 min.
- **About 10–11 tokens/s for generation.** A 2.7k-token prompt with a
  170-token JSON answer takes about 22 s. JSON mode works (outlines backend).
- **Question generation, full fastapi sample** (checker Groq `qwen3.8-27b`,
  judge Groq `gpt-oss-120b`): 97 of 100 accepted, a 75% acceptance rate, in
  91 min. Single-hop items pass far more often than two-hop ones.
- **Answering 97 questions through the backend:** median 38 s and p90 70 s per
  answer (slowest 99 s, which streaming keeps under the tunnel's limit). About
  1 h 15 min of GPU time for all 97.
- **Queue:** the T4 x2 queue was minutes in the morning and evening (IST), and
  hours around midnight.

## If something fails

- **Read the log:** `kaggle log` shows it. When vLLM dies, the notebook prints
  vLLM's log and a one-line `vLLM error: ...`.
- **Kaggle API errors:** SSL EOF and empty responses happen at times. Retry,
  but check `kaggle status` first, so you don't push a second session.
- **The status call sometimes reports `error` for a run that's still going.**
  A finished state only counts when it's read twice in a row, and only once
  the new run has been seen.
- **The status call can stay stale for a whole session.** Once, it reported
  `queued` and then the previous run's `complete` while the new session was
  serving, so `up` gave up and the session idled until its idle limit. If `up`
  reports the session ended but `kaggle status` or the notebook page shows it
  running, follow the live log, which doesn't depend on the status call:
  `uv run kaggle kernels logs -f <you>/rie-vllm-server`. Copy the URL from the
  `RIE_ENDPOINT` line into `KAGGLE_BASE_URL` in `.env`. A planned fix makes `up`
  follow the log instead of the status.
- **The tunnel can drop briefly** (an `APIConnectionError` mid-run). Check with
  `llm ping kaggle`; if it answers, rerun the same command, and finished calls
  come from the cache.
