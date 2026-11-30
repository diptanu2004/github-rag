"""rie_eval command line.

    uv run python -m rie_eval graph build backend/data/repos/fastapi --subdir fastapi --name fastapi
    uv run python -m rie_eval graph stats eval_artifacts/graphs/fastapi.json
    uv run python -m rie_eval graph render eval_artifacts/graphs/fastapi.json --view modules --collapse 2
    uv run python -m rie_eval graph render eval_artifacts/graphs/fastapi.json --view neighborhood --node APIRouter --format mermaid
    uv run python -m rie_eval sample eval_artifacts/graphs/fastapi.json -n 100 --seed 7 --render
    uv run python -m rie_eval llm ping groq
    uv run python -m rie_eval kaggle setup | up | status | down | log
    uv run python -m rie_eval eval retrieval eval_artifacts/golden/fastapi-n100-s7.jsonl
    uv run python -m rie_eval eval full eval_artifacts/golden/fastapi-n100-s7.jsonl --answerer kaggle --judge groq
    uv run python -m rie_eval questions eval_artifacts/samples/fastapi-n100-s7.json \
        --repo backend/data/repos/fastapi --generator groq --judge gemini [--dry-run] [--limit 5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .paths import (GOLDEN_DIR, GRAPHS_DIR, KAGGLE_DIR, KAGGLE_ENDPOINT, LLM_CACHE, PROJECT_ROOT, RENDERS_DIR,
                    RUNS_DIR, SAMPLES_DIR, SITE_DATA_DIR)

EXT = {"svg": ".svg", "mermaid": ".mmd"}


def _print_stats(meta):
    s = meta.get("stats", {})
    print(f"repo:    {meta.get('name')}  subdir={meta.get('subdir') or '-'}  commit={(meta.get('commit') or 'unknown')[:12]}"
          + ("  (dirty working tree)" if meta.get("dirty") else ""))
    print(f"files:   {s.get('files')}")
    print(f"nodes:   {s.get('nodes')}")
    print(f"edges:   {s.get('edges')}")
    print(f"calls:   total={s.get('calls_total', 0)} builtin={s.get('calls_builtin', 0)} "
          f"external={s.get('calls_external', 0)} resolved={s.get('calls_resolved', 0)} "
          f"unresolved={s.get('calls_unresolved', 0)} rate={s.get('call_resolution_rate')}")
    if s.get("skipped"):
        print(f"skipped: {len(s['skipped'])} file(s), e.g. {s['skipped'][0]}")


def cmd_build(args):
    from .graph import build_graph

    graph = build_graph(args.repo, subdir=args.subdir, name=args.name, include_docs=not args.no_docs)
    out = Path(args.out) if args.out else GRAPHS_DIR / f"{graph.meta['name']}.json"
    graph.save(out)
    _print_stats(graph.meta)
    print(f"wrote    {out}")
    return 0


def cmd_stats(args):
    from .graph import RepoGraph

    _print_stats(RepoGraph.load(args.graph).meta)
    return 0


def cmd_render(args):
    from .graph import RepoGraph
    from .render import build_view, render_mermaid, render_svg

    graph = RepoGraph.load(args.graph)
    opts = {"max_nodes": args.max_nodes}
    if args.view in ("modules", "classes"):
        opts["prefix"] = args.prefix
        opts["include_tests"] = args.include_tests
    if args.view == "modules":
        opts["collapse"] = args.collapse
    if args.view == "neighborhood":
        if not args.node:
            print("--node is required for the neighborhood view", file=sys.stderr)
            return 2
        opts.update(node=args.node, depth=args.depth)
    try:
        view = build_view(graph, args.view, **opts)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 2

    formats = ["svg", "mermaid"] if args.format == "both" else [args.format]
    for fmt in formats:
        text = render_svg(view) if fmt == "svg" else render_mermaid(view, theme=args.theme)
        if args.out == "-":
            sys.stdout.write(text)
            continue
        if args.out:
            out = Path(args.out)
            if len(formats) > 1:
                out = out.with_suffix(EXT[fmt])
        else:
            suffix = ""
            if args.view == "neighborhood":
                suffix = "-" + "".join(c if c.isalnum() or c in "._-" else "_" for c in args.node)
            elif args.view == "modules" and args.collapse:
                suffix = f"-c{args.collapse}"
            if args.prefix:
                suffix += "-" + "".join(c if c.isalnum() or c in "._-" else "_" for c in args.prefix)
            out = RENDERS_DIR / f"{graph.meta.get('name', 'repo')}-{args.view}{suffix}{EXT[fmt]}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}  ({len(view.nodes)} nodes, {len(view.edges)} edges)")
    for note in view.notes:
        print(f"note: {note}")
    return 0


def _pct(x):
    return "-" if x is None else f"{x:.0%}"


def _print_sample(sample, out):
    m, cov = sample.meta, sample.coverage
    print(f"sample:   {m['graph']}  n={sample.config['n']} seed={sample.config['seed']}  "
          f"commit={(m.get('commit') or 'unknown')[:12]}")
    for pool, p in sample.pools.items():
        rej = ", ".join(f"{k} {v}" for k, v in sorted(p["rejected"].items(), key=lambda kv: -kv[1])) or "-"
        print(f"  {pool:<10} {p['picked']:>3}/{p['quota']:<3} from {p['eligible']:>5} eligible   rejected: {rej}")
    s, f, n = cov["strata"], cov["files"], cov["nodes"]
    print(f"coverage: strata {s['covered']}/{s['eligible']}, "
          + ", ".join(f"{k} areas {a['covered']}/{a['eligible']}" for k, a in cov["areas"].items() if a["eligible"])
          + f", files {f['touched']}/{f['eligible']} ({_pct(f['rate'])}), "
          f"nodes picked {_pct(n['rate'])}, within one hop {_pct(n['graph_rate'])}, "
          f"top file {_pct(f['top_share'])} ({f['top']})")
    print(f"backups:  {len(sample.backups)}")
    for note in sample.notes:
        print(f"note: {note}")
    print(f"wrote    {out}")


def cmd_sample(args):
    from .graph import RepoGraph
    from .sample import SampleConfig, sample_graph

    graph = RepoGraph.load(args.graph)
    try:
        cfg = SampleConfig(
            n=args.n, seed=args.seed, doc_share=args.doc_share, hop_share=args.hop_share,
            include=args.include, exclude=args.exclude, doc_include=args.doc_include,
            max_per_file=args.max_per_file, overdraw=args.overdraw, area_depth=args.area_depth,
        )
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    sample = sample_graph(graph, cfg)
    name = graph.meta.get("name", "repo")
    out = Path(args.out) if args.out else SAMPLES_DIR / f"{name}-n{cfg.n}-s{cfg.seed}.json"
    sample.save(out)
    _print_sample(sample, out)
    if args.render:
        from .render import build_view, render_svg

        picked = [n for it in sample.items for n in it["nodes"]]
        view = build_view(graph, "modules", highlight=picked, max_nodes=args.max_nodes)
        view.title = f"{name}: modules containing sampled items (n={cfg.n}, seed={cfg.seed})"
        cov = sample.coverage
        view.notes.append(f"highlighted: a sampled item's code is in that module; "
                          f"{cov['nodes']['picked']} nodes picked, {_pct(cov['nodes']['graph_rate'])} of eligible "
                          f"nodes within one hop of a pick")
        svg = RENDERS_DIR / f"{name}-coverage-n{cfg.n}-s{cfg.seed}.svg"
        svg.parent.mkdir(parents=True, exist_ok=True)
        svg.write_text(render_svg(view), encoding="utf-8")
        print(f"wrote    {svg}")
    return 0


def _load_env():
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    os.environ.setdefault("RIE_KAGGLE_ENDPOINT_FILE", str(KAGGLE_ENDPOINT))


def cmd_llm_ping(args):
    import time

    from .llm import ChatClient, ConfigError, LLMError

    _load_env()
    try:
        client = ChatClient(args.spec)
        started = time.monotonic()
        reply = client.complete([{"role": "user", "content": 'Reply with the JSON object {"ok": true} and nothing else.'}],
                                json_mode=True, max_tokens=256)
    except (ConfigError, LLMError) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"{client.label}: {time.monotonic() - started:.1f}s, finish={reply.finish}, usage={reply.usage}")
    print(f"reply: {reply.text.strip()[:200]}")
    return 0


def _write_prompts(path, prompt_list):
    parts = []
    for item, msgs in prompt_list:
        parts.append(f"## {item['id']}  {item['stratum']}  {item['label']}\n")
        if msgs is None:
            parts.append("(stale span: would be replaced)\n")
        else:
            parts.append("\n\n".join(f"### {m['role']}\n\n```\n{m['content']}\n```" for m in msgs) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def cmd_questions(args):
    from .graph import RepoGraph
    from .llm import ConfigError, ReplyCache, get_client
    from .questions import Checkout, GenConfig, QuestionRun, RunRefused, summarize
    from .sample import Sample

    _load_env()
    sample_path = Path(args.sample)
    sample = Sample.load(sample_path)
    graph = RepoGraph.load(args.graph or GRAPHS_DIR / f"{sample.meta['graph']}.json")
    try:
        cfg = GenConfig(generator=args.generator, judge=args.judge, checker=args.checker,
                        llm_checks=not args.no_llm_checks, limit=args.limit)
        checkout = Checkout(args.repo)
    except (ValueError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else GOLDEN_DIR
    stem = sample_path.stem + (f"-limit{args.limit}" if args.limit else "")

    if args.dry_run:
        run = QuestionRun(sample, graph, checkout, cfg, log=lambda *_: None)
        try:
            warnings = run.preflight()
        except RunRefused as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        est, prompt_list = run.estimate()
        out = out_dir / f"{stem}.prompts.md"
        _write_prompts(out, prompt_list)
        for w in warnings:
            print(f"warning: {w}")
        roles = {"generator": cfg.generator, "checker": cfg.checker, "judge": cfg.judge}
        print(f"dry run: {len(prompt_list)} item(s), no LLM called. Rough cost before retries and replacements:")
        for role, calls in est["calls"].items():
            print(f"  {role:<9} {roles[role]:<28} {calls:>4} calls  ~{est['tokens'][role]:>8,} tokens")
        print(f"prompts: {out}")
        return 0

    cache = ReplyCache(LLM_CACHE)
    try:
        gen = get_client(cfg.generator, cache)
        checker = get_client(cfg.checker, cache) if cfg.llm_checks else None
        judge = get_client(cfg.judge, cache) if cfg.llm_checks else None
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    embed = None
    if not args.no_dedup:
        from .questions.dedup import default_embedder

        embed = default_embedder()
    run = QuestionRun(sample, graph, checkout, cfg, gen, checker, judge, embed=embed)
    try:
        result = run.run()
    except RunRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    report = summarize(result, sample, cfg, {"generator": gen, "checker": checker, "judge": judge})
    out_dir.mkdir(parents=True, exist_ok=True)
    # An interrupted run never overwrites a finished golden set.
    if report["status"] != "complete":
        stem += ".partial"
    golden_path = out_dir / f"{stem}.jsonl"
    golden_path.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in result.golden), encoding="utf-8")
    (out_dir / f"{stem}.report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    sample.save(out_dir / f"{stem}.sample.json")
    c = report["counts"]
    print(f"{report['status']}: {c['accepted']}/{c['target']} accepted, {c['rejected']} rejected "
          f"(accept rate {c['accept_rate']:.0%}) in {report['seconds']}s")
    if report["rejections"]:
        print("rejections: " + ", ".join(f"{k} {v}" for k, v in report["rejections"].items()))
    for label, u in report["usage"].items():
        print(f"  {label:<36} calls {u.get('calls', 0):>4}  cached {u.get('cached', 0):>4}  "
              f"tokens in {u.get('prompt_tokens', 0):>8,} out {u.get('completion_tokens', 0):>7,}")
    print(f"wrote {golden_path}")
    if report["status"] != "complete":
        print(f"stopped early: {report['error']}\nrerun the same command to continue; finished calls are cached")
        return 1
    return 0


def cmd_kaggle(args):
    from .llm.kaggle import control as kc
    from .llm.providers import ConfigError, saved_endpoint

    _load_env()
    if args.action == "setup" and kc.ensure_vllm_key(PROJECT_ROOT / ".env"):
        print("added KAGGLE_VLLM_KEY to .env (the vLLM API key; not printed)")
        _load_env()
    try:
        user = kc.whoami()
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    kernel = f"{user}/{kc.KERNEL_SLUG}"
    key = os.environ.get("KAGGLE_VLLM_KEY", "").strip()
    server = kc.ServerConfig(model=args.model, kaggle_model=args.kaggle_model or None,
                             vllm_version=args.vllm_version, idle_minutes=args.idle_minutes, max_hours=args.max_hours)

    try:
        if args.action == "setup":
            print(f"Kaggle user: {user}")
            if not key:
                print("KAGGLE_VLLM_KEY is empty in .env", file=sys.stderr)
                return 2
            changed = kc.ensure_secrets(user, key, KAGGLE_DIR / "secrets")
            print(f"private dataset {user}/{kc.SECRETS_SLUG} " + ("uploaded" if changed else "is up to date"))
            kc.ensure_build(user, server, KAGGLE_DIR / "build")
            print(f"build cache {user}/{server.build_kernel_slug} is ready")
            print("setup done; start the server with `rie_eval kaggle up`")
            return 0

        if args.action == "up":
            if not key:
                print("KAGGLE_VLLM_KEY is not set; run `rie_eval kaggle setup` first", file=sys.stderr)
                return 2
            kc.ensure_secrets(user, key, KAGGLE_DIR / "secrets")
            kc.ensure_build(user, server, KAGGLE_DIR / "build")
            session = kc.new_session()
            kc.build_kernel(KAGGLE_DIR / "kernel", user, server, session)
            print(f"session {session}: {server.model} ({server.kaggle_model}) on vLLM {server.vllm_version}, "
                  f"GPU T4 x2")
            kc.push(KAGGLE_DIR / "kernel")
            print(f"pushed {kernel}  (watch: https://www.kaggle.com/code/{kernel})")
            info = kc.wait_endpoint(user, session)
            kc.save_endpoint(info, KAGGLE_ENDPOINT)
            print(f"ready after {info.get('ready_after_s', '?')}s: {info['url']}  model {info['model']}")
            print(f"saved to {KAGGLE_ENDPOINT}; `--generator kaggle` now uses it. It stops after "
                  f"{server.idle_minutes} min idle or {server.max_hours} h; `rie_eval kaggle down` stops it now.")
            if not info.get("stop_endpoint", True):
                print("note: vLLM started without the stop endpoint, so `down` won't work this session")
            return 0
    except kc.KaggleError as e:
        print(e, file=sys.stderr)
        return 1

    if args.action == "attach":
        session = kc.pushed_session(KAGGLE_DIR / "kernel")
        if not session:
            print("no pushed session found; use `rie_eval kaggle up`", file=sys.stderr)
            return 2
        print(f"attaching to session {session} (no new push)")
        try:
            info = kc.wait_endpoint(user, session)
        except kc.KaggleError as e:
            print(e, file=sys.stderr)
            return 1
        kc.save_endpoint(info, KAGGLE_ENDPOINT)
        print(f"ready after {info.get('ready_after_s', '?')}s: {info['url']}  model {info['model']}")
        return 0

    if args.action == "status":
        for slug in (kc.KERNEL_SLUG, server.build_kernel_slug):
            status, message = kc.kernel_status(user, slug)
            print(f"{user}/{slug}: {status}" + (f" ({message})" if message else ""))
        print(f"{user}/{kc.SECRETS_SLUG}: {kc.dataset_status(user, kc.SECRETS_SLUG) or 'missing'}")
        ep = saved_endpoint(str(KAGGLE_ENDPOINT))
        if ep:
            print(f"saved endpoint: {ep.get('url')}  model {ep.get('model')}  session {ep.get('session')}")
        return 0

    if args.action == "down":
        ep = saved_endpoint(str(KAGGLE_ENDPOINT))
        if not ep.get("url"):
            print("no saved endpoint to stop", file=sys.stderr)
            return 2
        ok, detail = kc.request_stop(ep, key)
        print(f"session {ep.get('session')}: {detail}")
        return 0 if ok else 1

    if args.action == "log":
        slug = server.build_kernel_slug if args.build else kc.KERNEL_SLUG
        r = kc.kaggle("kernels", "logs", f"{user}/{slug}", check=False)
        lines = kc.log_lines(r.stdout + r.stderr)
        print("\n".join(lines[-args.tail:]))
        return 0 if r.returncode == 0 else 1
    return 2


def _eval_setup(args):
    """Golden set, backend repo, and the safety checks shared by the eval stages.
    -> (items, repo, commit, repo_id, entry, index_check); raises EvalRefused/BackendError."""
    from .evaluate import backend, retrieval_mode as rm
    from .graph import RepoGraph
    from .questions.source import Checkout

    items = rm.load_golden(Path(args.golden))
    repo, commit = items[0]["repo"], items[0]["commit"]
    repo_id = args.repo_id
    if not repo_id:
        graph_file = GRAPHS_DIR / f"{repo}.json"
        subdir = RepoGraph.load(graph_file).meta.get("subdir", "") if graph_file.exists() else ""
        repo_id = backend.find_repo_id(repo, subdir)
    entry = backend.repo_entry(repo_id)
    head, _ = Checkout(entry["local_path"]).head()
    if head != commit and not args.allow_commit_mismatch:
        raise rm.EvalRefused(f"the indexed checkout is at {str(head)[:12]} but the golden set is pinned to "
                             f"{commit[:12]}; reindex at that commit or pass --allow-commit-mismatch")
    print(f"golden: {len(items)} questions, {repo} @ {commit[:12]}; backend repo {repo_id}")
    checked, matched, bad = backend.index_freshness(repo_id, entry["local_path"])
    print(f"index spot check: {matched}/{checked} chunks match the checkout" + (f" (e.g. {bad[:3]})" if bad else ""))
    if checked and matched / checked < 0.95 and not args.allow_stale_index:
        raise rm.EvalRefused("the index doesn't match the checkout; reindex, or pass --allow-stale-index")
    return items, repo, commit, repo_id, entry, {"checked": checked, "matched": matched, "examples": bad}


def _write_run(out, rows, report, markdown):
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "report.md").write_text(markdown, encoding="utf-8")


def _now():
    import datetime

    return datetime.datetime.now().isoformat(timespec="seconds")


def cmd_eval_retrieval(args):
    from .evaluate import backend, retrieval_mode as rm

    _load_env()
    golden_path = Path(args.golden)
    try:
        items, repo, commit, repo_id, entry, index_check = _eval_setup(args)
        print("loading the backend retriever (embedding model)...")
        retriever = backend.BackendRetriever(repo_id, rewrite=args.rewrite)
    except (rm.EvalRefused, backend.BackendError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2

    rows, seconds = rm.run(items, retriever)
    meta = {"stage": "retrieval", "golden": str(golden_path), "repo": repo, "commit": commit, "repo_id": repo_id,
            "rewrite": args.rewrite, "index_check": index_check, "seconds": seconds,
            "router": "skipped (query_type=mixed)", "created_at": _now()}
    report = rm.build_report(rows, meta)
    label = args.label or (golden_path.stem + "-retrieval" + ("-rewrite" if args.rewrite else ""))
    out = Path(args.out_dir) if args.out_dir else RUNS_DIR / label
    _write_run(out, rows, report, rm.render_markdown(report))

    o = report["overall"]
    print(f"done in {seconds}s")
    for m in ("hit@1", "hit@5", "hit@20", "rr", "full@5", "ctx_hit", "ctx_full", "fact_coverage"):
        if m in o:
            ci = o[m].get("ci")
            print(f"  {('MRR@20' if m == 'rr' else m):<14} {o[m]['mean']:.3f}"
                  + (f"  95% CI {ci[0]:.2f}-{ci[1]:.2f}" if ci else "") + f"   weighted {o[m]['weighted']:.3f}")
    print(f"misses (no gold span in top 20): {len(report['misses'])}")
    print(f"wrote {out / 'report.md'}")
    return 0


def cmd_eval_full(args):
    from .evaluate import backend, full_mode as fm, retrieval_mode as rm
    from .evaluate.answering import BackendAnswerer
    from .llm import ConfigError, ReplyCache, get_client
    from .questions.pipeline import spread
    from .questions.source import Checkout

    _load_env()
    golden_path = Path(args.golden)
    try:
        items, repo, commit, repo_id, entry, index_check = _eval_setup(args)
        items = spread(items, args.limit)
        print("loading the backend retriever (embedding model)...")
        retriever = backend.BackendRetriever(repo_id)
    except (rm.EvalRefused, backend.BackendError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2

    if args.dry_run:
        ctx = []
        for it in items:
            _, _, info = retriever.retrieve(it["question"])
            ctx.append(info.get("context_tokens") or 0)
        # context_tokens are the backend's estimate (chars / 3); real tokens run ~25% fewer.
        per_answer = [c * 0.75 + 700 for c in ctx]
        per_judge = [c * 0.75 + 2200 for c in ctx]
        print(f"dry run: {len(items)} questions, no LLM called. Median context ~{int(statistics_median(ctx) * 0.75)} tokens.")
        print(f"  answerer {args.answerer:<28} {len(items)} calls  ~{int(sum(per_answer)):>8,} tokens in")
        print(f"  judge    {args.judge:<28} {len(items)} calls  ~{int(sum(per_judge)):>8,} tokens in")
        return 0

    cache = ReplyCache(LLM_CACHE)
    try:
        answer_client = get_client(args.answerer, cache)
        judge_client = get_client(args.judge, cache) if args.phase == "all" else None
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    if judge_client is not None and judge_client.spec == answer_client.spec:
        print(f"warning: judge and answerer are the same model ({args.judge}); it may grade its own answers kindly")
    answerer = BackendAnswerer(retriever, answer_client, max_tokens=args.answer_max_tokens)
    checkout = Checkout(entry["local_path"])
    rows, status, error, seconds = fm.run(items, answerer, judge_client, checkout, phase=args.phase,
                                         judge_max_tokens=args.judge_max_tokens)
    meta = {"stage": "full", "phase": args.phase, "status": status, "error": error, "golden": str(golden_path),
            "repo": repo, "commit": commit, "repo_id": repo_id, "index_check": index_check,
            "answerer": answer_client.label, "judge": judge_client.label if judge_client else None,
            "seconds": seconds, "router": "skipped (query_type=mixed)", "created_at": _now(),
            "usage": {c.label: dict(c.stats) for c in {id(c): c for c in (answer_client, judge_client) if c}.values()}}
    report = fm.build_report(rows, meta)
    label = args.label or (golden_path.stem + "-full" + (f"-limit{args.limit}" if args.limit else ""))
    if status != "complete" or args.phase != "all":
        label += ".partial" if status != "complete" else ".answers"
    out = Path(args.out_dir) if args.out_dir else RUNS_DIR / label
    _write_run(out, rows, report, fm.render_markdown(report))

    print(f"{status}: {len(rows)}/{len(items)} answered, {report['judged']} judged in {seconds}s")
    o = report["overall"]
    for m in ("answer_ok", "completeness", "correct", "faithfulness", "relevance", "refusal", "ctx_full"):
        if m in o:
            ci = o[m].get("ci")
            print(f"  {m:<14} {o[m]['mean']:.3f}" + (f"  95% CI {ci[0]:.2f}-{ci[1]:.2f}" if ci else ""))
    if report["judged"]:
        print(f"  attribution: {report['attribution']}")
    for label_, u in meta["usage"].items():
        print(f"  {label_:<36} calls {u.get('calls', 0):>4}  cached {u.get('cached', 0):>4}  "
              f"tokens in {u.get('prompt_tokens', 0):>8,} out {u.get('completion_tokens', 0):>7,}")
    print(f"wrote {out / 'report.md'}")
    if status != "complete":
        print(f"stopped early: {error}\nrerun the same command to continue; finished calls are cached")
        return 1
    return 0


def statistics_median(values):
    import statistics

    return statistics.median(values) if values else 0


def cmd_export(args):
    from .evaluate import backend
    from .graph import RepoGraph
    from .questions.source import Checkout
    from .site_export import export

    golden = Path(args.golden)
    stem = golden.stem
    retrieval_dir = Path(args.retrieval) if args.retrieval else RUNS_DIR / f"{stem}-retrieval"
    full_dir = Path(args.full) if args.full else RUNS_DIR / f"{stem}-full"
    for d in (retrieval_dir, full_dir):
        if not (d / "results.jsonl").exists():
            print(f"missing run: {d} (run `rie_eval eval retrieval|full` first)", file=sys.stderr)
            return 2
    first = json.loads(golden.read_text(encoding="utf-8").splitlines()[0])
    graph = RepoGraph.load(args.graph or GRAPHS_DIR / f"{first['repo']}.json")
    try:
        repo_id = args.repo_id or backend.find_repo_id(first["repo"], graph.meta.get("subdir", ""))
        checkout = Checkout(args.repo or backend.repo_entry(repo_id)["local_path"])
    except backend.BackendError as e:
        print(e, file=sys.stderr)
        return 2
    head, _ = checkout.head()
    if head and head != first["commit"]:
        print(f"refused: checkout is at {head[:12]}, the golden set at {first['commit'][:12]}", file=sys.stderr)
        return 2
    sample_path = golden.with_suffix(".sample.json")
    sample = json.loads(sample_path.read_text(encoding="utf-8")) if sample_path.exists() else None
    out = Path(args.out) if args.out else SITE_DATA_DIR
    sizes = export(golden, retrieval_dir, full_dir, graph, checkout.lines, out, sample=sample,
                   redact_roots=[checkout.root])
    for name, size in sizes.items():
        print(f"  {name + '.json':<16} {size / 1024:8.1f} KB")
    print(f"wrote {out}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="rie_eval")
    sub = p.add_subparsers(dest="area", required=True)
    graph = sub.add_parser("graph", help="repo graph").add_subparsers(dest="cmd", required=True)

    b = graph.add_parser("build", help="build a repo graph from a checkout")
    b.add_argument("repo", help="path to the repo checkout")
    b.add_argument("--subdir", default="", help="only scan this folder (paths stay relative to the repo)")
    b.add_argument("--name", help="graph name (default: folder name)")
    b.add_argument("--no-docs", action="store_true", help="skip markdown sections")
    b.add_argument("--out", help=f"output JSON (default: {GRAPHS_DIR}/<name>.json)")
    b.set_defaults(func=cmd_build)

    s = graph.add_parser("stats", help="print a graph's stats")
    s.add_argument("graph")
    s.set_defaults(func=cmd_stats)

    r = graph.add_parser("render", help="render a view as SVG or Mermaid")
    r.add_argument("graph")
    r.add_argument("--view", choices=["modules", "classes", "neighborhood"], default="modules")
    r.add_argument("--format", choices=["svg", "mermaid", "both"], default="svg")
    r.add_argument("--prefix", default="", help="modules/classes: only under this dotted prefix")
    r.add_argument("--collapse", type=int, help="modules: merge into the first N name components")
    r.add_argument("--include-tests", action="store_true")
    r.add_argument("--node", help="neighborhood: node id, qualname or unique suffix")
    r.add_argument("--depth", type=int, default=1)
    r.add_argument("--max-nodes", type=int, default=80)
    r.add_argument("--theme", choices=["light", "dark"], default="light", help="mermaid colours")
    r.add_argument("--out", help=f"output file, or - for stdout (default: {RENDERS_DIR}/...)")
    r.set_defaults(func=cmd_render)

    sm = sub.add_parser("sample", help="pick the nodes and edges questions will be about")
    sm.add_argument("graph", help="graph JSON from `graph build`")
    sm.add_argument("-n", type=int, required=True, help="number of items")
    sm.add_argument("--seed", type=int, default=0)
    sm.add_argument("--doc-share", type=float, default=0.25, help="share of items from docs (default 0.25)")
    sm.add_argument("--hop-share", type=float, default=0.3, help="share of code/doc items that are two-hop")
    sm.add_argument("--include", action="append", default=[], help="path glob to keep (repeatable)")
    sm.add_argument("--exclude", action="append", default=[], help="path glob to drop (repeatable)")
    sm.add_argument("--doc-include", action="append", default=[], help="doc path glob, e.g. 'docs/en/*'")
    sm.add_argument("--max-per-file", type=int, help="items anchored in one file (default max(2, 5%% of n))")
    sm.add_argument("--overdraw", type=float, default=1.5, help="picks per slot; the extra are backups")
    sm.add_argument("--area-depth", type=int, help="folder depth of an area (default: automatic)")
    sm.add_argument("--render", action="store_true", help="also write a coverage SVG")
    sm.add_argument("--max-nodes", type=int, default=80, help="--render: module cap")
    sm.add_argument("--out", help=f"output JSON (default: {SAMPLES_DIR}/<name>-n<N>-s<seed>.json)")
    sm.set_defaults(func=cmd_sample)

    llm = sub.add_parser("llm", help="LLM providers").add_subparsers(dest="cmd", required=True)
    pg = llm.add_parser("ping", help="send one tiny request to check a provider works")
    pg.add_argument("spec", help="groq | gemini | kaggle, optionally :model")
    pg.set_defaults(func=cmd_llm_ping)

    kg = sub.add_parser("kaggle", help="vLLM server on a Kaggle GPU T4 x2 session")
    kg.add_argument("action", choices=["setup", "up", "attach", "status", "down", "log"])
    kg.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct-AWQ", help="Hugging Face model (served name)")
    kg.add_argument("--kaggle-model", help="attach this Kaggle Models path instead of downloading")
    kg.add_argument("--vllm-version", default="0.7.3")
    kg.add_argument("--idle-minutes", type=int, default=30, help="stop after this long without requests")
    kg.add_argument("--max-hours", type=float, default=8.0, help="stop after this long regardless")
    kg.add_argument("--tail", type=int, default=80, help="log: lines to show")
    kg.add_argument("--build", action="store_true", help="log: show the build notebook's log")
    kg.set_defaults(func=cmd_kaggle)

    ev = sub.add_parser("eval", help="evaluate the pipeline against a golden set").add_subparsers(
        dest="stage", required=True)
    er = ev.add_parser("retrieval", help="retrieval only: hit@k, MRR, full-evidence recall, context coverage")
    er.add_argument("golden", help="golden .jsonl from `questions`")
    er.add_argument("--repo-id", help="backend repo id (default: the registered repo matching the golden set)")
    er.add_argument("--rewrite", action="store_true", help="run the backend's query rewrite first (uses its LLM)")
    er.add_argument("--label", help="run folder name (default: <golden>-retrieval)")
    er.add_argument("--out-dir", help=f"output folder (default: {RUNS_DIR}/<label>)")
    er.add_argument("--allow-commit-mismatch", action="store_true")
    er.add_argument("--allow-stale-index", action="store_true")
    er.set_defaults(func=cmd_eval_retrieval)

    ef = ev.add_parser("full", help="full pipeline: backend retrieval + generation, then an LLM judge")
    ef.add_argument("golden", help="golden .jsonl from `questions`")
    ef.add_argument("--answerer", default="kaggle", help="provider[:model] answering through the backend (default kaggle)")
    ef.add_argument("--judge", default="groq", help="provider[:model] grading the answers (default groq)")
    ef.add_argument("--phase", choices=["answer", "all"], default="all",
                    help="answer: answers only (free the GPU early); all: answer (cached) + judge")
    ef.add_argument("--limit", type=int, help="only N questions, spread across strata")
    ef.add_argument("--dry-run", action="store_true", help="retrieve only and estimate tokens; call no LLM")
    ef.add_argument("--answer-max-tokens", type=int, default=1536)
    ef.add_argument("--judge-max-tokens", type=int, default=2048)
    ef.add_argument("--repo-id")
    ef.add_argument("--label")
    ef.add_argument("--out-dir")
    ef.add_argument("--allow-commit-mismatch", action="store_true")
    ef.add_argument("--allow-stale-index", action="store_true")
    ef.set_defaults(func=cmd_eval_full)

    ex = sub.add_parser("export", help="export one evaluation as the showcase site's data bundle")
    ex.add_argument("golden", help="golden .jsonl")
    ex.add_argument("--retrieval", help="retrieval run folder (default: eval_artifacts/runs/<golden>-retrieval)")
    ex.add_argument("--full", help="full-pipeline run folder (default: eval_artifacts/runs/<golden>-full)")
    ex.add_argument("--graph", help="graph JSON (default: eval_artifacts/graphs/<repo>.json)")
    ex.add_argument("--repo", help="repo checkout for the gold code (default: from the backend registry)")
    ex.add_argument("--repo-id")
    ex.add_argument("--out", help=f"output folder (default: {SITE_DATA_DIR})")
    ex.set_defaults(func=cmd_export)

    q = sub.add_parser("questions", help="generate the golden question set from a sample")
    q.add_argument("sample", help="sample manifest from `sample`")
    q.add_argument("--repo", required=True, help="the repo checkout the graph was built from")
    q.add_argument("--graph", help="graph JSON (default: eval_artifacts/graphs/<name>.json)")
    q.add_argument("--generator", default="groq", help="provider[:model] writing questions (default groq)")
    q.add_argument("--judge", default="gemini", help="provider[:model] grading answers (default gemini)")
    q.add_argument("--checker", help="provider[:model] answering from the excerpts (default: the judge's)")
    q.add_argument("--no-llm-checks", action="store_true", help="deterministic checks only")
    q.add_argument("--no-dedup", action="store_true", help="skip the near-duplicate check (no embedding model)")
    q.add_argument("--limit", type=int, help="only the first N items (smoke runs)")
    q.add_argument("--dry-run", action="store_true", help="write the prompts and a token estimate; call no LLM")
    q.add_argument("--out-dir", help=f"output folder (default: {GOLDEN_DIR})")
    q.set_defaults(func=cmd_questions)

    args = p.parse_args(argv)
    return args.func(args)
