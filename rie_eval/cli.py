"""rie_eval command line.

    uv run python -m rie_eval graph build backend/data/repos/fastapi --subdir fastapi --name fastapi
    uv run python -m rie_eval graph stats eval_artifacts/graphs/fastapi.json
    uv run python -m rie_eval graph render eval_artifacts/graphs/fastapi.json --view modules --collapse 2
    uv run python -m rie_eval graph render eval_artifacts/graphs/fastapi.json --view neighborhood --node APIRouter --format mermaid
    uv run python -m rie_eval sample eval_artifacts/graphs/fastapi.json -n 100 --seed 7 --render
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .paths import GRAPHS_DIR, RENDERS_DIR, SAMPLES_DIR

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

    args = p.parse_args(argv)
    return args.func(args)
