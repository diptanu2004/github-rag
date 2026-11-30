"""rie_eval sampler: candidates, allocation, caps, coverage, backups."""
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from rie_eval.cli import main
from rie_eval.graph import Node, RepoGraph, build_graph
from rie_eval.graph.model import span_hash
from rie_eval.sample import Sample, SampleConfig, sample_graph
from rie_eval.sample.allocate import divide, split_pools
from rie_eval.sample.candidates import build_candidates
from test_eval_graph_build import write_repo

AREAS = ("api", "core", "db", "auth")


def synthetic_graph(areas=AREAS, files=3, funcs=6, docs_per_area=6):
    """4 areas x 3 files x 6 functions, cross-area calls, docs that mention code."""
    g = RepoGraph({"name": "syn", "commit": "c0ffee", "dirty": False})
    for a in areas:
        for f in range(files):
            mod, path = f"proj.{a}.m{f}", f"proj/{a}/m{f}.py"
            g.add_node(Node(f"module:{mod}", "module", f"m{f}", path, 1, 20 * funcs, {}))
            for k in range(funcs):
                nid = f"function:{mod}.f{k}"
                g.add_node(Node(nid, "function", f"f{k}", path, 1 + 20 * k, 12 + 20 * k, {"span_sha": "s"}))
                g.add_edge(f"module:{mod}", nid, "contains")
    for i, a in enumerate(areas):
        b = areas[(i + 1) % len(areas)]
        for f in range(files):
            for k in range(1, funcs):
                g.add_edge(f"function:proj.{a}.m{f}.f{k}", f"function:proj.{b}.m{f}.f0", "calls", line=5 + 20 * k)
        for d in range(docs_per_area):
            doc = g.add_node(Node(f"doc:docs/{a}/guide.md#s{d}", "doc", f"S{d}", f"docs/{a}/guide.md",
                                  1 + 30 * d, 25 + 30 * d, {"level": 2 if d % 2 else 3, "chars": 900,
                                                            "span_sha": "d"}))
            g.add_edge(doc.id, f"function:proj.{a}.m{d % files}.f{d % funcs}", "mentions", line=3 + 30 * d)
    return g


@pytest.fixture
def syn():
    return synthetic_graph()


def caps_hold(sample):
    uses = Counter(n for it in sample.items for n in it["nodes"])
    anchors = Counter(it["evidence"][0]["path"] for it in sample.items)
    cap = lambda f: sample.file_caps.get(f, sample.config["file_cap"])
    return max(uses.values()) <= sample.config["max_per_node"] and all(k <= cap(f) for f, k in anchors.items())


# -- allocation ---------------------------------------------------------------
def test_divide_is_sqrt_proportional_capped_and_covers_everyone():
    rng = random.Random(0)
    alloc = divide({"big": 400, "mid": 100, "tiny": 1}, 12, rng)
    assert sum(alloc.values()) == 12
    assert alloc["tiny"] == 1                       # capped at its size, but present
    assert alloc["big"] > alloc["mid"] > alloc["tiny"]
    assert alloc["big"] < 12 * 400 / 501            # less than a plain proportional share


def test_divide_with_fewer_slots_than_groups_picks_distinct_groups():
    alloc = divide({k: 5 for k in "abcdef"}, 3, random.Random(1))
    assert sorted(alloc.values()) == [0, 0, 0, 1, 1, 1]


def test_divide_never_exceeds_capacity():
    alloc = divide({"a": 2, "b": 3}, 50, random.Random(0))
    assert alloc == {"a": 2, "b": 3}


def test_split_pools_shares_and_spill():
    cfg = SampleConfig(n=40, doc_share=0.25, hop_share=0.3)
    q, notes = split_pools(cfg, {p: 1000 for p in ("code", "code_2hop", "doc", "doc_2hop")})
    assert q == {"doc": 7, "doc_2hop": 3, "code": 21, "code_2hop": 9} and not notes
    q, notes = split_pools(cfg, {"code": 1000, "code_2hop": 1000, "doc": 0, "doc_2hop": 0})
    assert q["doc"] == q["doc_2hop"] == 0 and q["code"] + q["code_2hop"] == 40
    assert any("moved to code" in n for n in notes)


# -- whole sampler --------------------------------------------------------------
def test_same_seed_same_sample_different_seed_differs(syn):
    a = sample_graph(syn, SampleConfig(n=30, seed=3))
    b = sample_graph(syn, SampleConfig(n=30, seed=3))
    c = sample_graph(syn, SampleConfig(n=30, seed=4))
    ids = lambda s: [it["id"] for it in s.items]
    assert ids(a) == ids(b) and [x["id"] for x in a.backups] == [x["id"] for x in b.backups]
    assert ids(a) != ids(c)


def test_item_ids_are_stable_across_seeds(syn):
    a = {it["candidate"]: it["id"] for it in sample_graph(syn, SampleConfig(n=30, seed=3)).items}
    b = {it["candidate"]: it["id"] for it in sample_graph(syn, SampleConfig(n=30, seed=9)).items}
    assert all(a[k] == b[k] for k in a.keys() & b.keys())


def test_quotas_fill_n_and_cover_every_stratum(syn):
    s = sample_graph(syn, SampleConfig(n=60, seed=1))
    assert len(s.items) == 60
    assert {p: v["picked"] for p, v in s.pools.items()} == {"code": 31, "code_2hop": 14, "doc": 10, "doc_2hop": 5}
    cov = s.coverage
    assert cov["strata"]["covered"] == cov["strata"]["eligible"] == 20
    assert cov["areas"]["code"]["missing"] == [] and cov["areas"]["doc"]["missing"] == []
    assert {it["hops"] for it in s.items} == {1, 2}


def test_small_quota_still_covers_every_area(syn):
    """7 doc slots, 8 doc strata (4 areas x 2 heading depths): every area still gets one."""
    s = sample_graph(syn, SampleConfig(n=40, seed=1))
    assert s.pools["doc"]["picked"] == 7
    assert len({it["area"] for it in s.items if it["pool"] == "doc"}) == 4


def test_areas_go_one_level_below_a_shared_top_folder(syn):
    s = sample_graph(syn, SampleConfig(n=20, seed=0))
    assert {it["area"] for it in s.items if it["pool"] == "code"} <= {f"proj/{a}" for a in AREAS}
    assert s.meta["area_depth"] == {"code": 2, "doc": 2}


def test_caps_hold(syn):
    s = sample_graph(syn, SampleConfig(n=60, seed=2, max_per_node=1, max_per_file=3))
    assert caps_hold(s)
    assert len({n for it in s.items for n in it["nodes"]}) == sum(len(it["nodes"]) for it in s.items)


def test_file_dominating_a_pool_gets_its_fair_share():
    """One README holding every doc section: a flat cap of 2 would starve docs."""
    g = synthetic_graph(docs_per_area=0)
    for d in range(30):
        g.add_node(Node(f"doc:README.md#s{d}", "doc", f"S{d}", "README.md", 1 + 10 * d, 9 + 10 * d,
                        {"level": 2, "chars": 500, "span_sha": "r"}))
    s = sample_graph(g, SampleConfig(n=40, seed=0, hop_share=0))
    assert s.pools["doc"]["picked"] == 10 and s.file_caps["README.md"] == 10
    assert caps_hold(s)


def test_slots_a_pool_cannot_fill_move_to_other_pools(syn):
    s = sample_graph(syn, SampleConfig(n=40, seed=1, max_per_node=1, max_per_file=2))
    assert len(s.items) == 40 and caps_hold(s)


def test_spread_beats_no_penalty(syn):
    """The same-file and neighbour penalties spread picks across files."""
    def mean_files(**kw):
        runs = [sample_graph(syn, SampleConfig(n=12, seed=seed, doc_share=0, hop_share=0, max_per_file=12, **kw))
                for seed in range(20)]
        return sum(len({it["evidence"][0]["path"] for it in s.items}) for s in runs) / len(runs)

    spread, flat = mean_files(), mean_files(same_file_penalty=1, neighbour_penalty=1)
    assert spread > flat + 1.5


def test_weights_are_inverse_sampling_rates(syn):
    s = sample_graph(syn, SampleConfig(n=40, seed=1))
    eligible = {st["key"]: st["eligible"] for st in s.strata}
    per = Counter(it["stratum"] for it in s.items)
    for it in s.items:
        assert it["weight"] == pytest.approx(eligible[it["stratum"]] / per[it["stratum"]], abs=1e-3)


def test_backups_come_from_the_same_stratum_and_replace_keeps_caps(syn, tmp_path):
    s = sample_graph(syn, SampleConfig(n=30, seed=1))
    assert s.backups and all(b["status"] == "backup" for b in s.backups)
    primary_strata = {it["stratum"] for it in s.items}
    assert {b["stratum"] for b in s.backups} <= primary_strata
    victim = next(it for it in s.items if any(b["stratum"] == it["stratum"] for b in s.backups))
    new = s.replace(victim["id"], "leaked the answer")
    assert new is not None and new["stratum"] == victim["stratum"] and new["replaces"] == victim["id"]
    assert len(s.items) == 30 and caps_hold(s)
    assert s.dropped[-1]["reason"] == "leaked the answer"
    assert s.coverage["stale"]
    s.refresh_coverage(syn)
    assert "stale" not in s.coverage
    # Survives a save/load round trip.
    loaded = Sample.load(s.save(tmp_path / "s.json"))
    assert loaded.to_dict() == json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))


def test_replace_reports_an_exhausted_stratum(syn):
    s = sample_graph(syn, SampleConfig(n=30, seed=1, overdraw=1))
    assert not s.backups
    victim = s.items[0]
    assert s.replace(victim["id"], "bad") is None
    assert any(victim["id"] in n for n in s.notes)


def test_missing_docs_move_to_code():
    g = synthetic_graph(docs_per_area=0)
    s = sample_graph(g, SampleConfig(n=20, seed=0))
    assert len(s.items) == 20 and all(it["pool"].startswith("code") for it in s.items)
    assert any("moved to code" in n for n in s.notes)


def test_unpinned_graph_is_flagged():
    g = synthetic_graph()
    g.meta["dirty"] = True
    assert "not pinned" in sample_graph(g, SampleConfig(n=10)).notes[0]


def test_doc_include_glob(syn):
    s = sample_graph(syn, SampleConfig(n=30, seed=0, doc_include=["docs/api/*"]))
    assert {it["area"] for it in s.items if it["pool"].startswith("doc")} == {"docs/api"}
    assert s.pools["doc"]["rejected"]["outside doc include"] == 18


@pytest.mark.parametrize("bad", [{"n": 0}, {"n": 5, "doc_share": 1.5}, {"n": 5, "overdraw": 0.5}])
def test_config_validation(bad):
    with pytest.raises(ValueError):
        SampleConfig(**bad)


# -- on a real graph (the fixture repo) -----------------------------------------
@pytest.fixture
def repo_graph(tmp_path):
    root = write_repo(tmp_path / "proj")
    return root, build_graph(root)


LOOSE = dict(min_loc=1, min_doc_chars=1)


def test_candidates_from_a_real_graph(repo_graph):
    _, g = repo_graph
    cands, rejected, _ = build_candidates(g, SampleConfig(n=10, **LOOSE))
    by_id = {c.id: c for c in cands}
    run_prepare = by_id["calls:method:pkg.core.Engine.run->method:pkg.base.Base.prepare"]
    assert run_prepare.focus_lines == [23] and run_prepare.pool == "code_2hop"
    assert "inherits:class:pkg.core.Engine->class:pkg.base.Base" in by_id
    rx = by_id["reexport:module:pkg.Engine->class:pkg.core.Engine"]
    assert rx.evidence[0]["path"] == "pkg/__init__.py" and rx.evidence[0]["start_line"] == 1
    assert rx.area == "pkg"  # the definition's area, not every package's __init__
    assert any(c.pool == "doc_2hop" for c in cands)
    assert rejected["code"]["test"] >= 1 and rejected["code"]["trivial"] >= 1
    # Self-construction inside its own class would overlap; never a two-hop item.
    assert all(c.evidence[0] != c.evidence[1] for c in cands if c.pool.endswith("2hop"))


def test_evidence_hashes_match_the_checkout(repo_graph):
    root, g = repo_graph
    s = sample_graph(g, SampleConfig(n=12, seed=0, **LOOSE))
    for it in s.items + s.backups:
        for e in it["evidence"]:
            lines = (root / e["path"]).read_text(encoding="utf-8").splitlines()
            assert e["sha"] == span_hash(lines, e["start_line"], e["end_line"]), e


def test_cli_sample_writes_manifest_and_svg(repo_graph, tmp_path, capsys):
    _, g = repo_graph
    gpath = g.save(tmp_path / "g.json")
    out = tmp_path / "s.json"
    assert main(["sample", str(gpath), "-n", "6", "--seed", "1", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["config"]["n"] == 6 and data["meta"]["graph"] == "proj"
    assert "coverage:" in capsys.readouterr().out
    assert main(["sample", str(gpath), "-n", "0"]) == 2
