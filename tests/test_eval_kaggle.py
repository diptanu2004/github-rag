"""rie_eval Kaggle server: notebook helpers, notebook/metadata building, the
secrets dataset, the build cache, endpoint handoff and stopping (the Kaggle CLI
and HTTP are faked), and kaggle-provider streaming."""
import importlib.util
import json
import subprocess

import httpx
import pytest

from rie_eval.llm import ChatClient, ConfigError, reset_clients, resolve
from rie_eval.llm.kaggle import control as kc

SECRET = "vllm-key-not-real-123"
NOSLEEP = dict(sleep=lambda s: None, log=lambda *a: None)


@pytest.fixture(autouse=True)
def _fresh():
    reset_clients()
    yield
    reset_clients()


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem + "_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def nb():
    return load(kc.NOTEBOOK)


class FakeCLI:
    """Stands in for subprocess.run of the Kaggle CLI. `replies` maps an argument
    prefix to (exit code, stdout) or to a list of them, used in turn."""

    def __init__(self, replies=None):
        self.calls = []
        self.replies = {k: (v if isinstance(v, list) else [v]) for k, v in (replies or {}).items()}

    def __call__(self, cmd, **kw):
        args = cmd[cmd.index("-W") + 1:]
        self.calls.append(args)
        for prefix, seq in self.replies.items():
            if " ".join(args).startswith(prefix):
                code, out = seq.pop(0) if len(seq) > 1 else seq[0]
                return subprocess.CompletedProcess(cmd, code, out, "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def ran(self, prefix):
        return [c for c in self.calls if " ".join(c).startswith(prefix)]


# -- notebook helpers ------------------------------------------------------------------------
def test_notebook_helpers(nb, tmp_path):
    (tmp_path / "me" / "rie-vllm-0-7-3-py312-2025-03-01" / "wheels").mkdir(parents=True)
    assert nb.find_input("rie-vllm-0-7-3-py312-2025-03-01", tmp_path) == tmp_path / "me" / "rie-vllm-0-7-3-py312-2025-03-01"
    assert nb.find_input("missing", tmp_path) is None
    model = tmp_path / "qwen2.5" / "transformers" / "32b-instruct-gptq-int4" / "1"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    assert nb.find_model("32b-instruct-gptq-int4", tmp_path) == model
    assert nb.find_model("72b", tmp_path) is None
    line = "2026-11-29 INF |  https://brave-cat-x1.trycloudflare.com                    |"
    assert nb.parse_tunnel_url(line) == "https://brave-cat-x1.trycloudflare.com"
    metrics = ('# HELP x\nvllm:prompt_tokens_total{model_name="m"} 1200.0\n'
               'vllm:generation_tokens_total{model_name="m"} 300.0\nvllm:other 5\n')
    assert nb.tokens_served(metrics) == 1500.0


def test_server_args_keep_the_key_off_the_command_line(nb):
    cfg = {"model": "Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4", "max_model_len": 8192, "gpu_memory": 0.92,
           "quantization": None}
    args = nb.server_args(cfg, "/m", eager=False, middleware=True)
    assert "--api-key" not in args and "--quantization" not in args
    assert args[args.index("--tensor-parallel-size") + 1] == "2" and "--middleware" in args
    eager = nb.server_args(dict(cfg, quantization="gptq"), "/m", eager=True, middleware=False)
    assert "--enforce-eager" in eager and "--middleware" not in eager and "gptq" in eager


def test_control_middleware_compiles_and_checks_the_key(nb):
    compile(nb.CONTROL_MIDDLEWARE, "rie_control.py", "exec")
    assert "compare_digest" in nb.CONTROL_MIDDLEWARE and "/rie/stop" in nb.CONTROL_MIDDLEWARE


def test_rendered_notebooks_carry_the_config_and_run_nothing_on_import():
    cfg = {"session": "s1", "model": "Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4", "quote": "it's \"fine\""}
    for path in (kc.NOTEBOOK, kc.BUILD_NOTEBOOK):
        ns = {"__name__": "not_main"}
        exec(compile(kc.render(path, cfg), path.name, "exec"), ns)
        assert ns["CONFIG"] == cfg


# -- control ------------------------------------------------------------------------------------
def test_server_config_names():
    s = kc.ServerConfig(kaggle_model="qwen-lm/qwen2.5/transformers/32b-instruct-gptq-int4/1")
    assert s.model_hint == "32b-instruct-gptq-int4"
    assert kc.ServerConfig().model_hint is None  # default: AWQ from Hugging Face
    assert s.build_kernel_slug == "rie-vllm-0-7-3-py312-2025-03-01"


def test_server_kernel_attaches_secrets_build_and_model(tmp_path):
    assert kc.build_kernel(tmp_path, "me", kc.ServerConfig(), "s0")["model_sources"] == []
    meta = kc.build_kernel(tmp_path, "me", kc.ServerConfig(
        kaggle_model="qwen-lm/qwen2.5/transformers/32b-instruct-gptq-int4/1"), "sess1")
    assert meta["id"] == "me/rie-vllm-server" and meta["is_private"] is True and meta["enable_gpu"] is True
    assert meta["dataset_sources"] == ["me/rie-vllm-secrets"]
    assert meta["kernel_sources"] == ["me/rie-vllm-0-7-3-py312-2025-03-01"]
    assert meta["model_sources"] == ["qwen-lm/qwen2.5/transformers/32b-instruct-gptq-int4/1"]
    ns = {"__name__": "x"}
    exec(compile((tmp_path / "notebook.py").read_text(encoding="utf-8"), "nb", "exec"), ns)
    assert ns["CONFIG"]["session"] == "sess1" and ns["CONFIG"]["secrets_slug"] == "rie-vllm-secrets"
    assert SECRET not in (tmp_path / "notebook.py").read_text(encoding="utf-8")


def test_push_requests_t4_x2(tmp_path):
    cli = FakeCLI()
    kc.push(tmp_path, runner=cli)
    assert cli.calls[0][:2] == ["kernels", "push"] and cli.calls[0][-2:] == ["--accelerator", "NvidiaTeslaT4"]


def test_kernel_status_parsing():
    cli = FakeCLI({"kernels status": (0, 'me/rie-vllm-server has status "KernelWorkerStatus.RUNNING"\n')})
    assert kc.kernel_status("me", runner=cli) == ("running", None)
    cli = FakeCLI({"kernels status": (0, 'me/rie-vllm-server has status "error"\nFailure message: "OOM"\n')})
    assert kc.kernel_status("me", runner=cli) == ("error", "OOM")


def test_secrets_dataset_is_created_once_and_never_left_on_disk(tmp_path):
    folder = tmp_path / "kaggle" / "secrets"
    cli = FakeCLI({"datasets status": [(1, ""), (0, "ready")]})
    assert kc.ensure_secrets("me", SECRET, folder, runner=cli, **NOSLEEP) is True
    assert cli.ran("datasets create") and not (folder / "vllm_key.txt").exists()
    meta = json.loads((folder / "dataset-metadata.json").read_text())
    assert meta["id"] == "me/rie-vllm-secrets"
    # Same key, dataset ready: nothing uploaded.
    cli = FakeCLI({"datasets status": (0, "ready")})
    assert kc.ensure_secrets("me", SECRET, folder, runner=cli, **NOSLEEP) is False
    assert not cli.ran("datasets create") and not cli.ran("datasets version")
    # New key: a new version.
    cli = FakeCLI({"datasets status": (0, "ready")})
    assert kc.ensure_secrets("me", SECRET + "x", folder, runner=cli, **NOSLEEP) is True
    assert cli.ran("datasets version")


def test_build_cache_runs_only_when_missing(tmp_path):
    done = FakeCLI({"kernels status": (0, 'x has status "complete"')})
    assert kc.ensure_build("me", kc.ServerConfig(), tmp_path, runner=done, **NOSLEEP) is False
    assert not done.ran("kernels push")

    cli = FakeCLI({"kernels status": [(1, "not found"), (1, "not found"), (0, 'x has status "running"'),
                                      (0, 'x has status "complete"')]})
    assert kc.ensure_build("me", kc.ServerConfig(), tmp_path, runner=cli, **NOSLEEP) is True
    push = cli.ran("kernels push")[0]
    assert "--accelerator" not in push  # CPU only: no GPU quota
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False and meta["id"] == "me/rie-vllm-0-7-3-py312-2025-03-01"

    failing = FakeCLI({"kernels status": [(1, ""), (1, ""), (0, 'x has status "running"'),
                                          (0, 'x has status "error"\nFailure message: "pip"')]})
    with pytest.raises(kc.KaggleError, match="pip"):
        kc.ensure_build("me", kc.ServerConfig(), tmp_path, runner=failing, **NOSLEEP)


class FakeProc:
    def __init__(self, lines):
        self.stdout = iter(lines)

    def kill(self):
        pass


def test_wait_endpoint_reads_this_sessions_marker():
    cli = FakeCLI({"kernels status": (0, 'x has status "running"')})
    lines = ["[rie 10:00:00] starting vLLM\n",
             'RIE_ENDPOINT {"url": "https://old.trycloudflare.com/v1", "session": "old", "model": "m"}\n',
             'RIE_ENDPOINT {"url": "https://new.trycloudflare.com/v1", "session": "s2", "model": "m"}\n']
    info = kc.wait_endpoint("me", "s2", popen=lambda *a, **k: FakeProc(lines), runner=cli, **NOSLEEP)
    assert info["url"] == "https://new.trycloudflare.com/v1"


def test_wait_endpoint_reports_failures():
    cli = FakeCLI({"kernels status": (0, 'x has status "running"')})
    with pytest.raises(kc.KaggleError, match="no vLLM key"):
        kc.wait_endpoint("me", "s", popen=lambda *a, **k: FakeProc(["RIE_FAILED no vLLM key: ...\n"]),
                         runner=cli, **NOSLEEP)
    cli = FakeCLI({"kernels status": [(0, 'x has status "running"'),
                                      (0, 'x has status "error"\nFailure message: "boom"')]})
    with pytest.raises(kc.KaggleError, match="boom"):
        kc.wait_endpoint("me", "s", popen=lambda *a, **k: FakeProc([]), runner=cli, **NOSLEEP)


def test_a_previous_runs_status_is_not_mistaken_for_this_one():
    now = [0.0]
    run = kc.NewRun(clock=lambda: now[0])
    assert run.judge("error") == "stale"          # right after a push: the old run's result
    assert run.judge("complete") == "stale"
    assert run.judge("queued") == "active"
    assert run.judge("error") == "stale"          # one "error" can be a flicker of the status call...
    assert run.judge("running") == "active"
    assert run.judge("error") == "stale"
    assert run.judge("error") == "failed"         # ...two in a row is real
    late = kc.NewRun(clock=lambda: now[0])
    now[0] += kc.NewRun.GRACE_S + 1
    assert late.judge("complete") == "stale"
    assert late.judge("complete") == "done"       # never saw it running, but long enough has passed


def test_build_already_running_is_awaited_not_pushed_again(tmp_path):
    cli = FakeCLI({"kernels status": [(0, 'x has status "running"'), (0, 'x has status "complete"')]})
    assert kc.ensure_build("me", kc.ServerConfig(), tmp_path, runner=cli, **NOSLEEP) is True
    assert not cli.ran("kernels push")


def test_request_stop_posts_with_the_key():
    seen = []

    def handler(request):
        seen.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, json={"stopping": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ok, _ = kc.request_stop({"url": "https://a.trycloudflare.com/v1"}, SECRET, client=client)
    assert ok and seen == [("https://a.trycloudflare.com/rie/stop", f"Bearer {SECRET}")]
    denied = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    assert kc.request_stop({"url": "https://a.trycloudflare.com/v1"}, "wrong", client=denied) == (False, "HTTP 401")


def test_ensure_vllm_key(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=x", encoding="utf-8")
    assert kc.ensure_vllm_key(env) is True
    assert kc.ensure_vllm_key(env) is False
    text = env.read_text(encoding="utf-8")
    assert text.startswith("GROQ_API_KEY=x\nKAGGLE_VLLM_KEY=") and text.count("KAGGLE_VLLM_KEY=") == 1
    assert len(text.split("KAGGLE_VLLM_KEY=")[1].strip()) >= 32


# -- provider: saved endpoint and streaming -------------------------------------------------------
def test_saved_endpoint_is_used_when_no_url_is_set(tmp_path):
    ep = tmp_path / "ep.json"
    ep.write_text(json.dumps({"url": "https://a-b.trycloudflare.com/v1", "model": "Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4"}))
    r = resolve("kaggle", {"RIE_KAGGLE_ENDPOINT_FILE": str(ep), "KAGGLE_VLLM_KEY": SECRET})
    assert r.base_url == "https://a-b.trycloudflare.com/v1" and r.model == "Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4"
    assert r.api_key == SECRET
    with pytest.raises(ConfigError, match="kaggle up"):
        resolve("kaggle", {"RIE_KAGGLE_ENDPOINT_FILE": str(tmp_path / "missing.json")})


def _sse(chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def test_kaggle_requests_are_streamed_and_reassembled():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        return _sse([
            {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": '{"ok"'}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {"content": ": true}"}, "finish_reason": "stop"}]},
            {**base, "choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}},
        ])

    c = ChatClient("kaggle:m", env={"KAGGLE_BASE_URL": "https://t.trycloudflare.com", "KAGGLE_VLLM_KEY": SECRET},
                   http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    reply = c.complete([{"role": "user", "content": "x"}], json_mode=True)
    assert seen[0]["stream"] is True and seen[0]["stream_options"] == {"include_usage": True}
    assert reply.text == '{"ok": true}' and reply.finish == "stop" and reply.usage == {"prompt": 9, "completion": 4}


def test_a_flickering_status_never_re_pushes_a_running_build(tmp_path):
    cli = FakeCLI({"kernels status": [(0, 'x has status "error"'), (0, 'x has status "running"'),
                                      (0, 'x has status "complete"')]})
    assert kc.ensure_build("me", kc.ServerConfig(), tmp_path, runner=cli, **NOSLEEP) is True
    assert not cli.ran("kernels push")


def test_build_notebook_packs_a_python_312_env():
    text = kc.BUILD_NOTEBOOK.read_text(encoding="utf-8")
    assert '"3.12"' in text and "rie-env.tar" in text and "uv" in text
    nb_text = kc.NOTEBOOK.read_text(encoding="utf-8")
    assert "rie-env.tar" in nb_text and "venv/bin/python" in nb_text


def test_log_lines_reads_json_and_plain_logs():
    finished = json.dumps([{"stream_name": "stdout", "data": "[rie 1] a\n"}, {"stream_name": "stderr", "data": "b\n"}])
    assert kc.log_lines(finished) == ["[rie 1] a", "b"]
    assert kc.log_lines("plain\ntext") == ["plain", "text"]


def test_environment_uses_uvs_own_python():
    for path in (kc.BUILD_NOTEBOOK, kc.NOTEBOOK):
        assert 'UV_PYTHON_PREFERENCE="only-managed"' in path.read_text(encoding="utf-8")


def test_dependencies_are_resolved_as_of_the_vllm_release(nb):
    for path in (kc.BUILD_NOTEBOOK, kc.NOTEBOOK):
        assert '"--exclude-newer", deps_as_of' in path.read_text(encoding="utf-8")
    assert kc.ServerConfig().build_kernel_slug.endswith("2025-03-01")


def test_last_error_summarises_a_vllm_crash(nb):
    log = ("ERROR 11-28 engine.py:400]   File x\n"
           "ERROR 11-28 engine.py:400] AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended\n"
           "Traceback (most recent call last):\n"
           "AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended\n")
    assert nb.last_error(log) == "AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended"
    assert nb.last_error("all good") == "unknown (see the log above)"


def test_a_server_failing_mid_stream_is_a_clean_fatal_error():
    from rie_eval.llm import LLMError

    def handler(request):
        return _sse([{"error": {"message": "Engine loop is not running. AssertionError()"}}])

    c = ChatClient("kaggle:m", env={"KAGGLE_BASE_URL": "https://t.trycloudflare.com", "KAGGLE_VLLM_KEY": SECRET},
                   http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(LLMError, match="failed while answering") as e:
        c.complete([{"role": "user", "content": "x"}])
    assert e.value.fatal


def test_pushed_session_is_read_back_for_attach(tmp_path):
    kc.build_kernel(tmp_path, "me", kc.ServerConfig(), "sess-42")
    assert kc.pushed_session(tmp_path) == "sess-42"
    assert kc.pushed_session(tmp_path / "missing") is None


def test_queue_time_does_not_count_against_the_start_timeout():
    """A long queue must not make `up` give up: that's what wasted quota when a
    session started later with nobody attached."""
    now = [0.0]
    statuses = iter([(0, 'x has status "queued"')] * 5 + [(0, 'x has status "running"')] * 50)

    def runner(cmd, **kw):
        now[0] += 600  # each poll: 10 minutes pass
        code, out = next(statuses)
        return subprocess.CompletedProcess(cmd, code, out, "")

    lines = ['RIE_ENDPOINT {"url": "https://q.trycloudflare.com/v1", "session": "s", "model": "m"}\n']
    import rie_eval.llm.kaggle.control as mod
    orig = mod.time.monotonic
    mod.time.monotonic = lambda: now[0]
    try:
        info = kc.wait_endpoint("me", "s", timeout_s=20 * 60, popen=lambda *a, **k: FakeProc(lines),
                                runner=runner, **NOSLEEP)
    finally:
        mod.time.monotonic = orig
    assert info["url"] == "https://q.trycloudflare.com/v1"  # 50 min queued > 20 min timeout, still attached


def test_smoke_test_spots_degenerate_output(nb):
    assert nb.degenerate("!!!!!!!!!!!!!!!!!!!!!!!!")
    assert nb.degenerate("")
    assert not nb.degenerate("Red, yellow and blue.")
