"""RIE vLLM server for a Kaggle GPU T4 x2 session.

Pushed and started by `rie_eval kaggle up`, which fills in CONFIG and attaches:
  - the build notebook's output: a Python 3.12 environment with vLLM (Kaggle's
    own Python 3.13 is too new for vLLM 0.7.3) packed as one tar, plus
    cloudflared, so installing needs no downloads;
  - the model from Kaggle Models (Qwen2.5-32B-Instruct GPTQ-Int4), so there is
    no 19 GB download either;
  - a private dataset holding only the vLLM API key. Kaggle Secrets don't
    reach versions pushed through the API, so the key comes from there (a
    Kaggle Secret named RIE_VLLM_KEY still wins when the notebook is run from
    the browser).

No Kaggle credential is needed inside the notebook.

Steps: install -> start vLLM (tensor parallel over both T4s, key from the
environment) -> Cloudflare quick tunnel -> print one RIE_ENDPOINT line, which
`rie_eval kaggle up` reads from the live log -> watch. The session stops when
idle for idle_minutes, after max_hours, on POST /rie/stop with the API key
(`rie_eval kaggle down`), or if vLLM or the tunnel dies. Ending the script ends
the session, so GPU quota stops.
"""
import hmac
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

CONFIG = {}  # filled in by `rie_eval kaggle up`

WORK = Path("/tmp/rie")
INPUT = Path("/kaggle/input")
PORT = 8000
MARKER = "RIE_ENDPOINT"
STOP_FLAG = WORK / "stop"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
TUNNEL_RE = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com")

# ASGI middleware loaded into vLLM with --middleware: POST /rie/stop with the
# API key asks the watchdog to end the session.
CONTROL_MIDDLEWARE = '''
import hmac, os
from pathlib import Path
from starlette.responses import JSONResponse

async def rie_control(request, call_next):
    if request.url.path == "/rie/stop":
        expected = "Bearer " + os.environ.get("VLLM_API_KEY", "")
        given = request.headers.get("authorization", "")
        if request.method != "POST" or not hmac.compare_digest(given, expected):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        Path("%s").touch()
        return JSONResponse({"stopping": True})
    return await call_next(request)
''' % STOP_FLAG.as_posix()


def log(msg):
    print(f"[rie {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fail(msg):
    log(f"RIE_FAILED {msg}")
    sys.exit(1)


def run(cmd, env=None, check=True):
    log("$ " + " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], env=env, text=True, capture_output=True)
    if r.returncode != 0 and check:
        log((r.stdout + r.stderr)[-3000:])
        raise RuntimeError(f"command failed ({r.returncode})")
    return r


# -- helpers that tests import -------------------------------------------------------
def find_input(slug, root=INPUT):
    """A mounted dataset or notebook-output folder named `slug` (Kaggle mounts
    inputs at varying depths)."""
    root = Path(root)
    for pattern in (slug, f"*/{slug}", f"*/*/{slug}", f"*/*/*/{slug}"):
        for d in sorted(root.glob(pattern)):
            if d.is_dir():
                return d
    return None


def find_model(hint, root=INPUT):
    """Folder with config.json under /kaggle/input whose path contains `hint`
    (Kaggle Models mount as <model>/<framework>/<variation>/<version>)."""
    root = Path(root)
    for depth in range(1, 7):
        for cfg in sorted(root.glob("/".join(["*"] * depth) + "/config.json")):
            if hint in cfg.parent.as_posix():
                return cfg.parent
    return None


def last_error(text):
    """The last `SomethingError: message` line of a log, for a one-line summary."""
    hits = re.findall(r"^\S*?(\w+(?:Error|Exception): .*)$", text, re.M)
    return hits[-1].strip()[:300] if hits else "unknown (see the log above)"


def degenerate(text):
    """Garbage output, like the "!!!!" a broken int4 kernel produces from NaNs."""
    s = "".join(text.split())
    return len(s) < 3 or (len(s) >= 8 and len(set(s)) <= 2)


def smoke_test(cfg, key):
    """One short local request right after start. -> (ok, sample text or error)."""
    body = json.dumps({"model": cfg["model"], "max_tokens": 24, "temperature": 0,
                       "messages": [{"role": "user", "content": "Name three primary colours."}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:200]
    return not degenerate(text), text[:120]


def parse_tunnel_url(line):
    m = TUNNEL_RE.search(line)
    return m.group(0) if m else None


def tokens_served(metrics_text):
    """Prompt + generated tokens so far, from vLLM's Prometheus metrics."""
    total = 0.0
    for line in metrics_text.splitlines():
        if line.startswith(("vllm:prompt_tokens_total", "vllm:generation_tokens_total")):
            try:
                total += float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return total


def server_args(cfg, model_path, eager, middleware, python="/tmp/rie/venv/bin/python"):
    args = [str(python), "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(model_path), "--served-model-name", cfg["model"],
            "--dtype", "half", "--tensor-parallel-size", "2",
            "--max-model-len", str(cfg["max_model_len"]), "--gpu-memory-utilization", str(cfg["gpu_memory"]),
            "--max-num-seqs", "4", "--host", "127.0.0.1", "--port", str(PORT)]
    if cfg.get("guided_backend"):
        args += ["--guided-decoding-backend", cfg["guided_backend"]]
    if cfg.get("quantization"):
        args += ["--quantization", cfg["quantization"]]
    if eager:
        args.append("--enforce-eager")
    if middleware:
        args += ["--middleware", "rie_control.rie_control"]
    return args


# -- steps ------------------------------------------------------------------------------
def load_vllm_key(cfg):
    try:
        from kaggle_secrets import UserSecretsClient

        key = UserSecretsClient().get_secret("RIE_VLLM_KEY")
        if key:
            log("vLLM key from Kaggle Secrets")
            return key
    except Exception:  # noqa: BLE001 - expected for API-pushed versions
        pass
    folder = find_input(cfg["secrets_slug"])
    path = folder / "vllm_key.txt" if folder else None
    if path and path.is_file() and path.read_text().strip():
        log("vLLM key from the private secrets dataset")
        return path.read_text().strip()
    fail(f"no vLLM key: the private dataset {cfg['owner']}/{cfg['secrets_slug']} is not attached or is "
         f"empty; run `rie_eval kaggle setup`")


def check_gpus():
    r = run(["nvidia-smi", "-L"], check=False)
    gpus = [l for l in r.stdout.splitlines() if l.startswith("GPU ")]
    log(f"GPUs: {len(gpus)}")
    if len(gpus) < 2:
        fail("this needs GPU T4 x2 (two GPUs) for a 32B model; push with --accelerator NvidiaTeslaT4")


VENV_PYTHON = WORK / "venv" / "bin" / "python"


def vllm_works():
    r = run([VENV_PYTHON, "-c", "import vllm; print(vllm.__version__)"], check=False)
    return r.returncode == 0


def build_env_online(vllm_version, deps_as_of):
    """Same as the build notebook: a uv-managed Python 3.12 venv with vLLM
    (Kaggle's Python 3.13 is too new for vLLM 0.7.3's pinned dependencies)."""
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(WORK / "python"), UV_CACHE_DIR=str(WORK / "uv-cache"),
               UV_PYTHON_PREFERENCE="only-managed")
    run([sys.executable, "-m", "uv", "venv", "--python", "3.12", "--seed", str(WORK / "venv")], env=env)
    run([sys.executable, "-m", "uv", "pip", "install", "--python", str(VENV_PYTHON),
         "--exclude-newer", deps_as_of, f"vllm=={vllm_version}"], env=env)


def install(cfg):
    """Unpack the build notebook's environment (else build it here). -> cloudflared path."""
    build = find_input(cfg["build_kernel_slug"])
    tar = build / "rie-env.tar" if build else None
    binary = WORK / "cloudflared"
    if tar and tar.is_file():
        log(f"unpacking cached environment {tar}")
        run(["tar", "-xf", tar, "-C", WORK], check=False)
        if vllm_works():
            binary.write_bytes((build / "cloudflared").read_bytes())
            binary.chmod(0o755)
            return binary
        log("cached environment is unusable; building it here")
    else:
        log("no cached build attached; building the environment here")
    build_env_online(cfg["vllm_version"], cfg["deps_as_of"])
    if not vllm_works():
        fail("vLLM did not install")
    urllib.request.urlretrieve(CLOUDFLARED_URL, binary)
    binary.chmod(0o755)
    return binary


def get_model(cfg):
    path = find_model(cfg["model_hint"]) if cfg.get("model_hint") else None
    if path:
        log(f"model from Kaggle Models: {path}")
        return path
    from huggingface_hub import snapshot_download

    target = WORK / "model"
    log(f"downloading {cfg['model']} from Hugging Face")
    snapshot_download(cfg["model"], local_dir=str(target))
    return target


def http_ok(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def start_vllm(cfg, model_path, key, eager, middleware):
    (WORK / "rie_control.py").write_text(CONTROL_MIDDLEWARE)
    env = dict(os.environ, VLLM_API_KEY=key,  # read by vLLM; keeps the key off the command line
               PYTHONPATH=f"{WORK}:{os.environ.get('PYTHONPATH', '')}")
    name = f"vllm{'-eager' if eager else ''}{'' if middleware else '-nomw'}.log"
    logfile = open(WORK / name, "w")
    log(f"starting vLLM ({'eager' if eager else 'cuda graphs'}, stop endpoint {'on' if middleware else 'off'})")
    proc = subprocess.Popen(server_args(cfg, model_path, eager, middleware), stdout=logfile,
                            stderr=subprocess.STDOUT, env=env)
    deadline = time.time() + 40 * 60
    while time.time() < deadline:
        if proc.poll() is not None:
            logfile.flush()
            text = Path(logfile.name).read_text(errors="replace")
            log("vLLM exited:\n" + text[-4000:])
            log(f"vLLM error: {last_error(text)}")
            return None
        if http_ok(f"http://127.0.0.1:{PORT}/health"):
            log("vLLM is up")
            proc.rie_log = logfile.name
            return proc
        time.sleep(10)
    proc.terminate()
    log("vLLM did not come up within 40 minutes")
    return None


def start_tunnel(binary):
    proc = subprocess.Popen([str(binary), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    found = {}

    def drain():
        for line in proc.stdout:
            url = parse_tunnel_url(line)
            if url and "url" not in found:
                found["url"] = url

    threading.Thread(target=drain, daemon=True).start()
    deadline = time.time() + 120
    while time.time() < deadline and "url" not in found:
        time.sleep(1)
    if "url" not in found:
        proc.terminate()
        return None, None
    for _ in range(36):  # quick-tunnel DNS takes a little while
        if http_ok(found["url"] + "/health", timeout=15):
            return proc, found["url"]
        time.sleep(5)
    proc.terminate()
    return None, None


def tokens_now():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10) as r:
            return tokens_served(r.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        return None


def main():
    cfg = CONFIG
    if not cfg:
        fail("CONFIG is empty; push this notebook with `rie_eval kaggle up`")
    started = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    log(f"session {cfg['session']}: {cfg['model']} on vLLM {cfg['vllm_version']}")
    key = load_vllm_key(cfg)
    check_gpus()
    cloudflared = install(cfg)
    model_path = get_model(cfg)

    vllm, middleware = None, True
    for eager, mw in ((False, True), (True, True), (True, False)):
        vllm = start_vllm(cfg, model_path, key, eager, mw)
        if vllm is not None:
            middleware = mw
            break
    if vllm is None:
        fail("vLLM failed to start (see the log above)")
    ok, sample = smoke_test(cfg, key)
    log(f"smoke test: {'ok' if ok else 'FAILED'}: {sample!r}")
    if not ok:
        vllm.terminate()
        fail(f"the model's output is unusable ({sample!r}); try another --model")
    tunnel, url = start_tunnel(cloudflared)
    if tunnel is None:
        vllm.terminate()
        fail("Cloudflare tunnel did not come up")

    print(f"{MARKER} " + json.dumps({"url": url + "/v1", "session": cfg["session"], "model": cfg["model"],
                                     "stop_endpoint": middleware,
                                     "ready_after_s": round(time.time() - started)}), flush=True)

    reason, last_tokens, last_active = None, tokens_now(), time.time()
    while reason is None:
        time.sleep(15)
        now = time.time()
        tokens = tokens_now()
        if tokens is not None and tokens != last_tokens:
            last_tokens, last_active = tokens, now
        if STOP_FLAG.exists():
            reason = "stop requested"
        elif vllm.poll() is not None:
            reason = "vLLM exited"
        elif tunnel.poll() is not None:
            reason = "tunnel exited"
        elif now - last_active > cfg["idle_minutes"] * 60:
            reason = f"idle for {cfg['idle_minutes']} min"
        elif now - started > cfg["max_hours"] * 3600:
            reason = f"reached max_hours={cfg['max_hours']}"
    log(f"stopping: {reason}")
    if reason == "vLLM exited":
        text = Path(vllm.rie_log).read_text(errors="replace")
        log("vLLM log tail:\n" + text[-6000:])
        log(f"vLLM error: {last_error(text)}")
    tunnel.terminate()
    vllm.terminate()
    log(f"RIE_STOPPED {reason}")


if __name__ == "__main__":
    main()
