"""Local control of the Kaggle vLLM server: setup, up, status, down, log.

Kaggle Secrets don't reach notebook versions pushed through the API, so:
  - the vLLM API key goes into a private dataset (`rie-vllm-secrets`, holding
    only that key) attached to the server notebook;
  - the build cache is a CPU-only notebook's output (vLLM wheels +
    cloudflared), attached as a kernel source; building it uses no GPU quota;
  - the model is attached from Kaggle Models (Qwen's own GPTQ-Int4 upload);
  - stopping is a POST to /rie/stop through the tunnel, with the API key.
No Kaggle credential ever goes into a notebook.

Kaggle CLI calls run as subprocesses (`runner`) so tests can fake them.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from ..providers import ConfigError

NOTEBOOK = Path(__file__).with_name("notebook.py")
BUILD_NOTEBOOK = Path(__file__).with_name("build_notebook.py")
KERNEL_SLUG = "rie-vllm-server"
SECRETS_SLUG = "rie-vllm-secrets"
ACCELERATOR = "NvidiaTeslaT4"          # GPU T4 x2
KAGGLE_CLI = "import sys; from kaggle.cli import main; sys.exit(main())"
PLACEHOLDER = "CONFIG = {}  # filled in by `rie_eval kaggle up`"
MARKER_RE = re.compile(r"RIE_ENDPOINT (\{.*?\})\s*$")
FAILED_RE = re.compile(r"RIE_FAILED (.*)$")
FINISHED = ("complete", "error", "cancel")


class KaggleError(RuntimeError):
    pass


@dataclass
class ServerConfig:
    # AWQ, downloaded from Hugging Face in the session. The GPTQ-Int4 build on
    # Kaggle Models ("qwen-lm/qwen2.5/transformers/32b-instruct-gptq-int4/1") outputs
    # only "!!!!" on pre-Ampere GPUs (T4, V100): a known vLLM/GPTQ-Int4 bug.
    model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ"   # served name and Hugging Face repo
    kaggle_model: str | None = None     # a Kaggle Models path to attach instead of downloading
    quantization: str | None = None     # None: vLLM reads it from the model config (gptq on T4)
    vllm_version: str = "0.7.3"         # V0 engine path that still covers Turing (T4)
    deps_as_of: str = "2025-03-01"      # resolve vLLM's dependencies as of its release (uv --exclude-newer)
    guided_backend: str = "outlines"    # JSON mode: vLLM 0.7.3's default (xgrammar) crashed the engine on T4
    max_model_len: int = 8192
    gpu_memory: float = 0.92
    idle_minutes: int = 30
    max_hours: float = 8.0

    @property
    def model_hint(self):
        """The variation part of the Kaggle model path, found in its mount path."""
        if not self.kaggle_model:
            return None
        parts = self.kaggle_model.split("/")
        return parts[3] if len(parts) > 3 else parts[-1]

    @property
    def build_kernel_slug(self):
        # The name changes with anything that changes the cache's contents.
        return slugify(f"rie-vllm-{self.vllm_version}-py312-{self.deps_as_of}")


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50]


# -- the CLI ---------------------------------------------------------------------------
def _cli_env():
    import os

    # Kernel logs contain box-drawing characters; Windows' default code page can't print them.
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def kaggle(*args, check=True, runner=subprocess.run):
    r = runner([sys.executable, "-c", KAGGLE_CLI, "-W", *map(str, args)], text=True, capture_output=True,
               encoding="utf-8", errors="replace", env=_cli_env())
    if check and r.returncode != 0:
        raise KaggleError(f"kaggle {' '.join(map(str, args[:3]))} failed: {(r.stdout + r.stderr).strip()[-800:]}")
    return r


def whoami():
    import contextlib
    import io

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        # The library prints its own long help and exits when unauthenticated.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            api.authenticate()
        user = api.config_values.get("username")
    except SystemExit:
        user = None
    if not user:
        raise ConfigError("not logged in to Kaggle: run `uv run kaggle auth login`, or save an API token from "
                          "https://www.kaggle.com/settings/api to ~/.kaggle/access_token")
    return user


def dataset_status(owner, slug, runner=subprocess.run):
    """'ready' | 'pending' | 'error' | None (doesn't exist / no access)."""
    r = kaggle("datasets", "status", f"{owner}/{slug}", check=False, runner=runner)
    if r.returncode != 0:
        return None
    text = r.stdout.strip().lower()
    for s in ("ready", "pending", "error"):
        if s in text:
            return s
    return text or None


def kernel_status(owner, slug=KERNEL_SLUG, runner=subprocess.run):
    """'queued' | 'running' | 'complete' | 'error' | 'cancel...' | 'unknown' (+ failure message)."""
    r = kaggle("kernels", "status", f"{owner}/{slug}", check=False, runner=runner)
    m = re.search(r'has status "([^"]+)"', r.stdout)
    status = m.group(1).lower().rsplit(".", 1)[-1] if m else "unknown"
    fm = re.search(r'Failure message: "(.*)"', r.stdout)
    message = fm.group(1) if fm else None
    if status not in ("queued", "running", "complete") and not message:
        # Keep what Kaggle actually said, to tell flickers from real failures.
        message = " ".join((r.stdout + r.stderr).split())[:300] or f"exit code {r.returncode}"
    return status, message


def _wait(check, what, timeout_s, sleep, log, every=20):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        done = check()
        if done:
            return done
        sleep(every)
    raise KaggleError(f"timed out waiting for {what}")


# -- secrets dataset -------------------------------------------------------------------------
def ensure_secrets(owner, key, folder, runner=subprocess.run, sleep=time.sleep, log=print):
    """Create or update the private dataset holding the vLLM key; wait until ready.
    A local fingerprint file avoids re-uploading an unchanged key."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(key.encode()).hexdigest()[:16]
    marker = folder.parent / "secrets.fingerprint"
    status = dataset_status(owner, SECRETS_SLUG, runner)
    if status == "ready" and marker.exists() and marker.read_text().strip() == fingerprint:
        return False
    (folder / "vllm_key.txt").write_text(key, encoding="utf-8")
    meta = {"title": "RIE vLLM secrets", "id": f"{owner}/{SECRETS_SLUG}", "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    try:
        if status is None:
            log(f"creating private dataset {owner}/{SECRETS_SLUG} (holds only the vLLM key)")
            kaggle("datasets", "create", "-p", folder, "-q", runner=runner)
        else:
            log(f"updating private dataset {owner}/{SECRETS_SLUG}")
            kaggle("datasets", "version", "-p", folder, "-m", "vLLM key", "-q", runner=runner)
    finally:
        (folder / "vllm_key.txt").unlink(missing_ok=True)  # don't leave a second copy on disk
    _wait(lambda: dataset_status(owner, SECRETS_SLUG, runner) == "ready", "the secrets dataset", 600, sleep, log)
    marker.write_text(fingerprint)
    return True


# -- notebooks ------------------------------------------------------------------------------
def render(source_path, cfg: dict) -> str:
    source = Path(source_path).read_text(encoding="utf-8")
    if PLACEHOLDER not in source:
        raise KaggleError(f"{Path(source_path).name} has no CONFIG placeholder")
    return source.replace(PLACEHOLDER, f"CONFIG = json.loads({json.dumps(json.dumps(cfg, sort_keys=True))})", 1)


def _write_kernel(folder, owner, slug, source_path, cfg, gpu, **sources):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "notebook.py").write_text(render(source_path, cfg), encoding="utf-8")
    meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": "notebook.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [], **sources}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def ensure_build(owner, server: ServerConfig, folder, runner=subprocess.run, sleep=time.sleep, log=print):
    """Make sure the CPU build notebook for this vLLM version has finished; run it if not."""
    slug = server.build_kernel_slug
    status, _ = kernel_status(owner, slug, runner)
    if status not in ("complete", "queued", "running"):
        sleep(15)  # the status call can flicker; never re-push a running build on one reading
        status, _ = kernel_status(owner, slug, runner)
    if status == "complete":
        return False
    if status in ("queued", "running"):
        log(f"the build notebook {owner}/{slug} is already {status}; waiting for it")
        run = NewRun(seen_active=True)
    else:
        log(f"building the vLLM {server.vllm_version} cache in {owner}/{slug} (CPU only, ~5-15 min, once per version)")
        _write_kernel(folder, owner, slug, BUILD_NOTEBOOK,
                  {"vllm_version": server.vllm_version, "deps_as_of": server.deps_as_of}, gpu=False)
        kaggle("kernels", "push", "-p", folder, runner=runner)
        run = NewRun()

    def finished():
        s, message = kernel_status(owner, slug, runner)
        verdict = run.judge(s)
        if verdict == "failed":
            raise KaggleError(f"build notebook {owner}/{slug} ended with {s}{': ' + message if message else ''}; "
                              f"see `rie_eval kaggle log --build`")
        return verdict == "done"

    _wait(finished, "the build notebook", 45 * 60, sleep, log, every=30)
    return True


class NewRun:
    """Reads kernel statuses after a push. Right after a push, `kernels status`
    can still report the previous run's result (e.g. an old "error"), so a
    finished status only counts once this run has been seen queued or running,
    or after a grace period."""

    GRACE_S = 300
    CONFIRM = 2   # Kaggle's status call sometimes reports "error" for a run that keeps running

    def __init__(self, seen_active=False, clock=time.monotonic):
        self.seen_active = seen_active
        self.clock = clock
        self.started = clock()
        self._last, self._repeats = None, 0

    def judge(self, status):
        """-> 'active' | 'done' | 'failed' | 'stale' (keep waiting: an old run's
        result, or a finished status not yet seen CONFIRM times in a row)."""
        self._repeats = self._repeats + 1 if status == self._last else 1
        self._last = status
        if status in ("queued", "running"):
            self.seen_active = True
            return "active"
        trusted = self.seen_active or self.clock() - self.started > self.GRACE_S
        if not trusted or self._repeats < self.CONFIRM:
            return "stale"
        if status == "complete":
            return "done"
        if status.startswith("error") or status.startswith("cancel"):
            return "failed"
        return "stale"


def build_kernel(folder, owner, server: ServerConfig, session):
    """Write the server notebook + metadata with its three inputs."""
    cfg = {**asdict(server), "model_hint": server.model_hint, "build_kernel_slug": server.build_kernel_slug,
           "secrets_slug": SECRETS_SLUG, "owner": owner, "session": session}
    return _write_kernel(folder, owner, KERNEL_SLUG, NOTEBOOK, cfg, gpu=True,
                         dataset_sources=[f"{owner}/{SECRETS_SLUG}"],
                         kernel_sources=[f"{owner}/{server.build_kernel_slug}"],
                         model_sources=[server.kaggle_model] if server.kaggle_model else [])


def push(folder, runner=subprocess.run):
    return kaggle("kernels", "push", "-p", folder, "--accelerator", ACCELERATOR, runner=runner)


# -- the endpoint ---------------------------------------------------------------------------
def parse_marker(line, session):
    m = MARKER_RE.search(line.strip())
    if not m:
        return None
    try:
        info = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    return info if info.get("session") == session else None


def wait_endpoint(owner, session, timeout_s=75 * 60, queue_timeout_s=8 * 3600, popen=subprocess.Popen,
                  runner=subprocess.run, sleep=time.sleep, log=print):
    """Follow the live log until this session prints its endpoint. Raises KaggleError
    if the run fails or finishes first.

    `timeout_s` only counts once the session is running: while it waits in
    Kaggle's GPU queue we keep waiting (up to `queue_timeout_s`). Giving up on a
    queued session is what wastes quota: it later starts with nobody attached
    and idles until its idle limit."""
    deadline = time.monotonic() + queue_timeout_s
    running_clock_started = False
    last_status = None
    run = NewRun()
    while time.monotonic() < deadline:
        status, message = kernel_status(owner, KERNEL_SLUG, runner)
        verdict = run.judge(status)
        if status == "running" and not running_clock_started:
            running_clock_started = True
            deadline = time.monotonic() + timeout_s
        if status != last_status:
            log(f"kernel {owner}/{KERNEL_SLUG}: {status}" + (" (previous run; waiting)" if verdict == "stale" else ""))
            last_status = status
        if verdict in ("done", "failed"):
            raise KaggleError(f"the session ended ({status}{': ' + message if message else ''}) before "
                              f"serving; see `rie_eval kaggle log`")
        if status == "running":
            proc = popen([sys.executable, "-c", KAGGLE_CLI, "-W", "kernels", "logs", "-f", f"{owner}/{KERNEL_SLUG}"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", env=_cli_env())
            try:
                for line in proc.stdout:
                    if "[rie " in line:
                        log("  " + line.rstrip()[:200])
                    info = parse_marker(line, session)
                    if info:
                        return info
                    failed = FAILED_RE.search(line)
                    if failed:
                        raise KaggleError(f"the notebook failed: {failed.group(1)}")
                    if time.monotonic() > deadline:
                        break
            finally:
                proc.kill()
        sleep(20)
    if not running_clock_started:
        raise KaggleError(f"still queued after {queue_timeout_s // 3600} h; cancel the run on the notebook page "
                          f"(it would start with nobody attached) or run `rie_eval kaggle attach`")
    raise KaggleError(f"no endpoint {timeout_s // 60} min after the session started; "
                      f"check `rie_eval kaggle status` / `log`")


def log_lines(text):
    """A finished run's log comes back as a JSON list of {stream_name, data};
    a live one as plain text. -> plain lines either way."""
    try:
        entries = json.loads(text)
        if isinstance(entries, list):
            return "".join(e.get("data", "") for e in entries if isinstance(e, dict)).splitlines()
    except json.JSONDecodeError:
        pass
    return text.splitlines()


def pushed_session(folder):
    """Session id of the server notebook last pushed from `folder` (to re-attach
    to a run that left the queue after `up` stopped waiting)."""
    import ast

    path = Path(folder) / "notebook.py"
    if not path.is_file():
        return None
    m = re.search(r"^CONFIG = json\.loads\((.*)\)\s*$", path.read_text(encoding="utf-8"), re.M)
    if not m:
        return None
    try:
        return json.loads(ast.literal_eval(m.group(1))).get("session")
    except (ValueError, SyntaxError, json.JSONDecodeError):
        return None


def save_endpoint(info, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**info, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1), encoding="utf-8")
    return path


def request_stop(endpoint, key, client=None):
    """POST /rie/stop through the tunnel. Returns (ok, detail)."""
    import httpx

    root = endpoint["url"].rstrip("/")
    root = root[: -len("/v1")] if root.endswith("/v1") else root
    client = client or httpx.Client(timeout=30)
    try:
        r = client.post(f"{root}/rie/stop", headers={"Authorization": f"Bearer {key}"})
    except httpx.HTTPError as e:
        return False, f"no response ({type(e).__name__}); the session may already have stopped"
    if r.status_code == 200:
        return True, "stopping"
    return False, f"HTTP {r.status_code}"


# -- .env ---------------------------------------------------------------------------------
def ensure_vllm_key(env_path):
    """Add KAGGLE_VLLM_KEY to .env if missing. Returns True if it was added.
    The value is never printed."""
    env_path = Path(env_path)
    text = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    if re.search(r"^KAGGLE_VLLM_KEY=\S+", text, re.M):
        return False
    sep = "" if not text or text.endswith("\n") else "\n"
    env_path.write_text(f"{text}{sep}KAGGLE_VLLM_KEY={secrets.token_urlsafe(32)}\n", encoding="utf-8")
    return True


def new_session():
    return uuid.uuid4().hex[:12]
