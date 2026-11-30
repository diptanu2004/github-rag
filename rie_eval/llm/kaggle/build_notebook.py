"""RIE vLLM build cache, run once per vLLM version as a CPU-only Kaggle notebook
(no GPU quota). Pushed by `rie_eval kaggle up`, which fills in CONFIG.

Kaggle's image runs Python 3.13, which vLLM 0.7.3's pinned dependencies (numba,
torch 2.5) don't support. So the build makes a separate Python 3.12 environment
with uv, installs vLLM into it, and packs it as one tar in /kaggle/working
(Kaggle keeps that as this notebook's output; thousands of loose files would
not be). The server notebook attaches the output and unpacks it to the same
absolute path, which keeps the environment's links valid.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CONFIG = {}  # filled in by `rie_eval kaggle up`

OUT = Path("/kaggle/working")
ROOT = Path("/tmp/rie")          # the server unpacks to the same place
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"


def log(msg):
    print(f"[rie {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, env=None):
    log("$ " + " ".join(map(str, cmd)))
    r = subprocess.run([str(c) for c in cmd], text=True, capture_output=True, env=env)
    if r.returncode != 0:
        log((r.stdout + r.stderr)[-4000:])
        log(f"RIE_FAILED {cmd[0]} exited with {r.returncode}")
        sys.exit(1)
    return r


def build_env(root, vllm_version, deps_as_of, python="3.12"):
    """uv-managed Python + venv with vLLM under `root`. Shared logic with the
    server notebook's online fallback."""
    import os

    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    # only-managed: use uv's own Python even if the image has a 3.12, so the
    # packed environment doesn't depend on the image's interpreter.
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(root / "python"), UV_CACHE_DIR=str(root / "uv-cache"),
               UV_PYTHON_PREFERENCE="only-managed")
    venv = root / "venv"
    run([sys.executable, "-m", "uv", "venv", "--python", python, "--seed", str(venv)], env=env)
    # Resolve every dependency as of the vLLM release: vLLM pins few upper bounds,
    # and e.g. today's transformers no longer works with vLLM 0.7.3's tokenizer code.
    run([sys.executable, "-m", "uv", "pip", "install", "--python", str(venv / "bin" / "python"),
         "--exclude-newer", deps_as_of, f"vllm=={vllm_version}"], env=env)
    r = run([str(venv / "bin" / "python"), "-c", "import vllm, torch; print(vllm.__version__, torch.__version__)"])
    return r.stdout.strip()


def main():
    if not CONFIG:
        log("RIE_FAILED CONFIG is empty; push this notebook with `rie_eval kaggle up`")
        sys.exit(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    versions = build_env(ROOT, CONFIG["vllm_version"], CONFIG["deps_as_of"])
    log(f"built: vllm, torch = {versions}")
    run(["tar", "-cf", str(OUT / "rie-env.tar"), "-C", str(ROOT), "python", "venv"])
    urllib.request.urlretrieve(CLOUDFLARED_URL, OUT / "cloudflared")
    size = (OUT / "rie-env.tar").stat().st_size / 1e9
    (OUT / "build.json").write_text(json.dumps({"vllm_version": CONFIG["vllm_version"], "versions": versions,
                                                "deps_as_of": CONFIG["deps_as_of"],
                                                "python": "3.12", "root": str(ROOT)}, indent=1))
    log(f"RIE_BUILD_DONE rie-env.tar {size:.1f} GB")


if __name__ == "__main__":
    main()
