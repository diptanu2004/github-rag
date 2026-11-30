from pathlib import Path

# Anchored to the repo root so output never depends on the working directory
# (the old pipeline wrote into tests/pipelines/tests/artifacts/ by accident).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "eval_artifacts"
GRAPHS_DIR = ARTIFACTS_DIR / "graphs"
RENDERS_DIR = ARTIFACTS_DIR / "renders"
SAMPLES_DIR = ARTIFACTS_DIR / "samples"
GOLDEN_DIR = ARTIFACTS_DIR / "golden"
RUNS_DIR = ARTIFACTS_DIR / "runs"
SITE_DATA_DIR = PROJECT_ROOT / "eval_site" / "public" / "data"
LLM_CACHE = ARTIFACTS_DIR / "llm_cache.sqlite"
KAGGLE_DIR = ARTIFACTS_DIR / "kaggle"
KAGGLE_ENDPOINT = ARTIFACTS_DIR / "kaggle_endpoint.json"
