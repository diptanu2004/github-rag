"""Question-generation settings; all of them are written into the run report."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..llm.providers import parse_spec


@dataclass
class GenConfig:
    generator: str = "groq"             # provider[:model] for each LLM role
    judge: str = "gemini"
    checker: str | None = None          # answers from the gold excerpts; default: the judge's model
    llm_checks: bool = True             # False: deterministic checks only (cheap)
    gen_attempts: int = 2               # a rejected generation gets one retry with the reason
    max_span_lines: int = 150           # longer spans are shown as windows around the lines that matter
    named_share: float = 0.5            # single-hop code questions that may name their symbol
    gen_temperature: float = 0.3
    gen_max_tokens: int = 2048          # reasoning models spend part of this on thinking
    check_max_tokens: int = 1024
    judge_max_tokens: int = 1024
    dedup_threshold: float = 0.9        # cosine similarity of question embeddings
    limit: int | None = None            # only N sample items, round-robin across strata (smoke runs)

    def __post_init__(self):
        for role in ("generator", "judge", "checker"):
            value = getattr(self, role)
            if value is not None:
                setattr(self, role, str(parse_spec(value)))
        if self.checker is None:
            self.checker = self.judge
        if not 0 <= self.named_share <= 1:
            raise ValueError("named_share must be between 0 and 1")
        if self.gen_attempts < 1:
            raise ValueError("gen_attempts must be at least 1")

    def to_dict(self):
        return asdict(self)
