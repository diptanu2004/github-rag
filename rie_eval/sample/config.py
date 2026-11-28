"""Sampler settings. Every field ends up in the manifest, so a sample can be rebuilt exactly."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass
class SampleConfig:
    n: int                              # total items, before overdraw
    seed: int = 0
    doc_share: float = 0.25             # share of N from docs
    hop_share: float = 0.3              # share of code (and of doc) items that are two-hop
    include: tuple = ()                 # path globs (fnmatch, `*` crosses folders); empty = everything
    exclude: tuple = ()
    doc_include: tuple = ()             # extra filter for doc files, e.g. ("docs/en/*",)
    min_loc: int = 4
    max_loc: int = 150                  # functions and methods
    max_class_loc: int = 300
    min_doc_chars: int = 200
    max_doc_lines: int = 200
    private_weight: float = 0.5
    max_per_node: int = 2               # a node appears in at most this many items
    max_per_file: int | None = None     # items anchored in one file; default max(2, 5% of N)
    overdraw: float = 1.5               # picks per quota slot, the rest kept as backups
    area_depth: int | None = None       # folder depth of an area; default: automatic
    same_file_penalty: float = 0.2      # weight factor per earlier pick in the same file (0.2: measured, see plan)
    neighbour_penalty: float = 0.6      # weight factor per picked graph neighbour

    def __post_init__(self):
        if self.n < 1:
            raise ValueError("n must be at least 1")
        for name in ("doc_share", "hop_share"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.overdraw < 1:
            raise ValueError("overdraw must be at least 1")
        if self.max_per_node < 1:
            raise ValueError("max_per_node must be at least 1")
        for name in ("include", "exclude", "doc_include"):
            value = getattr(self, name)
            setattr(self, name, (value,) if isinstance(value, str) else tuple(value or ()))

    @property
    def file_cap(self):
        return self.max_per_file or max(2, math.ceil(0.05 * self.n))

    def to_dict(self):
        d = asdict(self)
        for name in ("include", "exclude", "doc_include"):
            d[name] = list(d[name])
        d["file_cap"] = self.file_cap
        return d
