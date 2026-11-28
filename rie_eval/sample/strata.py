"""Areas (folders) and strata (area x kind)."""
from __future__ import annotations

ROOT_AREA = "(root)"
MAX_AUTO_DEPTH = 5


def area_of(path, depth):
    """Folder of `path` cut to `depth` components; files directly in a
    shallower folder belong to that folder (`fastapi/routing.py` -> `fastapi`)."""
    dirs = path.split("/")[:-1]
    return "/".join(dirs[:depth]) if dirs else ROOT_AREA


def auto_depth(paths):
    """Smallest depth that splits the paths into more than one area: one level
    below a folder everything shares (`fastapi/` -> `fastapi/security`, ...)."""
    paths = list(paths)
    depth = 1
    while depth < MAX_AUTO_DEPTH and len({area_of(p, depth) for p in paths}) == 1 \
            and any(p.count("/") > depth for p in paths):
        depth += 1
    return depth


def doc_bucket(node):
    """Heading depth: `top` for the intro and level 1-2 sections, `deep` below."""
    return "top" if node.attrs.get("level", 0) <= 2 else "deep"


def stratum_key(pool, area, kind):
    return f"{pool}:{area}|{kind}"
