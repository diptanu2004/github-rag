"""Keep indexing inside the cloned repo.

Everything the indexer reads must resolve (after following symlinks and
junctions) to a path under the repo's clone folder. User input (`subdir`) and
repo content (symlinks) are both untrusted. See SECURITY_REVIEW.md FIND-001/002.
"""
import os
import re

REPO_ID_RE = re.compile(r"[0-9a-f]{10}")


class UnsafePathError(ValueError):
    """A path from user input or repo content points outside the repo."""


def _real(path):
    return os.path.normcase(os.path.realpath(path))


def is_within(root, path):
    """True if `path` resolves to `root` or somewhere under it."""
    real_root, real_path = _real(root), _real(path)
    try:
        return os.path.commonpath([real_root, real_path]) == real_root
    except ValueError:  # different drives on Windows
        return False


def is_link(path):
    """Symlink, or a Windows junction (which os.path.islink doesn't report)."""
    return os.path.islink(path) or os.path.isjunction(path)


def normalize_subdir(subdir):
    """Validate a user-supplied subdirectory and return it in canonical form.

    Rejects absolute paths, drive letters and any `..` segment rather than
    trying to repair them. Returns "" for "no subdirectory".
    """
    subdir = (subdir or "").strip().replace("\\", "/")
    if not subdir:
        return ""

    if subdir.startswith("/") or os.path.isabs(subdir) or os.path.splitdrive(subdir)[0]:
        raise UnsafePathError("subdir must be a relative path inside the repo")

    parts = [p for p in subdir.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise UnsafePathError("subdir must not contain '..'")
    if any(":" in p for p in parts):  # Windows drive-relative or ADS paths
        raise UnsafePathError("subdir must not contain ':'")

    return "/".join(parts)


def resolve_subdir(repo_root, subdir):
    """Absolute path of `subdir` inside `repo_root`, checked after resolving links."""
    subdir = normalize_subdir(subdir)
    target = os.path.join(repo_root, *subdir.split("/")) if subdir else repo_root

    if not is_within(repo_root, target):
        raise UnsafePathError("subdir resolves outside the repo")
    if not os.path.isdir(target):
        raise UnsafePathError(f"subdir {subdir!r} does not exist in the repo")
    return target


def check_repo_id(repo_id):
    """repo_id names a folder on disk, so only accept the md5 form we generate."""
    if not isinstance(repo_id, str) or not REPO_ID_RE.fullmatch(repo_id):
        raise UnsafePathError("invalid repo_id")
    return repo_id
