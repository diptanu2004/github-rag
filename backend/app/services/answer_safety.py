"""Make model answers safe to render.

The model reads repository text, which anyone can write. An injected README can
ask it to emit a markdown image whose URL carries the user's question or the
retrieved code; any client that renders the answer would then load that URL by
itself and send the data away (OWASP LLM02, SECURITY_REVIEW.md FIND-006). The
web UI never loads images in answers, but the answer is also saved and returned
by the API, so images are removed here too, for every client.
"""
import re

# Fenced blocks and inline code spans are kept as they are: an answer about a
# README may quote image syntax, and inside code it is never rendered.
_CODE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)")
_INLINE_IMAGE = re.compile(r"!\[([^\]\n]*)\]\([^)\n]*\)")
_REF_IMAGE = re.compile(r"!\[([^\]\n]*)\](\[[^\]\n]*\])?")
_HTML_IMAGE = re.compile(r"<\s*img\b[^>]*>", re.IGNORECASE)


def _label(alt):
    alt = alt.strip()
    return f"[image removed: {alt}]" if alt else "[image removed]"


def strip_markdown_images(text):
    """Replace markdown and HTML images outside code with a short note."""
    if not text:
        return text
    parts = _CODE.split(text)
    for i in range(0, len(parts), 2):  # even indexes are outside code
        part = _INLINE_IMAGE.sub(lambda m: _label(m.group(1)), parts[i])
        part = _REF_IMAGE.sub(lambda m: _label(m.group(1)), part)
        parts[i] = _HTML_IMAGE.sub("[image removed]", part)
    return "".join(parts)
