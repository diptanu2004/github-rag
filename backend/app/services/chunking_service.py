import os
import ast
from platform import node
import json

import langchain
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .path_safety import is_link, is_within, resolve_subdir

CODE_EXTENSIONS = {".py", ".js", ".java", ".cpp", ".c", ".rb", ".go", ".ts"}
DOC_EXTENSIONS = {".md", ".txt", ".rst", ".docx", ".pdf"}
NOTEBOOK_EXTENSIONS = {".ipynb"}

ALL_EXTENSIONS = CODE_EXTENSIONS.union(DOC_EXTENSIONS).union(NOTEBOOK_EXTENSIONS)

EXCLUDED_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build", ".agent", ".agents", "artifacts"}

def get_all_files(repo_path, subdirectory=""):
    """Indexable files under repo_path/subdirectory.

    Symlinks and junctions are skipped, and every file must resolve inside
    repo_path, so neither the subdirectory nor repo content can pull in files
    from elsewhere on the server.
    """
    files_list = []
    scan_root = resolve_subdir(repo_path, subdirectory)

    print(f"🔍 Scanning for files in: {scan_root}")

    for root, dirs, files in os.walk(scan_root):
        dirs[:] = [
            d for d in dirs
            if d not in EXCLUDED_DIRS and not is_link(os.path.join(root, d))
        ]

        for file in files:
            if not any(file.endswith(ext) for ext in ALL_EXTENSIONS):
                continue
            path = os.path.join(root, file)
            if is_link(path) or not os.path.isfile(path) or not is_within(repo_path, path):
                print(f"⚠️ Skipping link or out-of-repo file: {path}")
                continue
            files_list.append(path)

    print("files detected\n")
    for file in files_list:
        print(file, "\n")

    return files_list

MAX_CHUNK_CHARS = 4000
MAX_CHUNK_CHARS_OVERFLOW_OVERLAP = 5


def _split_oversized(content, start_line, max_chars=MAX_CHUNK_CHARS):
    """Split a chunk that is too large for the model window into line windows.

    Yields (text, start_line, end_line). A single class or generated function can
    run to thousands of lines; one such chunk alone exceeds the serving model's
    context, so nothing is allowed past this gate unsplit.
    """
    if len(content) <= max_chars:
        yield content, start_line, start_line + content.count('\n')
        return

    lines = content.split('\n')
    buf = []
    buf_chars = 0
    offset = 0

    for i, line in enumerate(lines):
        cost = len(line) + 1

        # Flush *before* going over the cap, so no emitted part exceeds it.
        # (A single line longer than max_chars still goes out whole - splitting
        # mid-line would corrupt the code; the generation budget guards that.)
        if buf and buf_chars + cost > max_chars:
            yield '\n'.join(buf), start_line + offset, start_line + offset + len(buf) - 1

            overlap = min(MAX_CHUNK_CHARS_OVERFLOW_OVERLAP, len(buf) - 1)
            if overlap > 0:
                buf = buf[-overlap:]
                offset = i - overlap
            else:
                buf = []
                offset = i
            buf_chars = sum(len(l) + 1 for l in buf)

        buf.append(line)
        buf_chars += cost

    if buf and '\n'.join(buf).strip():
        yield '\n'.join(buf), start_line + offset, start_line + offset + len(buf) - 1


def _emit(chunks, content, file_path, start_line, symbol, language, docstring="", extra=None, prefix=""):
    """Append one logical unit, splitting it if it exceeds the chunk cap.

    start_line is the file line of content's first line; start_line/end_line in
    the metadata always describe real file lines. prefix is context text (e.g. the
    enclosing class signature) added to every part's text but not counted in
    those line numbers, since those lines are not at that place in the file.
    """
    stripped = content.lstrip('\n')
    if not stripped.strip():
        return

    # Leading blank lines are dropped from the text, so move start_line past them.
    start_line += len(content) - len(stripped)
    content = stripped.rstrip('\n')

    parts = list(_split_oversized(content, start_line, max_chars=MAX_CHUNK_CHARS - len(prefix)))

    for part_no, (text, first, last) in enumerate(parts):
        text = prefix + text
        metadata = {
            "source": file_path,
            "filename": os.path.basename(file_path).lower(),
            "type": "code",
            "language": language,
            "symbol": symbol if len(parts) == 1 else f"{symbol}#{part_no + 1}",
            "start_line": first,
            "end_line": last,
            "docstring": docstring if part_no == 0 else "",
            "chunk_id": f"{file_path}_{first}_{last}",
        }

        if len(parts) > 1:
            metadata["is_split"] = True
            metadata["split_part"] = part_no + 1
            metadata["split_total"] = len(parts)

        if extra:
            metadata.update(extra)

        chunks.append({"content": text, "metadata": metadata})


def chunk_code_file(file_path):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    chunks = []
    chunk_size = 60
    chunk_overlap = 10
    step = chunk_size - chunk_overlap

    lines = content.split('\n')
    language = os.path.splitext(file_path)[1][1:]

    for i in range(0, len(lines), step):
        end = min(i + chunk_size, len(lines))

        _emit(
            chunks,
            '\n'.join(lines[i:end]),
            file_path,
            i + 1,
            symbol="lines",
            language=language,
        )

        if end == len(lines):
            break

    return chunks


def _add_fallback_chunk(chunks, lines, file_path, start_line):
    _emit(chunks, '\n'.join(lines), file_path, start_line, symbol="global", language="python")


def _node_start(node):
    """Start line including decorators, so the chunk carries @app.get(...) etc."""
    decorators = getattr(node, "decorator_list", []) or []
    return min([node.lineno] + [d.lineno for d in decorators])


def _class_header(node, lines):
    """The class signature, docstring and class-level attributes, without methods."""
    methods = [b for b in node.body if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))]
    first_method_line = min([_node_start(m) for m in methods], default=None)
    end = (first_method_line - 1) if first_method_line else getattr(node, "end_lineno", node.lineno)
    start = _node_start(node)
    return '\n'.join(lines[start - 1:end]), start, end


def chunk_python_file(file_path):
    """Chunk a Python file one logical unit at a time.

    Walks `tree.body` rather than `ast.walk`: `ast.walk` yields a class *and*
    every method nested inside it, which indexed the whole class body as a
    single chunk (thousands of lines) on top of indexing each method again.
    Here a class contributes a header chunk plus one chunk per method, each
    prefixed with its class context so the snippet stands on its own.
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    try:
        tree = ast.parse(content)
    except Exception:
        return chunk_code_file(file_path)

    lines = content.split('\n')
    chunks = []
    covered_lines = set()

    def cover(start, end):
        covered_lines.update(range(start, end + 1))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = _node_start(node)
            end = getattr(node, "end_lineno", start)

            _emit(
                chunks,
                '\n'.join(lines[start - 1:end]),
                file_path,
                start,
                symbol=node.name,
                language="python",
                docstring=ast.get_docstring(node) or "",
            )
            cover(start, end)

        elif isinstance(node, ast.ClassDef):
            class_start = _node_start(node)
            class_end = getattr(node, "end_lineno", class_start)

            header, h_start, h_end = _class_header(node, lines)
            _emit(
                chunks,
                header,
                file_path,
                h_start,
                symbol=node.name,
                language="python",
                docstring=ast.get_docstring(node) or "",
                extra={"is_class_header": True},
            )
            cover(h_start, h_end)

            class_line = lines[node.lineno - 1].strip()

            for member in node.body:
                if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue

                m_start = _node_start(member)
                m_end = getattr(member, "end_lineno", m_start)
                body = '\n'.join(lines[m_start - 1:m_end])

                _emit(
                    chunks,
                    body,
                    file_path,
                    m_start,
                    symbol=f"{node.name}.{member.name}",
                    language="python",
                    docstring=ast.get_docstring(member) or "",
                    extra={"class_name": node.name},
                    prefix=f"{class_line}\n    ...\n",
                )
                cover(m_start, m_end)

            cover(class_start, class_start)

    # Everything the AST pass did not cover: imports, constants, module docstring.
    fallback_lines = []
    fallback_start = None

    for i, line in enumerate(lines, start=1):
        if i not in covered_lines:
            if fallback_start is None:
                fallback_start = i
            fallback_lines.append(line)
        else:
            if fallback_lines:
                _add_fallback_chunk(chunks, fallback_lines, file_path, fallback_start)
                fallback_lines = []
                fallback_start = None

    if fallback_lines:
        _add_fallback_chunk(chunks, fallback_lines, file_path, fallback_start)

    if not chunks:
        _emit(chunks, content, file_path, 1, symbol="full_file", language="python",
              extra={"is_fallback": True})

    print(f"{os.path.basename(file_path)} → {len(chunks)} chunks")

    return chunks


import json
import os
import ast


def chunk_notebook(file_path):
    print(f"📓 Chunking notebook: {file_path}")

    chunks = []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
    except Exception as e:
        print(f"❌ Failed to load notebook: {e}")
        return []

    cells = nb.get("cells", [])

    for i, cell in enumerate(cells):
        cell_type = cell.get("cell_type", "unknown")
        source = cell.get("source", "")

        if isinstance(source, list):
            content = "".join(source)
        elif isinstance(source, str):
            content = source
        else:
            content = ""

        content = content.strip()

        print(f"🔹 Cell {i} | type={cell_type} | len={len(content)}")

        if not content:
            continue

        filename = os.path.basename(file_path).lower()

        if cell_type == "code":
            try:
                tree = ast.parse(content)

                found_symbol = False

                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                        start = node.lineno
                        end = node.end_lineno

                        lines = content.split("\n")
                        chunk = "\n".join(lines[start - 1:end])

                        chunks.append({
                            "content": chunk,
                            "metadata": {
                                "filename": filename,
                                "type": "code",
                                "language": "python",
                                "cell_id": i,
                                "symbol": getattr(node, "name", "unknown"),
                                "chunk_id": f"{file_path}_{i}_{start}_{end}",
                                "is_notebook": True
                            }
                        })

                        found_symbol = True

                if not found_symbol:
                    chunks.append({
                        "content": content,
                        "metadata": {
                            "filename": filename,
                            "type": "code",
                            "language": "python",
                            "cell_id": i,
                            "symbol": "cell",
                            "chunk_id": f"{file_path}_{i}",
                            "is_notebook": True
                        }
                    })

            except Exception as e:
                print(f"⚠️ AST failed in cell {i}: {e}")

                chunks.append({
                    "content": content,
                    "metadata": {
                        "filename": filename,
                        "type": "code",
                        "language": "python",
                        "cell_id": i,
                        "symbol": "cell",
                        "chunk_id": f"{file_path}_{i}",
                        "is_notebook": True
                    }
                })

        elif cell_type == "markdown":
            chunks.append({
                "content": content,
                "metadata": {
                    "filename": filename,
                    "type": "doc",
                    "language": "markdown",
                    "cell_id": i,
                    "chunk_id": f"{file_path}_{i}",
                    "is_notebook": True
                }
            })

        else:
            chunks.append({
                "content": content,
                "metadata": {
                    "filename": filename,
                    "type": "doc",
                    "language": "text",
                    "cell_id": i,
                    "chunk_id": f"{file_path}_{i}",
                    "is_notebook": True
                }
            })

    print(f"✅ Extracted {len(chunks)} chunks from notebook")
    return chunks
        
    

def chunk_doc_file(file_path):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = text_splitter.create_documents([content])

    return [{
        "content": chunk.page_content,
        "metadata": {
            "source": file_path,
            "type": "doc",
            "language": os.path.splitext(file_path)[1][1:],
            "chunk_id": f"{file_path}_{i}",
            "is_readme": "readme" in file_path.lower(),
            "filename": os.path.basename(file_path).lower()
        }
    } for i, chunk in enumerate(chunks)]


def enforce_chunk_cap(chunks, max_chars=MAX_CHUNK_CHARS):
    """Last line of defence: no chunk leaves the chunker over the size cap.

    The AST path already splits as it emits, but notebook cells and doc
    splitters can still produce a chunk larger than the model window.
    """
    capped = []

    for chunk in chunks:
        content = chunk.get("content", "")

        if len(content) <= max_chars:
            capped.append(chunk)
            continue

        base_meta = chunk.get("metadata", {})
        start_line = base_meta.get("start_line", 1)

        for part_no, (text, first, last) in enumerate(_split_oversized(content, start_line, max_chars)):
            metadata = dict(base_meta)
            metadata["start_line"] = first
            metadata["end_line"] = last
            metadata["is_split"] = True
            metadata["split_part"] = part_no + 1
            metadata["chunk_id"] = f"{base_meta.get('chunk_id', 'chunk')}_p{part_no + 1}"
            capped.append({"content": text, "metadata": metadata})

    return capped


def chunk_file(file_path):
    ext = os.path.splitext(file_path)[1]

    if ext in CODE_EXTENSIONS:
        if ext == ".py":
            chunks = chunk_python_file(file_path)
        else:
            chunks = chunk_code_file(file_path)
    elif ext in DOC_EXTENSIONS:
        chunks = chunk_doc_file(file_path)
    elif ext == ".ipynb" or ext == ".jpynb":
        chunks = chunk_notebook(file_path)
    else:
        return []

    return enforce_chunk_cap(chunks)
    


