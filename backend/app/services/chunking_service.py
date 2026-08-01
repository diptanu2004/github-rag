import os
import ast
from platform import node
import json

import langchain
from langchain_text_splitters import RecursiveCharacterTextSplitter

CODE_EXTENSIONS = {".py", ".js", ".java", ".cpp", ".c", ".rb", ".go", ".ts"}
DOC_EXTENSIONS = {".md", ".txt", ".rst", ".docx", ".pdf"}
NOTEBOOK_EXTENSIONS = {".ipynb"}

ALL_EXTENSIONS = CODE_EXTENSIONS.union(DOC_EXTENSIONS).union(NOTEBOOK_EXTENSIONS)

EXCLUDED_DIRS = {".git", "node_modules", "venv", "__pycache__", "dist", "build"}

def get_all_files(repo_path, subdirectory=""):
    files_list = []
    print(f"🔍 Scanning for files in: {repo_path} with subdirectory: {subdirectory}")

    if subdirectory:
        repo_path = os.path.join(repo_path, subdirectory)
    
    print(f"🔍 Scanning for files in: {repo_path}")

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]

        for file in files:
            if any(file.endswith(ext) for ext in ALL_EXTENSIONS):
                files_list.append(os.path.join(root, file))

    print("files detected\n")
    for file in files_list:
        print(file, "\n")

    return files_list

def chunk_code_file(file_path):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    chunks = []
    chunk_size = 300
    chunk_overlap = 60
    step = chunk_size - chunk_overlap

    lines = content.split('\n')

    for i in range(0, len(lines), step):
        end = min(i + chunk_size, len(lines))

        chunk = '\n'.join(lines[i:end])
        chunks.append({
            "content": chunk,
            "metadata": {
                "source": file_path,
                "filename": os.path.basename(file_path),
                "type": "code",
                "language": os.path.splitext(file_path)[1][1:],
                "start_line": i + 1,
                "end_line": end,
                "chunk_id": f"{file_path}_{i}_{end}"
            }
        })

    return chunks


def _add_fallback_chunk(chunks, lines, file_path, start_line):
    content = '\n'.join(lines).strip()

    if not content:
        return

    end_line = start_line + len(lines) - 1

    chunks.append({
        "content": content,
        "metadata": {
            "source": file_path,
            "filename": os.path.basename(file_path).lower(),
            "type": "code",
            "language": "python",
            "symbol": "global",
            "start_line": start_line,
            "end_line": end_line,
            "chunk_id": f"{file_path}_{start_line}_{end_line}"
        }
    })

def chunk_python_file(file_path):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    try:
        tree = ast.parse(content)
    except Exception:
        return chunk_code_file(file_path) 
    lines = content.split('\n')

    chunks = []

    covered_lines = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            start_line = node.lineno
            end_line = getattr(node, "end_lineno", start_line + 20)
            docstring = ast.get_docstring(node)

            docstring = docstring if docstring else ""

            chunk = '\n'.join(lines[start_line - 1:end_line])
            chunks.append({
                "content": chunk,
                "metadata": {
                    "source": file_path,
                    "type": "code",
                    "language": "python",
                    "symbol": node.name if hasattr(node, 'name') else 'module',
                    "filename": os.path.basename(file_path),
                    "start_line": start_line,
                    "end_line": end_line,
                    "docstring": docstring,
                    "chunk_id": f"{file_path}_{start_line}_{end_line}"
                }
            })

            covered_lines.update(range(start_line, end_line + 1))
        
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

    # last chunk
    if fallback_lines:
        _add_fallback_chunk(chunks, fallback_lines, file_path, fallback_start)
    
    if not chunks:
        chunks.append({
            "content": content,
            "metadata": {
                "source": file_path,
                "type": "code",
                "language": "python",
                "symbol": "full_file",
                "filename": os.path.basename(file_path).lower(),
                "start_line": 1,
                "end_line": len(lines),
                "docstring": "",
                "chunk_id": f"{file_path}_full",
                "is_fallback": True
            }
        })
    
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
            "filename": os.path.basename(file_path)
        }
    } for i, chunk in enumerate(chunks)]

def chunk_file(file_path):
    ext = os.path.splitext(file_path)[1]

    if ext in CODE_EXTENSIONS:
        if ext == ".py":
            return chunk_python_file(file_path)
        else:
            return chunk_code_file(file_path)
    elif ext in DOC_EXTENSIONS:
        return chunk_doc_file(file_path)
    elif ext == ".ipynb" or ext == ".jpynb":
        return chunk_notebook(file_path)
    else:
        return []
    


