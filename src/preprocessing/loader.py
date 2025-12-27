from pathlib import Path
from typing import List
from schemas.document import LoadedDocument
import re
from pypdf import PdfReader

from preprocessing.chunker import TextChunker, clean_text
from schemas.chunks import TextChunk

def load_txt(path: Path) -> LoadedDocument:
    text = path.read_text(encoding="utf-8")
    return text, path.name

def load_md(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8")
    text = re.sub(r"#|`|\*", "", raw)
    return text, path.name


def load_pdf(path: Path) -> LoadedDocument:
    reader = PdfReader(path)
    pages = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)

    full_text = "\n".join(pages)
    return full_text, path.name


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

def load_and_chunk_documents(
    data_dir: str,
    chunker: TextChunker
) -> List[TextChunk]:

    all_chunks: List[TextChunk] = []

    for path in Path(data_dir).iterdir():
        if path.suffix not in SUPPORTED_EXTENSIONS:
            continue

        if path.suffix == ".txt":
            text, source = load_txt(path)
        elif path.suffix == ".md":
            text, source = load_md(path)
        elif path.suffix == ".pdf":
            text, source = load_pdf(path)
        else:
            continue

        text = clean_text(text)
        chunks = chunker.chunk_text(text=text, source=source)
        all_chunks.extend(chunks)

    return all_chunks

def load_and_chunk_file(
    file_path: Path,
    chunker: TextChunker
) -> List[TextChunk]:

    if file_path.suffix not in SUPPORTED_EXTENSIONS:
        return []

    if file_path.suffix == ".txt":
        text, source = load_txt(file_path)
    elif file_path.suffix == ".md":
        text, source = load_md(file_path)
    elif file_path.suffix == ".pdf":
        text, source = load_pdf(file_path)
    else:
        return []

    text = clean_text(text)
    return chunker.chunk_text(text=text, source=source)

