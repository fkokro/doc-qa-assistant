"""Step 1 of RAG: load documents, split them into chunks, embed the chunks, save an index.

Run:  python -m rag.ingest
"""
import json
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("docs")
INDEX_DIR = Path("index")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, free, 384-dim vectors
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # overlap so a sentence cut at a boundary still appears whole somewhere


def load_documents(docs_dir: Path = DOCS_DIR) -> list[dict]:
    """Return [{'source': filename, 'page': n, 'text': ...}] for every PDF/TXT/MD file."""
    docs = []
    for path in sorted(docs_dir.glob("*")):
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"source": path.name, "page": i, "text": text})
        elif path.suffix.lower() in {".txt", ".md"}:
            docs.append({"source": path.name, "page": 1, "text": path.read_text(encoding="utf-8")})
    return docs


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple sliding-window chunker on characters, trying to end chunks at whitespace."""
    text = " ".join(text.split())  # normalise whitespace
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def build_index() -> None:
    docs = load_documents()
    if not docs:
        raise SystemExit(f"No .pdf/.txt/.md files found in {DOCS_DIR.resolve()}")

    chunks = []
    for doc in docs:
        for j, piece in enumerate(chunk_text(doc["text"])):
            chunks.append({"id": f"{doc['source']}-p{doc['page']}-c{j}",
                           "source": doc["source"], "page": doc["page"], "text": piece})

    print(f"Loaded {len(docs)} pages/files -> {len(chunks)} chunks. Embedding...")
    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                           show_progress_bar=True, batch_size=32)

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors.astype("float32"))
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, indent=1), encoding="utf-8")
    print(f"Saved index to {INDEX_DIR}/ ({vectors.shape[0]} vectors x {vectors.shape[1]} dims)")


if __name__ == "__main__":
    build_index()
