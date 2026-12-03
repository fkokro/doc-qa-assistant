"""Step 2 of RAG: find the chunks most similar to the question (semantic search)."""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.ingest import EMBED_MODEL, INDEX_DIR


class Retriever:
    def __init__(self, index_dir: Path = INDEX_DIR):
        if not (index_dir / "vectors.npy").exists():
            raise SystemExit("No index found. Run:  python -m rag.ingest")
        self.vectors = np.load(index_dir / "vectors.npy")
        self.chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        self.model = SentenceTransformer(EMBED_MODEL)

    def search(self, question: str, k: int = 4) -> list[dict]:
        q = self.model.encode([question], normalize_embeddings=True)[0]
        # Vectors are normalised, so a dot product IS cosine similarity.
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]
