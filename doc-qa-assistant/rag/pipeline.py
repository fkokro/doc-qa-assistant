"""Step 3 of RAG: put the retrieved chunks into a prompt and ask the LLM to answer from them only.

Run a quick test:  python -m rag.pipeline "What is this document about?"
"""
import sys

from rag.llm import generate
from rag.retriever import Retriever

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions using ONLY the provided context. "
    "Cite sources inline like [1], [2] using the numbers of the context passages. "
    "If the context does not contain the answer, say: \"I don't know based on these documents.\" "
    "Never invent facts."
)

MIN_SCORE = 0.25  # guardrail: if nothing is even loosely relevant, don't call the LLM at all


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {h['source']}, page {h['page']})\n{h['text']}" for i, h in enumerate(hits, 1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def answer(question: str, retriever: Retriever, k: int = 4) -> dict:
    hits = retriever.search(question, k=k)
    if not hits or hits[0]["score"] < MIN_SCORE:
        return {"answer": "I don't know based on these documents.", "sources": hits}
    return {"answer": generate(build_prompt(question, hits), system=SYSTEM_PROMPT), "sources": hits}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is this document about?"
    result = answer(q, Retriever())
    print(result["answer"], "\n\nSources:")
    for i, s in enumerate(result["sources"], 1):
        print(f"  [{i}] {s['source']} p{s['page']}  score={s['score']:.2f}")
