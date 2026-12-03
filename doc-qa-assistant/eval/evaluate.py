"""Step 5: measure quality instead of eyeballing it.

Metrics
- Retrieval hit@k: did the expected document show up in the top-k retrieved chunks?
- Groundedness (LLM-as-judge): is every claim in the answer supported by the retrieved context? (1-5)
- Refusal accuracy: for out-of-scope questions (expected_source = null), did it say "I don't know"?

Run:  python -m eval.evaluate
"""
import json
import re
from pathlib import Path

from rag.llm import generate
from rag.pipeline import answer
from rag.retriever import Retriever

JUDGE_PROMPT = """You are grading a RAG system. Given CONTEXT and ANSWER, rate how well the ANSWER is
supported by the CONTEXT on a 1-5 scale (5 = every claim supported, 1 = mostly unsupported/hallucinated).
Reply with only the number.

CONTEXT:
{context}

ANSWER:
{answer}
"""


def main(k: int = 4) -> None:
    questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    retriever = Retriever()
    hits, grounded, refusals = [], [], []

    for item in questions:
        result = answer(item["question"], retriever, k=k)
        sources = {s["source"] for s in result["sources"]}
        refused = "don't know" in result["answer"].lower()

        if item["expected_source"] is None:
            refusals.append(refused)
            print(f"[out-of-scope] refused={refused} | {item['question']}")
            continue

        hit = item["expected_source"] in sources
        hits.append(hit)
        context = "\n\n".join(s["text"] for s in result["sources"])
        raw = generate(JUDGE_PROMPT.format(context=context, answer=result["answer"]), temperature=0)
        match = re.search(r"[1-5]", raw)
        score = int(match.group()) if match else None
        if score:
            grounded.append(score)
        print(f"hit@{k}={hit} grounded={score} | {item['question']}")

    print("\n=== Summary ===")
    if hits:
        print(f"Retrieval hit@{k}: {sum(hits)}/{len(hits)} = {sum(hits)/len(hits):.0%}")
    if grounded:
        print(f"Avg groundedness: {sum(grounded)/len(grounded):.2f} / 5")
    if refusals:
        print(f"Out-of-scope refusal rate: {sum(refusals)}/{len(refusals)}")


if __name__ == "__main__":
    main()
