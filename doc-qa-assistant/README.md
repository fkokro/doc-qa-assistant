# Document Q&A Assistant (RAG)

Ask questions about your own documents and get answers **with citations**. Built with free tools:
local embeddings (sentence-transformers on PyTorch), Gemini via its free API tier, a NumPy vector
index, a Streamlit UI and an evaluation script.

```
 docs/ (PDF, TXT, MD)
      │  rag/ingest.py: load → chunk (800 chars, 150 overlap) → embed (MiniLM, 384-d)
      ▼
 index/ (vectors.npy + chunks.json)
      │  rag/retriever.py: embed question → cosine similarity → top-k chunks
      ▼
 rag/pipeline.py: grounded prompt + "answer only from context, cite [n], else say I don't know"
      │  rag/llm.py: Gemini
      ▼
 app.py (Streamlit chat UI with sources)      eval/evaluate.py (hit@k, groundedness, refusals)
```

## Setup (Git Bash in VS Code, Windows)

```bash
cd doc-qa-assistant
python -m venv .venv
source .venv/Scripts/activate          # your prompt should now start with (.venv)
pip install -r requirements.txt         # first install takes a few minutes (PyTorch)
cp .env.example .env                    # then open .env and paste your free key
```

Get a free Gemini key at https://aistudio.google.com/apikey (you already use AI Studio).

## Run it

```bash
python -m rag.ingest                                  # build the index from docs/
python -m rag.pipeline "What does fairness mean?"     # quick test in the terminal
streamlit run app.py                                  # open the web app
python -m eval.evaluate                               # measure quality
```

To use your own documents, drop PDFs into `docs/`, re-run `python -m rag.ingest`, and update
`eval/questions.json` with 5–10 questions you know the answers to.

## Design decisions (why, not just what)

| Choice | Why | What I'd do at scale |
|---|---|---|
| Local MiniLM embeddings | Free, fast on CPU, no data leaves the machine | Larger/domain embedding model; benchmark on our eval set |
| NumPy cosine search | 100% transparent; fine for thousands of chunks | FAISS, Chroma, pgvector or a managed vector DB |
| 800-char chunks, 150 overlap | Big enough for context, small enough for precise retrieval | Tune chunk size against hit@k |
| Similarity threshold + "I don't know" prompt | Reduces hallucination on out-of-scope questions | Add reranker, query rewriting |
| LLM-as-judge groundedness | Cheap automatic check, like back-testing a model | Human-labelled set, RAGAS-style metrics, monitoring dashboards |
| Thin `llm.py` wrapper | Swap Gemini for OpenAI/Azure/local model in one file | Add retries, rate limiting, cost/latency logging |

## Ideas to extend (if you have time)
- Add conversation memory (send the last few turns with the question)
- Add a reranker (cross-encoder) and compare hit@k before/after
- Containerise with Docker / deploy to Streamlit Community Cloud
