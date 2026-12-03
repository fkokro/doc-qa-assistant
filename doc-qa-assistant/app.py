"""Step 4: a simple web UI.  Run:  streamlit run app.py"""
import streamlit as st

from rag.pipeline import answer
from rag.retriever import Retriever

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄")
st.title("📄 Document Q&A Assistant")
st.caption("Retrieval-Augmented Generation: local embeddings + Gemini, answers cited from your documents.")


@st.cache_resource  # load the embedding model and index once, not on every question
def get_retriever():
    return Retriever()


retriever = get_retriever()
k = st.sidebar.slider("Passages to retrieve (k)", 1, 8, 4)

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    st.chat_message("user").write(turn["q"])
    st.chat_message("assistant").write(turn["a"])

if question := st.chat_input("Ask a question about your documents"):
    st.chat_message("user").write(question)
    with st.spinner("Searching and thinking..."):
        result = answer(question, retriever, k=k)
    with st.chat_message("assistant"):
        st.write(result["answer"])
        with st.expander("Sources used"):
            for i, s in enumerate(result["sources"], 1):
                st.markdown(f"**[{i}] {s['source']} – page {s['page']}** (similarity {s['score']:.2f})")
                st.caption(s["text"][:500] + ("…" if len(s["text"]) > 500 else ""))
    st.session_state.history.append({"q": question, "a": result["answer"]})
