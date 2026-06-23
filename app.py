"""Streamlit chat UI for the local medical RAG chatbot.

    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from config import settings, DISCLAIMER
from ingest import load_corpus
from retriever import HybridRetriever
from rag import answer


@st.cache_resource(show_spinner="Loading knowledge base and embeddings...")
def get_retriever() -> HybridRetriever:
    return HybridRetriever(load_corpus())


def main() -> None:
    st.set_page_config(page_title="Medical RAG Chatbot", page_icon="🩺")
    st.title("🩺 Medical RAG Chatbot (local)")
    st.caption(DISCLAIMER)

    retriever = get_retriever()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                st.caption("Sources: " + " | ".join(msg["citations"]))

    if prompt := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating..."):
                result = answer(retriever, prompt)
            st.markdown(result.text)
            if result.citations:
                st.caption("Sources: " + " | ".join(result.citations))
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.text,
                "citations": result.citations,
            }
        )

    with st.sidebar:
        st.subheader("Settings")
        st.write(f"**Model:** {settings.llm_model} (via Ollama)")
        st.write(f"**Embeddings:** {settings.embed_model.split('/')[-1]}")
        st.write(f"**Retrieval:** hybrid (vector + BM25), top-{settings.top_k}")
        st.write(
            f"**Grounding:** abstains below score {settings.min_grounding_score}"
        )


if __name__ == "__main__":
    main()
