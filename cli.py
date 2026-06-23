"""Headless CLI — useful for testing without the Streamlit UI.

    python cli.py "Do antibiotics treat the common cold?"
    python cli.py            # interactive loop
"""
from __future__ import annotations

import sys

from ingest import load_corpus
from retriever import HybridRetriever
from rag import answer


def _print(result) -> None:
    print("\n" + result.text)
    if result.citations:
        print("Sources: " + " | ".join(result.citations))
    print()


def main() -> None:
    print("Loading knowledge base...")
    retriever = HybridRetriever(load_corpus())

    if len(sys.argv) > 1:
        _print(answer(retriever, " ".join(sys.argv[1:])))
        return

    print("Medical RAG chatbot. Type a question, or 'exit'.\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            _print(answer(retriever, q))


if __name__ == "__main__":
    main()
