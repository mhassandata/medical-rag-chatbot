"""Tiny retrieval-evaluation harness.

Retrieval quality is where RAG systems are won or lost, so this measures it
directly with Hit@k and Mean Reciprocal Rank over a labelled question set.
Run it after changing chunking or `hybrid_alpha` to see the effect.

    python evaluate.py
"""
from __future__ import annotations

from ingest import load_corpus
from retriever import HybridRetriever

# (question, expected section that should be retrieved)
GOLD = [
    ("Do antibiotics work against the common cold?", "Antibiotic Use"),
    ("What are the symptoms of the flu?", "Seasonal Influenza"),
    ("How is high blood pressure usually managed?", "Hypertension"),
    ("What are the risk factors for type 2 diabetes?", "Type 2 Diabetes"),
    ("Should I stay hydrated when I have a fever?", "Hydration and Fever"),
    ("Why do some vaccines need a booster?", "Vaccination Basics"),
]


def evaluate(k: int = 3) -> None:
    retriever = HybridRetriever(load_corpus())
    hits, rr_total = 0, 0.0

    for question, expected in GOLD:
        ranked = retriever.retrieve(question, top_k=k)
        sections = [r.chunk.section for r in ranked]
        if expected in sections:
            hits += 1
            rr_total += 1.0 / (sections.index(expected) + 1)
        status = "OK " if expected in sections else "MISS"
        print(f"[{status}] {question}")
        print(f"        expected: {expected} | got: {sections}")

    n = len(GOLD)
    print("\n--- Retrieval metrics ---")
    print(f"Hit@{k}: {hits}/{n} = {hits / n:.2f}")
    print(f"MRR@{k}: {rr_total / n:.3f}")


if __name__ == "__main__":
    evaluate()
