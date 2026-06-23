"""Grounded answer generation with citations and an abstain path.

This is the guardrail layer: the model is instructed to answer only from
retrieved context, cite the section, and refuse when the corpus doesn't cover
the question — the core of keeping a medical-domain bot from hallucinating.
"""
from __future__ import annotations

from dataclasses import dataclass

from config import settings, DISCLAIMER
from retriever import HybridRetriever, Retrieved

SYSTEM_PROMPT = (
    "You are a careful assistant answering ONLY from the provided medical FAQ "
    "context. Rules:\n"
    "1. Use only the CONTEXT. Never add outside medical knowledge.\n"
    "2. If the context does not answer the question, reply exactly: "
    "\"I don't have information on that in my knowledge base. Please consult a "
    "qualified healthcare professional.\"\n"
    "3. Cite the section you used as [section]. \n"
    "4. Be concise. Never give a diagnosis or dosage not explicitly in context."
)


@dataclass
class Answer:
    text: str
    citations: list[str]
    grounded: bool


def build_prompt(question: str, hits: list[Retrieved]) -> str:
    context = "\n\n---\n\n".join(
        f"[{h.chunk.section}]\n{h.chunk.text}" for h in hits
    )
    return (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer using only the context, with [section] citations."
    )


def answer(retriever: HybridRetriever, question: str) -> Answer:
    hits = retriever.retrieve(question)
    if not hits or hits[0].score < settings.min_grounding_score:
        return Answer(
            text=(
                "I don't have information on that in my knowledge base. "
                "Please consult a qualified healthcare professional."
            ),
            citations=[],
            grounded=False,
        )

    import ollama

    prompt = build_prompt(question, hits)
    resp = ollama.chat(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": settings.temperature},
    )
    text = resp["message"]["content"].strip()
    citations = sorted({f"{h.chunk.source} — {h.chunk.section}" for h in hits})
    return Answer(text=text, citations=citations, grounded=True)
