"""Configuration for the local medical RAG chatbot.

Domain-flavored (medical FAQ) but the architecture is general. Everything runs
locally; the only network call is to the Ollama runtime on localhost.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent
CORPUS_DIR = ROOT / "data"

DISCLAIMER = (
    "This is an educational demo over a small synthetic medical FAQ. "
    "It is NOT medical advice."
)


@dataclass(frozen=True)
class Settings:
    # Chunking
    chunk_size: int = 700
    chunk_overlap: int = 120

    # Embeddings
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Retrieval
    top_k: int = 4
    candidate_k: int = 15
    hybrid_alpha: float = 0.5          # 0 = BM25 only, 1 = vector only
    min_grounding_score: float = 0.18  # abstain below this

    # Generation
    llm_model: str = "llama3.2"
    temperature: float = 0.0


settings = Settings()
