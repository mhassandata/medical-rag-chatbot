"""Hybrid retriever (vector + BM25) built in-memory from the corpus.

Kept self-contained: it embeds the corpus with sentence-transformers, indexes
with FAISS, and blends dense + sparse scores so both meaning and exact terms
are matched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from config import settings
from ingest import Chunk


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        from sentence_transformers import SentenceTransformer
        import faiss

        self.chunks = chunks
        self.model = SentenceTransformer(settings.embed_model)
        emb = self.model.encode(
            [c.text for c in chunks], normalize_embeddings=True
        ).astype("float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.bm25 = BM25Okapi([c.text.lower().split() for c in chunks])

    def retrieve(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        top_k = top_k or settings.top_k
        cand = min(settings.candidate_k, len(self.chunks))

        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        d_scores, d_idx = self.index.search(q, cand)
        dense = {int(i): float(s) for i, s in zip(d_idx[0], d_scores[0]) if i != -1}

        bm = self.bm25.get_scores(query.lower().split())
        sparse_idx = np.argsort(bm)[::-1][:cand]
        sparse = {int(i): float(bm[i]) for i in sparse_idx}

        ids = sorted(set(dense) | set(sparse))
        d_norm = dict(zip(ids, _minmax(np.array([dense.get(i, 0.0) for i in ids]))))
        s_norm = dict(zip(ids, _minmax(np.array([sparse.get(i, 0.0) for i in ids]))))

        a = settings.hybrid_alpha
        ranked = sorted(
            (
                Retrieved(self.chunks[i], a * d_norm[i] + (1 - a) * s_norm[i])
                for i in ids
            ),
            key=lambda r: r.score,
            reverse=True,
        )
        return ranked[:top_k]
