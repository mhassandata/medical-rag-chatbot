# Medical RAG Chatbot (local)

> A grounded question-answering chatbot over a medical knowledge base, running
> **fully locally** with a local LLM (via Ollama). It answers **only** from its
> knowledge base, **cites the section** it used, and **refuses to guess** when
> the answer isn't there.

This is a reference implementation showing how to keep a domain chatbot
trustworthy: **hybrid retrieval** (vector + BM25), a strict **grounding prompt**,
a retrieval-confidence **abstain threshold**, **inline citations**, and a small
**retrieval-evaluation harness** so quality is measured, not assumed.

> ⚕️ **Disclaimer:** This runs over a small **synthetic** medical FAQ for
> demonstration only. It is **not medical advice** and not built on any patient
> or client data. It is my open-source reference project for grounded RAG.

---

## Why it's built this way

| Goal | How |
|---|---|
| No hallucinated medical claims | Grounding prompt: answer only from context, else refuse |
| Refuse out-of-scope questions | Abstain when top retrieval score is too low |
| Match meaning *and* exact terms | Hybrid BM25 + vector retrieval |
| Trustable answers | Every answer cites its source section |
| Prove retrieval works | `evaluate.py` reports Hit@k and MRR |
| Private / offline | Embeddings + LLM both run locally |

## Architecture

```
data/*.md ─▶ ingest.py ─▶ section-aware chunks
                              │
                              ▼
                       retriever.py  (FAISS vector + BM25 hybrid)
                              │
question ────────────────────┤
                              ▼
                          rag.py  ─▶  local LLM (Ollama)  ─▶  grounded + cited answer
              (grounding prompt + abstain on low confidence)
                              │
                         app.py (Streamlit chat)  /  cli.py
```

## Setup

```bash
pip install -r requirements.txt

# local LLM
# install Ollama from https://ollama.com
ollama pull llama3.2
```

## Run

```bash
# Chat UI
streamlit run app.py

# Or headless
python cli.py "Do antibiotics treat the common cold?"

# Or interactive CLI
python cli.py
```

Example:
```
> Do antibiotics treat the common cold?
Antibiotics treat bacterial infections, not viral ones such as the common cold
[Antibiotic Use].
Sources: medical_faq.md — Antibiotic Use

> What's a good stock to buy?
I don't have information on that in my knowledge base. Please consult a qualified
healthcare professional.
```

## Evaluate retrieval

```bash
python evaluate.py
```
Reports Hit@k and Mean Reciprocal Rank over a labelled question set. Use it to
compare chunking strategies or tune `hybrid_alpha` in `config.py`.

## Project layout

```
config.py     settings (chunking, retrieval, model, thresholds)
ingest.py     load markdown KB, section-aware chunking
retriever.py  hybrid vector + BM25 retrieval
rag.py        grounding prompt, citations, abstain logic
app.py        Streamlit chat UI
cli.py        headless / interactive CLI
evaluate.py   retrieval-quality harness (Hit@k, MRR)
data/         the knowledge base (swap in your own .md/.txt)
```

## Swap in your own knowledge base

Drop your own `.md` or `.txt` files into `data/` (organized with `#` headings for
clean citations) and restart. No code changes needed.

## License

MIT © Muhammad Hassan
