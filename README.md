## CS4241 Project Submission (2026)
## Name: HACKMAN PAUL HIRO
## Index Number: 10211100353
## Repository: ai_10211100353

This repository implements a **fully custom Retrieval-Augmented Generation (RAG) system** and a redesigned **Streamlit "RAG Transparency Studio" UI**.

The system is built to satisfy Parts A-G of the project rubric with explicit, inspectable components (no end-to-end frameworks such as LangChain/LlamaIndex).

---

## Part A — Cleaning & Preparing the Data

### Manual cleaning workflow
The CSV cleaner is coded by hand and performs:
- Header detection (finds likely header row from raw CSV lines)
- Header normalization (strips messy symbols/spaces)
- Whitespace trimming for all cells
- Numeric parsing and missing-number fill with `0.0`
- Duplicate-row removal using tuple signatures

For the PDF, text is extracted page-by-page and normalized with whitespace cleanup.

### Manual chunking (CSV + PDF)
Both sources are chunked using a hand-written overlapping slicer:
- fixed `chunk_size`
- fixed `overlap`
- deterministic stepping (`chunk_size - overlap`)

### Chunk-size experiment tool
The Streamlit **Experiments** tab compares **Small / Medium / Large** chunk settings side-by-side with top-hit scores and previews.

---

## Part B — Custom Search System

### Embeddings
- Model: `sentence-transformers/all-MiniLM-L6-v2`

### Storage
- Embeddings stored in-memory as **NumPy arrays**.

### Retrieval
- Query embedding vs all chunk vectors
- Cosine similarity from normalized vectors (`matrix @ query_vector`)
- Top-k ranking

### Enhancements
1. **Query expansion** with domain terms (budget/tax/election/inflation + generic car/vehicle example)
2. **Hybrid scoring**:

`final = alpha * vector_score + (1 - alpha) * keyword_overlap`

### Failure-case demonstration
The app includes a side-by-side comparison for:
- plain vector-only retrieval
- hybrid + expansion retrieval

---

## Part C — Prompting & Answer Generation

### Grounded prompt template
The prompt explicitly instructs the model to:
- answer only from retrieved context
- return a fixed abstention sentence when evidence is missing

### Context budget trimming
Selected chunks are trimmed to a configurable max-character budget in descending relevance order.

### Dual generation mode
- **If Hugging Face token is provided:** calls HF Inference API
- **If token absent or API fails:** deterministic extractive fallback selects the most query-overlapping sentence

---

## Part D — End-to-End Pipeline

Implemented flow:

**Question → Retrieve → Select chunks → Build prompt → Generate answer → Display evidence**

The UI exposes:
- retrieved chunk IDs
- vector/keyword/final scores
- full prompt text sent to generator

---

## Part E — Testing with Tricky Questions

The **Evaluation** tab includes:
- ambiguous query behavior checks
- misleading query behavior checks
- RAG behavior vs baseline "LLM-only" behavior summary table

---

## Part F — Architecture Documentation

See:
- `docs/ARCHITECTURE.md`
- `docs/EXPERIMENT_LOG.md`

These documents explain system flow, design rationale, and observed experiments.

---

## Part G — Innovation

The key innovation is a **domain-aware hybrid retrieval pipeline** that combines:
- semantic vector similarity
- lexical overlap
- automatic query expansion

Impact is measurable in the Experiments tab through failure-case comparisons.

---

## Run Instructions

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Deliverables
- App entry point: `app.py`
- Main UI + pipeline: `streamlit_files/rag_app.py`
- Architecture notes: `docs/ARCHITECTURE.md`
- Experiment log: `docs/EXPERIMENT_LOG.md`
- Delivery metadata template: `docs/DELIVERY.md`
