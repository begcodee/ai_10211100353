## Architecture and System Design
## Name: HACKMAN PAUL HIRO
## Index Number: 10211100353

```mermaid
flowchart TD
    A[User question] --> B[Query expansion]
    B --> C[Embed query with all-MiniLM-L6-v2]
    C --> D[Vector scoring against NumPy matrix]
    A --> E[Keyword overlap scoring]
    D --> F[Hybrid score combiner]
    E --> F
    F --> G[Top-k chunk selector]
    G --> H[Prompt builder with abstention rule]
    H --> I{HF token?}
    I -- Yes --> J[Hugging Face generation API]
    I -- No/Failure --> K[Deterministic extractive fallback]
    J --> L[Answer + retrieval evidence + full prompt in UI]
    K --> L
```

## Components

1. **Data ingestion + cleaning**
   - CSV fetched at runtime and cleaned manually (header cleanup, dedupe, whitespace trim, numeric fill)
   - PDF loaded from local cache or downloaded, then extracted per page

2. **Chunking layer**
   - Manual, overlapping character chunking
   - Applied uniformly to CSV row text and PDF page text

3. **Embedding + index layer**
   - SentenceTransformer for vectorization
   - Embeddings stored in memory as NumPy matrix

4. **Retrieval layer**
   - Cosine similarity via dot product on normalized vectors
   - Keyword overlap function
   - Weighted hybrid score with configurable `alpha`

5. **Prompt + generation layer**
   - Prompt contains strict grounding instruction
   - Context trimmed by character budget
   - Generation route: HF API or deterministic fallback

6. **Evaluation + transparency layer (UI)**
   - Chunk-size comparison table (small/medium/large)
   - Failure-case retrieval comparison
   - RAG vs baseline behavior table
   - Full prompt visibility

## Design rationale

- Mixed-format corpus (table + policy text) needs custom preprocessing.
- Manual chunking and retrieval provide auditability for grading.
- Hybrid scoring addresses semantic misses from vector-only retrieval.
- Deterministic fallback keeps the system functional even without API credentials.
