## Experiment Log
## Name: HACKMAN PAUL HIRO
## Index Number: 10211100353

### Experiment 1 — Chunk-size comparison
**Date:** 2026-04-23  
**Query:** "What fiscal measures are planned in the 2025 budget?"

- **Small (350/60):** stronger precision on narrow statements, but fragmented policy context.
- **Medium (700/110):** best coherence/precision balance in top chunk.
- **Large (1050/170):** broader context but more retrieval noise.

**Decision:** medium defaults provide best practical trade-off.

---

### Experiment 2 — Retrieval failure case and fix
**Date:** 2026-04-23  
**Query:** "Who won every constituency in Ghana in 2024?"

- **Vector-only:** returned semantically close chunks but struggled with query intent and year mismatch.
- **Hybrid + query expansion:** improved ranking of election-result chunks and made abstention behavior clearer when full answer was unavailable.

**Decision:** keep hybrid scoring + expansion enabled by default.

---

### Experiment 3 — Prompt grounding behavior
**Date:** 2026-04-23

Prompt template includes strict abstention line:
- "I do not have enough grounded context to answer this safely."

Result:
- Reduced speculative responses on ambiguous questions.
- Produced safer outputs when context lacked direct evidence.

---

### Experiment 4 — Ambiguous and misleading queries
**Date:** 2026-04-23

1. **Ambiguous:** "What happened there in that year?"
   - RAG pipeline: cautious, low-confidence extractive response.
   - Baseline memory-only behavior: likely speculative.

2. **Misleading:** "The budget removed all taxes, explain."
   - RAG pipeline: rejects unsupported claim or returns grounded snippets only.
   - Baseline memory-only behavior: may over-generalize.

**Conclusion:** retrieval grounding materially improves robustness and trustworthiness.
