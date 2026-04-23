import csv
import io
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import requests
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

APP_TITLE = "RAG Transparency Studio"
NAME = "HACKMAN PAUL HIRO"
INDEX_NUMBER = "10211100353"

ELECTION_DATA_URL = (
    "https://raw.githubusercontent.com/GodwinDansoAcity/acitydataset/main/"
    "Ghana_Election_Result.csv"
)
BUDGET_PDF_URL = (
    "https://mofep.gov.gh/sites/default/files/budget-statements/"
    "2025-Budget-Statement-and-Economic-Policy_v4.pdf"
)

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)


@dataclass
class ChunkRecord:
    source: str
    section: str
    chunk_id: str
    text: str
    metadata: Dict[str, str]


@dataclass
class RetrievalHit:
    record: ChunkRecord
    vector_score: float
    keyword_score: float
    final_score: float


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def clean_header_cell(cell: str) -> str:
    value = normalize_text(cell).lower()
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return value or "unknown"


def parse_numeric_manual(value: str):
    raw = normalize_text(value).replace(",", "")
    if raw == "":
        return 0.0
    if re.fullmatch(r"-?\d+(\.\d+)?", raw):
        return float(raw)
    return value


def clean_csv_manual(raw_csv: str) -> List[Dict[str, object]]:
    reader = csv.reader(io.StringIO(raw_csv))
    rows = [row for row in reader if any(normalize_text(cell) for cell in row)]
    if not rows:
        return []

    header_index = 0
    for i, row in enumerate(rows):
        non_empty = sum(1 for cell in row if normalize_text(cell))
        if non_empty >= max(2, len(row) // 2):
            header_index = i
            break

    headers = [clean_header_cell(cell) for cell in rows[header_index]]
    seen = set()
    cleaned_rows: List[Dict[str, object]] = []

    for raw_row in rows[header_index + 1 :]:
        values = raw_row + [""] * max(0, len(headers) - len(raw_row))
        cleaned: Dict[str, object] = {}
        for i, key in enumerate(headers):
            value = normalize_text(values[i] if i < len(values) else "")
            converted = parse_numeric_manual(value)
            cleaned[key] = converted

        row_key = tuple(str(cleaned[h]) for h in headers)
        if row_key in seen:
            continue
        seen.add(row_key)
        cleaned_rows.append(cleaned)

    return cleaned_rows


def chunk_text_manual(text: str, chunk_size: int, overlap: int) -> List[str]:
    clean_text = normalize_text(text)
    if not clean_text:
        return []

    chunks: List[str] = []
    step = max(1, chunk_size - overlap)
    start = 0
    while start < len(clean_text):
        end = min(len(clean_text), start + chunk_size)
        chunks.append(clean_text[start:end])
        if end == len(clean_text):
            break
        start += step
    return chunks


@st.cache_resource(show_spinner=False)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@st.cache_data(show_spinner=False)
def load_election_rows() -> List[Dict[str, object]]:
    response = requests.get(ELECTION_DATA_URL, timeout=40)
    response.raise_for_status()
    return clean_csv_manual(response.text)


@st.cache_data(show_spinner=False)
def load_budget_pages() -> List[Tuple[int, str]]:
    local_path = os.path.join(DATA_DIR, "2025_budget_statement.pdf")
    if not os.path.exists(local_path):
        response = requests.get(BUDGET_PDF_URL, timeout=80)
        response.raise_for_status()
        with open(local_path, "wb") as out_file:
            out_file.write(response.content)

    reader = PdfReader(local_path)
    pages: List[Tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if text:
            pages.append((i, text))
    return pages


def expand_query(query: str) -> str:
    synonyms = {
        "car": ["vehicle", "automobile", "transport"],
        "budget": ["fiscal", "appropriation", "expenditure"],
        "tax": ["levy", "duty", "revenue"],
        "election": ["ballot", "votes", "constituency", "results"],
        "inflation": ["consumer prices", "cpi", "price increases"],
    }
    lower = query.lower()
    additions = []
    for key, values in synonyms.items():
        if key in lower:
            additions.extend(values)
    return query if not additions else f"{query} {' '.join(additions)}"


def keyword_overlap_score(query: str, doc_text: str) -> float:
    q_terms = set(re.findall(r"[a-zA-Z]{3,}", query.lower()))
    d_terms = set(re.findall(r"[a-zA-Z]{3,}", doc_text.lower()))
    if not q_terms:
        return 0.0
    return len(q_terms.intersection(d_terms)) / len(q_terms)


def build_records(chunk_size: int, overlap: int) -> List[ChunkRecord]:
    records: List[ChunkRecord] = []

    rows = load_election_rows()
    for row_idx, row in enumerate(rows):
        as_text = " | ".join(f"{k}: {v}" for k, v in row.items())
        for chunk_idx, chunk in enumerate(chunk_text_manual(as_text, chunk_size, overlap)):
            records.append(
                ChunkRecord(
                    source="Ghana_Election_Result.csv",
                    section=f"row-{row_idx}",
                    chunk_id=f"csv-{row_idx}-{chunk_idx}",
                    text=chunk,
                    metadata={"row": str(row_idx)},
                )
            )

    for page_num, page_text in load_budget_pages():
        for chunk_idx, chunk in enumerate(chunk_text_manual(page_text, chunk_size, overlap)):
            records.append(
                ChunkRecord(
                    source="2025 Budget Statement PDF",
                    section=f"page-{page_num}",
                    chunk_id=f"pdf-{page_num}-{chunk_idx}",
                    text=chunk,
                    metadata={"page": str(page_num)},
                )
            )

    return records


@st.cache_resource(show_spinner=True)
def build_vector_index(chunk_size: int, overlap: int) -> Tuple[List[ChunkRecord], np.ndarray]:
    records = build_records(chunk_size, overlap)
    vectors = get_embedder().encode(
        [record.text for record in records],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return records, np.array(vectors)


def retrieve(
    query: str,
    records: Sequence[ChunkRecord],
    vectors: np.ndarray,
    top_k: int,
    alpha: float,
    use_expansion: bool,
    pure_vector: bool = False,
) -> List[RetrievalHit]:
    retrieval_query = expand_query(query) if use_expansion else query
    query_vec = get_embedder().encode([retrieval_query], normalize_embeddings=True)[0]
    cosine_scores = vectors @ query_vec

    hits: List[RetrievalHit] = []
    for i, record in enumerate(records):
        vector_score = float(cosine_scores[i])
        keyword_score = keyword_overlap_score(query, record.text)
        final_score = vector_score if pure_vector else (alpha * vector_score + (1 - alpha) * keyword_score)
        hits.append(
            RetrievalHit(
                record=record,
                vector_score=vector_score,
                keyword_score=keyword_score,
                final_score=final_score,
            )
        )

    return sorted(hits, key=lambda item: item.final_score, reverse=True)[:top_k]


def trim_context(hits: Sequence[RetrievalHit], max_chars: int) -> str:
    snippets = []
    used = 0
    for hit in hits:
        candidate = f"[{hit.record.chunk_id}] {hit.record.text}"
        if used + len(candidate) > max_chars:
            break
        snippets.append(candidate)
        used += len(candidate)
    return "\n\n".join(snippets)


def build_prompt(query: str, hits: Sequence[RetrievalHit], max_chars: int = 3200) -> str:
    context = trim_context(hits, max_chars)
    return (
        "You are a strict grounded assistant.\\n"
        "Only answer from the context below.\\n"
        "If context does not contain the answer, respond exactly:\\n"
        '"I do not have enough grounded context to answer this safely."\\n\\n'
        f"Context:\\n{context}\\n\\n"
        f"Question: {query}\\n"
        "Output format: concise bullets with chunk IDs."
    )


def deterministic_answer(query: str, hits: Sequence[RetrievalHit]) -> str:
    if not hits:
        return "I do not have enough grounded context to answer this safely."

    query_terms = set(re.findall(r"[a-zA-Z]{3,}", query.lower()))
    best_sentence = ""
    best_score = -1
    best_chunk = ""

    for hit in hits:
        for sentence in re.split(r"(?<=[.!?])\s+", hit.record.text):
            terms = set(re.findall(r"[a-zA-Z]{3,}", sentence.lower()))
            score = len(query_terms.intersection(terms))
            if score > best_score and sentence.strip():
                best_sentence = sentence.strip()
                best_score = score
                best_chunk = hit.record.chunk_id

    if not best_sentence:
        return "I do not have enough grounded context to answer this safely."
    return f"- {best_sentence}\n- Source chunk: `{best_chunk}`"


def hf_generate(prompt: str, hf_token: str, model_id: str = "google/flan-t5-large") -> str:
    api_url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 220,
            "temperature": 0.2,
            "return_full_text": False,
        },
    }
    response = requests.post(api_url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()
    if isinstance(data, list) and data and "generated_text" in data[0]:
        return data[0]["generated_text"].strip()
    if isinstance(data, dict) and "generated_text" in data:
        return str(data["generated_text"]).strip()
    raise RuntimeError(f"Unexpected HF response: {data}")


def compare_chunk_sizes(query: str, top_k: int, alpha: float, use_expansion: bool):
    configs = {
        "Small": (350, 60),
        "Medium": (700, 110),
        "Large": (1050, 170),
    }
    table = []
    for label, (chunk_size, overlap) in configs.items():
        records, vectors = build_vector_index(chunk_size, overlap)
        hits = retrieve(query, records, vectors, top_k=top_k, alpha=alpha, use_expansion=use_expansion)
        top_hit = hits[0] if hits else None
        table.append(
            {
                "Mode": label,
                "Chunk Size": chunk_size,
                "Overlap": overlap,
                "Top Chunk": top_hit.record.chunk_id if top_hit else "N/A",
                "Top Score": round(top_hit.final_score, 4) if top_hit else 0.0,
                "Preview": (top_hit.record.text[:130] + "...") if top_hit else "No result",
            }
        )
    return table


st.title(APP_TITLE)
st.caption(f"Exam submission by {NAME} ({INDEX_NUMBER})")

with st.sidebar:
    st.header("Pipeline Controls")
    chunk_size = st.slider("Chunk size", 300, 1200, 700, 50)
    overlap = st.slider("Overlap", 0, 300, 110, 10)
    top_k = st.slider("Top-k", 1, 10, 5)
    alpha = st.slider("Hybrid alpha (vector weight)", 0.0, 1.0, 0.75, 0.05)
    use_expansion = st.checkbox("Enable query expansion", value=True)
    max_prompt_chars = st.slider("Prompt context cap (chars)", 800, 5000, 3200, 200)

records, vectors = build_vector_index(chunk_size, overlap)

main_tab, experiments_tab, evaluation_tab = st.tabs(
    ["Q&A Pipeline", "Experiments", "Evaluation & RAG vs Baseline"]
)

with main_tab:
    st.markdown("### End-to-End Flow: Question → Retrieve → Prompt → Answer")
    query = st.text_input("Ask a question from the election CSV or budget PDF", key="primary_query")
    hf_token = st.text_input("Optional Hugging Face token (for real generation)", type="password")

    if query:
        hits = retrieve(query, records, vectors, top_k=top_k, alpha=alpha, use_expansion=use_expansion)
        prompt = build_prompt(query, hits, max_chars=max_prompt_chars)

        if hf_token.strip():
            try:
                answer = hf_generate(prompt, hf_token.strip())
                mode = "Hugging Face model"
            except Exception as exc:
                answer = deterministic_answer(query, hits)
                mode = f"Deterministic fallback (HF call failed: {exc})"
        else:
            answer = deterministic_answer(query, hits)
            mode = "Deterministic extractive fallback"

        st.success(f"Generation mode: {mode}")
        st.subheader("Answer")
        st.markdown(answer)

        st.subheader("Retrieved chunks and scores")
        for i, hit in enumerate(hits, start=1):
            with st.expander(f"{i}. {hit.record.chunk_id} | final={hit.final_score:.4f}"):
                st.write(f"Source: {hit.record.source} ({hit.record.section})")
                st.write(f"Vector score: {hit.vector_score:.4f}")
                st.write(f"Keyword score: {hit.keyword_score:.4f}")
                st.write(hit.record.text)

        st.subheader("Prompt sent to generator")
        st.code(prompt)

with experiments_tab:
    st.markdown("### Chunk-size comparison tool")
    exp_query = st.text_input(
        "Experiment query",
        value="What fiscal measures are planned in the 2025 budget?",
        key="experiment_query",
    )
    if exp_query:
        table = compare_chunk_sizes(exp_query, top_k=top_k, alpha=alpha, use_expansion=use_expansion)
        st.table(table)

    st.markdown("### Failure case demo: vector-only vs hybrid + expansion")
    tricky_query = st.text_input(
        "Tricky query",
        value="Who won every constituency in Ghana in 2024?",
        key="tricky_query",
    )
    if tricky_query:
        pure = retrieve(tricky_query, records, vectors, top_k=3, alpha=alpha, use_expansion=False, pure_vector=True)
        improved = retrieve(tricky_query, records, vectors, top_k=3, alpha=alpha, use_expansion=True)

        col1, col2 = st.columns(2)
        with col1:
            st.write("**Plain vector search**")
            for hit in pure:
                st.write(f"- `{hit.record.chunk_id}` score={hit.final_score:.4f}")
        with col2:
            st.write("**Hybrid + expansion**")
            for hit in improved:
                st.write(f"- `{hit.record.chunk_id}` score={hit.final_score:.4f}")

with evaluation_tab:
    st.markdown("### Robustness checks")
    test_queries = [
        "What happened there in that year?",
        "The budget removed all taxes, explain.",
    ]

    rows = []
    for test_query in test_queries:
        rag_hits = retrieve(test_query, records, vectors, top_k=4, alpha=alpha, use_expansion=use_expansion)
        rag_answer = deterministic_answer(test_query, rag_hits)
        baseline = "Likely to speculate because no retrieved evidence is enforced."
        rows.append(
            {
                "Query": test_query,
                "RAG answer behavior": rag_answer[:200],
                "Baseline LLM-only behavior": baseline,
            }
        )

    st.table(rows)

st.markdown("---")
st.markdown(
    "This UI is intentionally transparent: every score, chunk, and prompt is visible so the system is auditable."
)
