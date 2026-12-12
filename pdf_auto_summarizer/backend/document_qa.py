"""Document Question Answering with Gemini AI grounded mode and TF-IDF Local Document Retrieval fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.gemini_service import GEMINI_SERVICE, GeminiService, GeminiServiceError
from backend.pdf_processor import DocumentChunk, ProcessedDocument


PRESET_QUESTIONS: List[str] = [
    "What is this document about?",
    "Explain the main concepts.",
    "What are the important findings?",
    "Explain this in simple language.",
    "What are the important definitions?",
]


@dataclass
class QAResponse:
    question: str
    answer_markdown: str
    engine_label: str
    page_references: List[str]
    is_generative: bool
    notices: List[str] = field(default_factory=list)


def retrieve_relevant_chunks(
    chunks: List[DocumentChunk],
    query: str,
    top_k: int = 4,
) -> List[Tuple[DocumentChunk, float]]:
    """Retrieve the most relevant page-tagged chunks using combined word + char-ngram TF-IDF similarity."""
    if not chunks or not query.strip():
        return []

    corpus = [c.text for c in chunks]
    scored_results: List[Tuple[int, float]] = []

    try:
        # Word-level TF-IDF
        word_vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        word_mat = word_vec.fit_transform(corpus + [query])
        word_sims = cosine_similarity(word_mat[-1], word_mat[:-1]).ravel()
    except ValueError:
        word_sims = np.zeros(len(chunks), dtype=float)

    try:
        # Character n-gram TF-IDF (helps inflected Kannada/Hindi/Tamil/Telugu queries & partial terms)
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        char_mat = char_vec.fit_transform(corpus + [query])
        char_sims = cosine_similarity(char_mat[-1], char_mat[:-1]).ravel()
    except ValueError:
        char_sims = np.zeros(len(chunks), dtype=float)

    combined = 0.60 * word_sims + 0.40 * char_sims

    # Boost chunks containing exact definitions/findings when user asks for them
    q_low = query.lower()
    for i, chunk in enumerate(chunks):
        c_low = chunk.text.lower()
        if any(kw in q_low for kw in ("definition", "define", "mean", "ವ್ಯಾಖ್ಯಾನ", "परिभाषा", "வரையறை", "నిర్వచనం")):
            if any(marker in c_low for marker in ("definition", "—", "ವ್ಯಾಖ್ಯಾನ", "परिभाषा", "வரையறை", "నిర్వచనం")):
                combined[i] += 0.25
        if any(kw in q_low for kw in ("finding", "result", "conclusion", "ಸಂಶೋಧನೆ", "निष्कर्ष", "கண்டறிதல்", "ఫలితం")):
            if any(marker in c_low for marker in ("finding", "percent", "ಸಂಶೋಧನೆ", "निष्कर्ष", "கண்டறிதல்", "ఫలితం")):
                combined[i] += 0.20
        if "about" in q_low or "overview" in q_low or "main" in q_low:
            if chunk.page_number == 1:
                combined[i] += 0.12

    ranked = np.argsort(combined)[::-1]
    for idx in ranked[:top_k]:
        scored_results.append((int(idx), float(combined[idx])))

    # Filter zero-score items unless all scores are zero (in which case return leading context chunks)
    positive = [(chunks[i], s) for i, s in scored_results if s > 0.01]
    if positive:
        return positive
    return [(chunks[i], 0.0) for i in range(min(top_k, len(chunks)))]


def _extract_topic_page_lookup(chunks: List[DocumentChunk], query: str) -> Optional[str]:
    """Handle explicit 'which page contains <topic>' queries deterministically if exact keyword matches exist."""
    match = re.search(r"which page(?:s)?\s+(?:contains?|mentions?|discusses?|covers?|has|is)\s+(.+?)\??$", query.strip(), flags=re.IGNORECASE)
    if not match:
        return None
    topic = match.group(1).strip(" \"'?.")
    if len(topic) < 2:
        return None
    matched_pages = sorted({c.page_number for c in chunks if topic.lower() in c.text.lower()})
    if matched_pages:
        pages_str = ", ".join(f"Page {p}" for p in matched_pages)
        return f"Exact mention of **\"{topic}\"** found on: **{pages_str}**."
    return None


def answer_document_question(
    processed_doc: ProcessedDocument,
    question: str,
    engine_preference: str = "Automatic",
    output_language: str = "English",
    gemini_service: Optional[GeminiService] = None,
) -> QAResponse:
    """Answer a question using Gemini AI when available, or TF-IDF Local Document Retrieval otherwise."""
    q = (question or "").strip()
    if not q:
        return QAResponse(
            question="",
            answer_markdown="Please enter a question about the loaded PDF document.",
            engine_label="None",
            page_references=[],
            is_generative=False,
        )

    if not processed_doc.chunks:
        return QAResponse(
            question=q,
            answer_markdown="No readable text chunks are available in this document to answer questions.",
            engine_label="Local Document Retrieval",
            page_references=[],
            is_generative=False,
        )

    gemini = gemini_service or GEMINI_SERVICE
    retrieved = retrieve_relevant_chunks(processed_doc.chunks, q, top_k=5)
    passages = [f"[Page {chunk.page_number}]\n{chunk.text}" for chunk, _ in retrieved]
    pages = sorted({chunk.page_number for chunk, _ in retrieved})
    page_refs = [f"Page {p}" for p in pages]
    notices: List[str] = []

    want_gemini = engine_preference in ("Automatic", "Gemini AI")
    if want_gemini and gemini.is_configured():
        try:
            answer = gemini.answer_question(
                question=q,
                context_passages=passages,
                output_language=output_language,
            )
            return QAResponse(
                question=q,
                answer_markdown=answer,
                engine_label=f"Gemini AI ({gemini.model_name})",
                page_references=page_refs,
                is_generative=True,
                notices=notices,
            )
        except GeminiServiceError as exc:
            notices.append(f"Gemini Q&A unavailable ({exc.category}); switched to Local Document Retrieval.")
        except Exception as exc:
            notices.append(f"Gemini Q&A error ({exc}); switched to Local Document Retrieval.")
    elif want_gemini and not gemini.is_configured():
        notices.append("GEMINI_API_KEY is not configured; using Local Document Retrieval (TF-IDF).")

    # Local Document Retrieval fallback (explicitly labeled as retrieval, never as generative AI)
    top_local = retrieved[:3]
    topic_hit = _extract_topic_page_lookup(processed_doc.chunks, q)

    lines = ["### Local Document Retrieval (TF-IDF Passage Matching)"]
    lines.append(
        "_These are verbatim passages retrieved from the document by TF-IDF similarity, not a generative AI answer._\n"
    )
    if topic_hit:
        lines.append(topic_hit + "\n")

    for rank, (chunk, score) in enumerate(top_local, start=1):
        snippet = chunk.text.strip()
        if len(snippet) > 650:
            snippet = snippet[:647].rstrip() + "..."
        lines.append(f"**{rank}. Relevant Passage — Page {chunk.page_number}** (similarity: `{score:.2f}`)\n> {snippet}\n")

    return QAResponse(
        question=q,
        answer_markdown="\n".join(lines),
        engine_label="Local Document Retrieval (TF-IDF)",
        page_references=[f"Page {c.page_number}" for c, _ in top_local],
        is_generative=False,
        notices=notices,
    )
