"""Independent lightweight Local Python NLP summarizer using NLTK, Scikit-learn TF-IDF, and NetworkX TextRank."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.text_extractor import DocumentExtractionResult

try:
    import nltk
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.tokenize import sent_tokenize as nltk_sent_tokenize

    _HAS_NLTK = True
except Exception:
    _HAS_NLTK = False


FALLBACK_ENGLISH_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
}

# Common high-frequency function words for Indic languages (lightweight, transparent)
INDIC_STOPWORDS: Dict[str, Set[str]] = {
    "Hindi": {"के", "का", "की", "में", "है", "हैं", "और", "से", "को", "पर", "इस", "एक", "ने", "भी", "कि", "यह", "था", "थी", "थे", "लिए", "द्वारा", "तथा", "एवं", "जो", "कर", "किया", "गया", "हो", "रहा", "रही"},
    "Kannada": {"ಮತ್ತು", "ಈ", "ಆ", "ಒಂದು", "ಅಥವಾ", "ಇದು", "ಅದು", "ಎಂದು", "ಇದೆ", "ಇವೆ", "ಹಾಗೂ", "ಮೇಲೆ", "ಕೆಳಗೆ", "ಬಗ್ಗೆ", "ನಿಂದ", "ಗಾಗಿ", "ಅನ್ನು"},
    "Tamil": {"மற்றும்", "இந்த", "அந்த", "ஒரு", "என்று", "உள்ளது", "உள்ளன", "ஆகும்", "என", "அல்லது", "மேலும்", "மூலம்", "கொண்டு", "வழங்குகின்றன"},
    "Telugu": {"మరియు", "ఈ", "ఆ", "ఒక", "అని", "ఉంది", "ఉన్నాయి", "కోసం", "ద్వारा", "కూడా", "వల్ల", "లో", "పై", "నుండి", "అవుతుంది"},
}


@dataclass(frozen=True)
class IndexedSentence:
    index: int
    page_number: int
    text: str
    cleaned: str


@dataclass
class LocalSummaryResult:
    summary_text: str
    key_points: List[str]
    important_terms: List[str]
    page_references: List[str]
    engine_label: str
    language_used: str
    summarized_successfully: bool
    translated_successfully: bool
    notices: List[str] = field(default_factory=list)


def _get_english_stopwords() -> Set[str]:
    if _HAS_NLTK:
        try:
            return set(nltk_stopwords.words("english"))
        except LookupError:
            pass
    return FALLBACK_ENGLISH_STOPWORDS


def _clean_sentence(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    cleaned = re.sub(r"^[•\-\*\u2022]+\s*", "", cleaned)
    return cleaned


def _split_sentences_language_aware(text: str, language: str) -> List[str]:
    """Segment text into sentences, rejoining soft-wrapped PDF lines before punctuation splitting."""
    if not text or not text.strip():
        return []

    raw_lines = [ln.strip() for ln in text.splitlines()]
    # Reconstruct logical paragraphs by merging soft-wrapped lines while respecting headings/bullets/blank lines
    paragraphs: List[str] = []
    buf: List[str] = []
    for ln in raw_lines:
        if not ln:
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
            continue
        if re.match(r"^page\s+\d+(\s+of\s+\d+)?$", ln, flags=re.IGNORECASE):
            continue
        if re.match(r"^pdf auto summarizer sample", ln, flags=re.IGNORECASE):
            continue
        if re.match(r"^key notes\s*&", ln, flags=re.IGNORECASE):
            continue
        is_bullet_or_heading = bool(
            re.match(r"^[•\-\*\u2022]\s*", ln)
            or re.match(r"^[\d೧-೯१-९]+[\.\)]\s+", ln)
        )
        if is_bullet_or_heading and buf:
            paragraphs.append(" ".join(buf))
            buf = [ln]
        else:
            buf.append(ln)
            # If line ends with terminal sentence punctuation and next might be a new heading, keep accumulating cleanly
    if buf:
        paragraphs.append(" ".join(buf))

    sentences: List[str] = []
    for blk in paragraphs:
        blk = re.sub(r"[ \t]+", " ", blk).strip()
        if not blk:
            continue
        if language == "English" and _HAS_NLTK:
            try:
                parts = nltk_sent_tokenize(blk)
            except LookupError:
                parts = re.split(r"(?<=[.!?])\s+", blk)
        else:
            parts = re.split(r"(?<=[.!?।॥])\s+", blk)

        for part in parts:
            s = _clean_sentence(part)
            if len(s) < 22:
                continue
            sentences.append(s)

    return sentences


def extract_indexed_sentences(extraction: DocumentExtractionResult, language: str) -> List[IndexedSentence]:
    """Extract deduplicated, page-referenced sentences across all pages."""
    indexed: List[IndexedSentence] = []
    seen_fingerprints: Set[str] = set()
    idx = 0

    for page in extraction.pages:
        if not page.text.strip():
            continue
        for sent in _split_sentences_language_aware(page.text, language=language):
            fp = re.sub(r"\W+", "", sent.lower())[:120]
            if not fp or fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)
            indexed.append(
                IndexedSentence(
                    index=idx,
                    page_number=page.page_number,
                    text=sent,
                    cleaned=sent.lower(),
                )
            )
            idx += 1

    return indexed


def _unicode_word_tokens(text: str, language: str) -> List[str]:
    """Tokenize words safely for both Latin and Indic scripts (preserving combining marks)."""
    # Match sequences of letters + combining marks (Unicode categories handled via script ranges)
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}|[\u0900-\u0DFF][\u0900-\u0DFF\u200c\u200d]{1,}", text)
    stop = _get_english_stopwords() if language == "English" else INDIC_STOPWORDS.get(language, set())
    result = []
    for tok in tokens:
        low = tok.lower()
        if low in stop or tok in stop:
            continue
        if len(low) < 2:
            continue
        result.append(low)
    return result


def _extract_important_terms(sentences: List[IndexedSentence], language: str, top_k: int = 10) -> List[str]:
    """Extract highest-salience domain terms using TF-IDF across sentences."""
    if not sentences:
        return []

    docs = [" ".join(_unicode_word_tokens(s.text, language)) for s in sentences]
    docs = [d for d in docs if d.strip()]
    if not docs:
        return []

    try:
        vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\S+",
            ngram_range=(1, 2) if language == "English" else (1, 1),
            max_features=300,
        )
        matrix = vectorizer.fit_transform(docs)
        scores = np.asarray(matrix.mean(axis=0)).ravel()
        features = vectorizer.get_feature_names_out()
        ranked_indices = np.argsort(scores)[::-1]

        terms: List[str] = []
        seen_lower: Set[str] = set()
        for i in ranked_indices:
            term = str(features[i]).strip(".,;:()[]{}\"'—–-")
            if len(term) < 3 or term.isdigit():
                continue
            low = term.lower()
            if low in seen_lower:
                continue
            seen_lower.add(low)
            terms.append(term)
            if len(terms) >= top_k:
                break
        return terms
    except ValueError:
        return []


def _score_sentences_tfidf_textrank(
    sentences: List[IndexedSentence],
    language: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score sentences with a hybrid TF-IDF salience + NetworkX TextRank PageRank + positional prior."""
    n = len(sentences)
    if n == 0:
        return np.array([]), np.zeros((0, 0))
    if n == 1:
        return np.array([1.0]), np.ones((1, 1))

    tokenized_docs = [" ".join(_unicode_word_tokens(s.text, language)) for s in sentences]
    non_empty = sum(1 for d in tokenized_docs if d.strip())

    # Build TF-IDF matrix (use char_wb n-grams as resilient fallback for morphologically rich Indic text)
    if language == "English" and non_empty >= 2:
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\S+", sublinear_tf=True)
        matrix = vectorizer.fit_transform(tokenized_docs)
    else:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        matrix = vectorizer.fit_transform([s.text for s in sentences])

    # 1. TF-IDF sentence salience
    tfidf_scores = np.asarray(matrix.sum(axis=1)).ravel()
    if tfidf_scores.max() > 0:
        tfidf_scores = tfidf_scores / tfidf_scores.max()

    # 2. TextRank via NetworkX similarity graph
    sim_matrix = cosine_similarity(matrix)
    np.fill_diagonal(sim_matrix, 0.0)

    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            weight = float(sim_matrix[i, j])
            if weight > 0.06:
                graph.add_edge(i, j, weight=weight)

    if graph.number_of_edges() > 0:
        try:
            pr = nx.pagerank(graph, weight="weight", max_iter=150)
            tr_scores = np.array([pr.get(i, 0.0) for i in range(n)], dtype=float)
        except nx.PowerIterationFailedConvergence:
            tr_scores = sim_matrix.sum(axis=1)
    else:
        tr_scores = tfidf_scores.copy()

    if tr_scores.max() > 0:
        tr_scores = tr_scores / tr_scores.max()

    # 3. Mild positional & informational boost (first sentences of pages/sections often state thesis)
    pos_scores = np.array([1.0 / (1.0 + 0.05 * i) for i in range(n)], dtype=float)
    if pos_scores.max() > 0:
        pos_scores = pos_scores / pos_scores.max()

    combined = 0.45 * tr_scores + 0.40 * tfidf_scores + 0.15 * pos_scores
    return combined, sim_matrix


def _select_diverse_sentences(
    sentences: List[IndexedSentence],
    scores: np.ndarray,
    sim_matrix: np.ndarray,
    target_count: int,
    redundancy_threshold: float = 0.72,
) -> List[IndexedSentence]:
    """Select top-scoring sentences while removing near-duplicates (MMR-style), then restore reading order."""
    ranked = list(np.argsort(scores)[::-1])
    chosen_indices: List[int] = []

    for idx in ranked:
        if len(chosen_indices) >= target_count:
            break
        if any(sim_matrix[idx, prev] >= redundancy_threshold for prev in chosen_indices):
            continue
        chosen_indices.append(int(idx))

    # Preserve document order for coherent reading flow
    chosen_indices.sort()
    return [sentences[i] for i in chosen_indices]


def _target_sentence_count(total_sentences: int, style: str, length: str) -> int:
    ratios = {
        "TL;DR": {"Short": (2, 3), "Medium": (3, 5), "Long": (5, 7)},
        "Key Points": {"Short": (4, 5), "Medium": (6, 8), "Long": (8, 12)},
        "Detailed Summary": {"Short": (5, 7), "Medium": (8, 11), "Long": (12, 16)},
    }
    low, high = ratios.get(style, ratios["Detailed Summary"]).get(length, (5, 8))
    scaled = int(round(math.sqrt(max(total_sentences, 1)) * 1.6))
    desired = max(low, min(high, scaled if scaled >= low else low))
    return max(1, min(total_sentences, desired))


def summarize_locally(
    extraction: DocumentExtractionResult,
    style: str = "Detailed Summary",
    length: str = "Medium",
    output_language: Optional[str] = None,
) -> LocalSummaryResult:
    """Run independent extractive summarization via NLTK + TF-IDF + NetworkX TextRank."""
    source_lang = extraction.detected_language.language
    target_lang = output_language or source_lang
    notices: List[str] = []

    if target_lang != source_lang:
        notices.append(
            f"No local translation engine is configured to translate from {source_lang} to {target_lang}. "
            f"Summary was produced in the source language ({source_lang}) without translation. "
            "Configure GEMINI_API_KEY for multilingual cross-language translation."
        )

    if not extraction.full_text.strip():
        return LocalSummaryResult(
            summary_text="No readable text was extracted from this PDF.",
            key_points=[],
            important_terms=[],
            page_references=[],
            engine_label="Local NLP (TF-IDF + TextRank)",
            language_used=source_lang,
            summarized_successfully=False,
            translated_successfully=False,
            notices=notices + ["Document contains no extractable text to summarize."],
        )

    sentences = extract_indexed_sentences(extraction, language=source_lang)

    # Honest regional-language handling: do not produce misleading summaries if text lacks clean sentence structure
    if len(sentences) < 2:
        limitation_msg = (
            f"Local NLP could not segment enough reliable sentences in {source_lang} to build an extractive summary "
            "(for example, due to sparse OCR text or unsupported regional sentence formatting). "
            "Displaying extracted text directly instead of generating a misleading summary."
        )
        notices.append(limitation_msg)
        pages_present = [f"Page {p.page_number}" for p in extraction.pages if p.text.strip()]
        return LocalSummaryResult(
            summary_text=extraction.full_text[:4000],
            key_points=[],
            important_terms=_extract_important_terms(sentences, source_lang, top_k=6),
            page_references=pages_present,
            engine_label="Local NLP (Extracted Text Fallback)",
            language_used=source_lang,
            summarized_successfully=False,
            translated_successfully=False,
            notices=notices,
        )

    if source_lang != "English":
        notices.append(
            f"Regional-language local mode ({source_lang}): Using Unicode-aware sentence segmentation and "
            "character/word n-gram TF-IDF + TextRank extractive ranking (English NLTK stemmers/stopwords are bypassed). "
            "For fluent abstractive or cross-language summarization, enable Gemini AI."
        )

    scores, sim_matrix = _score_sentences_tfidf_textrank(sentences, language=source_lang)
    target_n = _target_sentence_count(len(sentences), style=style, length=length)
    selected = _select_diverse_sentences(sentences, scores, sim_matrix, target_count=target_n)

    # Key points list (top 5-8 distinct sentences with page references)
    kp_count = min(len(sentences), max(4, min(8, target_n)))
    kp_selected = _select_diverse_sentences(sentences, scores, sim_matrix, target_count=kp_count)
    key_points = [f"{s.text} [p. {s.page_number}]" for s in kp_selected]

    if style == "TL;DR":
        summary_text = " ".join(f"{s.text} [p. {s.page_number}]" for s in selected)
    elif style == "Key Points":
        summary_text = "\n".join(f"• {s.text} [p. {s.page_number}]" for s in selected)
    else:
        # Detailed Summary grouped into readable paragraphs by page progression
        paragraphs: List[str] = []
        current_group: List[str] = []
        current_page = selected[0].page_number
        for s in selected:
            if s.page_number != current_page and current_group:
                paragraphs.append(" ".join(current_group))
                current_group = []
                current_page = s.page_number
            current_group.append(f"{s.text} [p. {s.page_number}]")
        if current_group:
            paragraphs.append(" ".join(current_group))
        summary_text = "\n\n".join(paragraphs)

    important_terms = _extract_important_terms(sentences, language=source_lang, top_k=10)
    referenced_pages = sorted({s.page_number for s in selected} | {s.page_number for s in kp_selected})
    page_refs = [f"Page {p}" for p in referenced_pages]

    engine_tag = (
        "Local NLP (NLTK + TF-IDF + TextRank)"
        if source_lang == "English"
        else f"Local NLP (Unicode TF-IDF + TextRank — {source_lang})"
    )

    return LocalSummaryResult(
        summary_text=summary_text,
        key_points=key_points,
        important_terms=important_terms,
        page_references=page_refs,
        engine_label=engine_tag,
        language_used=source_lang,
        summarized_successfully=True,
        translated_successfully=False,
        notices=notices,
    )
