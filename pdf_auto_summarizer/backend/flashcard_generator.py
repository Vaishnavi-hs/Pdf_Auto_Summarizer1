"""Document-grounded Flashcard Generator with Gemini AI and Local NLP definition/concept extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from backend.gemini_service import GEMINI_SERVICE, GeminiService, GeminiServiceError
from backend.local_nlp import (
    _extract_important_terms,
    _score_sentences_tfidf_textrank,
    extract_indexed_sentences,
)
from backend.pdf_processor import ProcessedDocument


@dataclass
class Flashcard:
    concept: str
    question: str
    answer: str
    page_reference: str


@dataclass
class FlashcardDeck:
    cards: List[Flashcard]
    engine_used: str
    notices: List[str] = field(default_factory=list)


DEFINITION_MARKERS = (
    r"^(?:Definition|ವ್ಯಾಖ್ಯಾನ|परिभाषा|வரையறை|నిర్వచనం)\s*[—–:\-]\s*([^:]+):\s*(.+)$",
    r"^([A-Za-z][A-Za-z0-9\s\-/()]{2,45})\s*:\s*(.{35,})$",
)


def _build_local_flashcards(processed_doc: ProcessedDocument, num_cards: int = 6) -> FlashcardDeck:
    """Extract strictly document-grounded definitions and key-concept flashcards locally."""
    ext = processed_doc.extraction
    lang = ext.detected_language.language
    sentences = extract_indexed_sentences(ext, language=lang)
    notices = [
        "Generated via Local NLP (definitions and salient concepts extracted directly from document text)."
    ]

    if not sentences:
        return FlashcardDeck(
            cards=[],
            engine_used="Local NLP Flashcard Extractor",
            notices=notices + ["No extractable sentences available for flashcards."],
        )

    cards: List[Flashcard] = []
    used_sentences = set()

    # Pass 1: Explicit definitions and labeled findings in the PDF
    for sent in sentences:
        if len(cards) >= num_cards:
            break
        for pattern in DEFINITION_MARKERS:
            m = re.match(pattern, sent.text.strip())
            if m:
                concept = m.group(1).strip()
                explanation = m.group(2).strip()
                if len(concept) >= 3 and len(explanation) >= 25:
                    cards.append(
                        Flashcard(
                            concept=concept,
                            question=f"What does the document state about \"{concept}\"?",
                            answer=explanation,
                            page_reference=f"Page {sent.page_number}",
                        )
                    )
                    used_sentences.add(sent.index)
                    break

    # Pass 2: Pair top TF-IDF important terms with their highest-scoring supporting sentence
    if len(cards) < num_cards:
        scores, _ = _score_sentences_tfidf_textrank(sentences, language=lang)
        terms = _extract_important_terms(sentences, language=lang, top_k=16)

        for term in terms:
            if len(cards) >= num_cards:
                break
            matching = [
                (sent, float(scores[sent.index]))
                for sent in sentences
                if sent.index not in used_sentences and term.lower() in sent.text.lower()
            ]
            if not matching:
                continue
            matching.sort(key=lambda pair: pair[1], reverse=True)
            best_sent = matching[0][0]
            used_sentences.add(best_sent.index)
            cards.append(
                Flashcard(
                    concept=term,
                    question=f"Explain the role or significance of \"{term}\" as described in the document.",
                    answer=best_sent.text,
                    page_reference=f"Page {best_sent.page_number}",
                )
            )

    # Pass 3: Fill remaining slots with top ranked sentences if needed
    if len(cards) < num_cards:
        scores, _ = _score_sentences_tfidf_textrank(sentences, language=lang)
        ranked = sorted(sentences, key=lambda s: float(scores[s.index]), reverse=True)
        for sent in ranked:
            if len(cards) >= num_cards:
                break
            if sent.index in used_sentences:
                continue
            used_sentences.add(sent.index)
            cards.append(
                Flashcard(
                    concept=f"Key Point (Page {sent.page_number})",
                    question=f"What key point is highlighted on Page {sent.page_number}?",
                    answer=sent.text,
                    page_reference=f"Page {sent.page_number}",
                )
            )

    return FlashcardDeck(
        cards=cards,
        engine_used="Local NLP Flashcard Extractor",
        notices=notices,
    )


def generate_flashcards(
    processed_doc: ProcessedDocument,
    num_cards: int = 6,
    engine_preference: str = "Automatic",
    output_language: str = "English",
    gemini_service: Optional[GeminiService] = None,
) -> FlashcardDeck:
    """Generate study flashcards via Gemini AI with automatic Local NLP fallback."""
    gemini = gemini_service or GEMINI_SERVICE
    notices: List[str] = []

    want_gemini = engine_preference in ("Automatic", "Gemini AI")
    if want_gemini and gemini.is_configured():
        try:
            raw_cards = gemini.generate_flashcards(
                extraction=processed_doc.extraction,
                num_cards=num_cards,
                output_language=output_language,
            )
            if raw_cards:
                cards = [
                    Flashcard(
                        concept=c["concept"],
                        question=c["question"],
                        answer=c["answer"],
                        page_reference=c["page_reference"],
                    )
                    for c in raw_cards
                ]
                return FlashcardDeck(
                    cards=cards,
                    engine_used=f"Gemini AI ({gemini.model_name})",
                    notices=notices,
                )
        except GeminiServiceError as exc:
            notices.append(f"Gemini flashcard generation unavailable ({exc.category}); used Local NLP fallback.")
        except Exception as exc:
            notices.append(f"Gemini flashcard error ({exc}); used Local NLP fallback.")
    elif want_gemini and not gemini.is_configured():
        notices.append("GEMINI_API_KEY not configured; using Local NLP Flashcard Extractor.")

    deck = _build_local_flashcards(processed_doc, num_cards=num_cards)
    deck.notices = notices + deck.notices
    return deck
