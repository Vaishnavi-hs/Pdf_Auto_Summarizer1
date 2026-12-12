"""Tests for independent Local NLP summarization, Document Q&A retrieval, Quiz, and Flashcards."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.config import SAMPLE_DOCUMENTS
from backend.document_qa import answer_document_question
from backend.flashcard_generator import generate_flashcards
from backend.pdf_processor import PDFProcessor
from backend.quiz_generator import generate_quiz, grade_quiz
from backend.summarizer import HybridSummarizer


def _load_english_doc():
    sample = next(s for s in SAMPLE_DOCUMENTS if s.key == "english")
    return PDFProcessor().process_pdf(sample.path, source_language="English", is_sample=True)


def test_local_nlp_all_styles_and_lengths():
    doc = _load_english_doc()
    summarizer = HybridSummarizer()

    for style in ("TL;DR", "Key Points", "Detailed Summary"):
        for length in ("Short", "Medium", "Long"):
            res = summarizer.summarize(
                doc,
                style=style,
                length=length,
                engine_preference="Local NLP",
                output_language="English",
            )
            assert "Local NLP" in res.engine_used
            assert len(res.summary_text.strip()) > 60
            assert len(res.key_points) >= 3
            assert len(res.important_terms) >= 3
            assert len(res.page_references) >= 1
            assert res.statuses is not None
            assert res.statuses.text_extracted is True
            assert res.statuses.summarized is True
            assert res.statuses.translated is False


def test_local_qa_retrieval_labeled_honestly():
    doc = _load_english_doc()
    qa = answer_document_question(
        doc,
        question="Which page discusses cybersecurity?",
        engine_preference="Local NLP",
        output_language="English",
    )
    assert qa.is_generative is False
    assert "Local Document Retrieval" in qa.engine_label
    assert "Page 3" in qa.answer_markdown


def test_local_quiz_generation_and_grading():
    doc = _load_english_doc()
    quiz = generate_quiz(doc, num_questions=4, engine_preference="Local NLP")
    assert len(quiz.questions) >= 3
    for q in quiz.questions:
        assert len(q.options) == 4
        assert 0 <= q.correct_index < 4

    perfect_answers = [q.options[q.correct_index] for q in quiz.questions]
    score, total, feedback = grade_quiz(quiz.questions, perfect_answers)
    assert score == total
    assert "100%" in feedback


def test_local_flashcard_generation():
    doc = _load_english_doc()
    deck = generate_flashcards(doc, num_cards=5, engine_preference="Local NLP")
    assert len(deck.cards) >= 4
    assert any("Microgrid" in c.concept or "Grid-Forming" in c.concept for c in deck.cards)
