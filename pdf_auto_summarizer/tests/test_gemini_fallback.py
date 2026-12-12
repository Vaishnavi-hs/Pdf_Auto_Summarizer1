"""Tests verifying deterministic automatic fallback from Gemini AI to Local NLP on errors."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.config import SAMPLE_DOCUMENTS
from backend.document_qa import answer_document_question
from backend.gemini_service import GeminiService, GeminiServiceError
from backend.pdf_processor import PDFProcessor
from backend.summarizer import HybridSummarizer


class _FailingGeminiStub(GeminiService):
    def __init__(self, category: str = "quota") -> None:
        super().__init__()
        self._category = category

    def is_configured(self) -> bool:
        return True

    def summarize(self, *args, **kwargs):
        raise GeminiServiceError("Simulated 429 quota exceeded", category=self._category)

    def answer_question(self, *args, **kwargs):
        raise GeminiServiceError("Simulated network timeout", category="timeout")


def test_automatic_fallback_on_gemini_quota_error():
    sample = next(s for s in SAMPLE_DOCUMENTS if s.key == "english")
    doc = PDFProcessor().process_pdf(sample.path, source_language="English", is_sample=True)

    summarizer = HybridSummarizer(gemini_service=_FailingGeminiStub(category="quota"))
    res = summarizer.summarize(
        doc,
        style="Detailed Summary",
        length="Medium",
        engine_preference="Automatic",
        output_language="English",
    )

    assert res.fallback_triggered is True
    assert "Local NLP" in res.engine_used
    assert "Auto-Fallback" in res.engine_used
    assert any("quota" in n.lower() for n in res.notices)
    assert len(res.summary_text) > 80


def test_qa_automatic_fallback_switches_to_local_retrieval():
    sample = next(s for s in SAMPLE_DOCUMENTS if s.key == "english")
    doc = PDFProcessor().process_pdf(sample.path, source_language="English", is_sample=True)

    qa = answer_document_question(
        doc,
        question="What are the important findings?",
        engine_preference="Automatic",
        gemini_service=_FailingGeminiStub(category="timeout"),
    )
    assert qa.is_generative is False
    assert "Local Document Retrieval" in qa.engine_label
    assert any("timeout" in n.lower() for n in qa.notices)


def test_local_fallback_never_claims_false_translation():
    sample = next(s for s in SAMPLE_DOCUMENTS if s.key == "kannada")
    doc = PDFProcessor().process_pdf(sample.path, source_language="Kannada", is_sample=True)

    summarizer = HybridSummarizer(gemini_service=_FailingGeminiStub(category="network"))
    res = summarizer.summarize(
        doc,
        style="Key Points",
        length="Short",
        engine_preference="Automatic",
        output_language="English",  # Different from Kannada source
    )
    assert res.fallback_triggered is True
    assert res.actual_output_language == "Kannada"
    assert res.statuses is not None
    assert res.statuses.translated is False
    assert any("no local translation engine" in n.lower() for n in res.notices)
