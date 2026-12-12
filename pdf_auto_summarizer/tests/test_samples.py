"""Tests verifying all 5 multilingual sample PDFs (English, Kannada, Hindi, Tamil, Telugu)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.config import SAMPLE_DOCUMENTS
from backend.pdf_processor import PDFProcessor
from backend.summarizer import HybridSummarizer


EXPECTED_UNICODE_SNIPPETS = {
    "english": "Microgrid",
    "kannada": "ಕರ್ನಾಟಕ",
    "hindi": "डिजिटल",
    "tamil": "தமிழ்நாடு",
    "telugu": "టెలిమెడిసిన్",
}


@pytest.mark.parametrize("sample", SAMPLE_DOCUMENTS, ids=[s.key for s in SAMPLE_DOCUMENTS])
def test_multilingual_sample_extracts_detects_and_summarizes(sample):
    assert sample.path.exists(), f"Missing sample PDF: {sample.path}"
    doc = PDFProcessor().process_pdf(sample.path, source_language="Auto-detect", is_sample=True)

    assert doc.extraction.total_pages == 3
    assert doc.extraction.processed_pages == 3
    assert doc.extraction.detected_language.language == sample.language
    assert EXPECTED_UNICODE_SNIPPETS[sample.key] in doc.extraction.full_text

    summary = HybridSummarizer().summarize(
        doc,
        style="Detailed Summary",
        length="Medium",
        engine_preference="Local NLP",
        output_language=sample.language,
    )
    assert len(summary.summary_text.strip()) > 80
    assert len(summary.key_points) >= 3
    assert len(summary.page_references) >= 1
