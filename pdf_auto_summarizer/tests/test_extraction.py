"""Tests for PyMuPDF PDF validation, selectable text extraction, page limits, and temp cleanup."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.config import AppConfig, SAMPLE_DOCUMENTS, TEMP_MANAGER
from backend.pdf_processor import PDFProcessor
from backend.text_extractor import PDFValidationError, extract_pdf, validate_pdf_file


def test_validate_invalid_file_raises(tmp_path: Path):
    fake_pdf = tmp_path / "not_a_pdf.pdf"
    fake_pdf.write_text("Hello, this is plain text, not a PDF.", encoding="utf-8")
    with pytest.raises(PDFValidationError, match="%PDF-"):
        validate_pdf_file(fake_pdf)


def test_validate_empty_file_raises(tmp_path: Path):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(PDFValidationError, match="empty"):
        validate_pdf_file(empty)


def test_english_sample_pymupdf_extraction_skips_ocr():
    sample = next(s for s in SAMPLE_DOCUMENTS if s.key == "english")
    res = extract_pdf(sample.path, source_language="Auto-detect")
    assert res.total_pages == 3
    assert res.processed_pages == 3
    assert res.ocr_used is False
    assert res.trocr_used is False
    assert res.detected_language.language == "English"
    assert all(p.method == "PyMuPDF" for p in res.pages)
    assert "microgrid" in res.full_text.lower()
    assert "[Page 1]" in res.full_text and "[Page 3]" in res.full_text


def test_page_limit_reports_explicit_warning_no_silent_truncation():
    sample = next(s for s in SAMPLE_DOCUMENTS if s.key == "english")
    tight_cfg = AppConfig(max_pages=2)
    res = extract_pdf(sample.path, config=tight_cfg)
    assert res.total_pages == 3
    assert res.processed_pages == 2
    assert res.limit_reached is True
    assert any("limit of 2 pages" in w for w in res.warnings)


def test_pdf_processor_caching_and_temp_cleanup():
    sample = next(s for s in SAMPLE_DOCUMENTS if s.key == "english")
    proc = PDFProcessor()
    before_files = set(TEMP_MANAGER.root_dir.glob("upload_*"))

    doc1 = proc.process_pdf(sample.path, is_sample=False)
    after_files = set(TEMP_MANAGER.root_dir.glob("upload_*"))
    # Ephemeral upload copy must be deleted immediately after extraction
    assert after_files == before_files

    # Second call with same file and settings must hit LRU cache
    doc2 = proc.process_pdf(sample.path, is_sample=False)
    assert doc1 is doc2
    assert len(doc1.chunks) >= 3
