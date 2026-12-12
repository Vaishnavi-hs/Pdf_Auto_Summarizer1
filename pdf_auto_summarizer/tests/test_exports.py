"""Tests for PDF (ReportLab), DOCX (python-docx), TXT, and Extracted Text exports with Unicode preservation."""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf as fitz
import pytest
from docx import Document as DocxDocument

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.config import SAMPLE_DOCUMENTS, TEMP_MANAGER
from backend.export_service import (
    export_extracted_text_txt,
    export_summary_docx,
    export_summary_pdf,
    export_summary_txt,
)
from backend.pdf_processor import PDFProcessor
from backend.summarizer import HybridSummarizer


@pytest.mark.parametrize("sample_key,expected_token", [
    ("english", "Grid"),
    ("kannada", "ಕರ್ನಾಟಕ"),
    ("hindi", "डिजिटल"),
    ("tamil", "தமிழ்"),
    ("telugu", "తెలుగు"),
])
def test_all_export_formats_preserve_unicode(sample_key: str, expected_token: str):
    sample = next(s for s in SAMPLE_DOCUMENTS if s.key == sample_key)
    doc = PDFProcessor().process_pdf(sample.path, source_language=sample.language, is_sample=True)
    summary = HybridSummarizer().summarize(
        doc,
        style="Key Points",
        length="Short",
        engine_preference="Local NLP",
        output_language=sample.language,
    )

    pdf_art = export_summary_pdf(summary)
    docx_art = export_summary_docx(summary)
    txt_art = export_summary_txt(summary)
    raw_art = export_extracted_text_txt(doc.extraction)

    try:
        # 1. ReportLab PDF export with verified Noto Unicode font
        assert pdf_art.file_path.exists() and pdf_art.file_path.stat().st_size > 1000
        assert pdf_art.font_verified is True
        with fitz.open(str(pdf_art.file_path)) as exported_pdf:
            pdf_text = "\n".join(p.get_text("text") for p in exported_pdf)
        assert expected_token in pdf_text

        # 2. python-docx DOCX export
        assert docx_art.file_path.exists() and docx_art.file_path.stat().st_size > 1000
        d = DocxDocument(str(docx_art.file_path))
        docx_text = "\n".join(p.text for p in d.paragraphs)
        assert expected_token in docx_text

        # 3. UTF-8 TXT export
        txt_content = txt_art.file_path.read_text(encoding="utf-8")
        assert expected_token in txt_content
        assert "SUMMARY TYPE" in txt_content

        # 4. Extracted text TXT export
        raw_content = raw_art.file_path.read_text(encoding="utf-8")
        assert expected_token in raw_content
        assert "PAGE 1" in raw_content
    finally:
        for art in (pdf_art, docx_art, txt_art, raw_art):
            TEMP_MANAGER.remove_file(art.file_path)
            assert not art.file_path.exists()
