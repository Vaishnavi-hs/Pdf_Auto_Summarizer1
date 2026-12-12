"""Tests for Tesseract OCR status, image preprocessing, and scanned image-only PDF extraction."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf as fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.config import resolve_font_path
from backend.ocr_engine import check_language_pack, get_ocr_status, ocr_image, preprocess_for_ocr
from backend.text_extractor import extract_pdf


def _create_scanned_pdf(pdf_path: Path, lines: list[str], language: str = "English") -> None:
    """Create a genuine image-only (zero selectable text) scanned PDF."""
    img = Image.new("RGB", (1400, 900), color="white")
    draw = ImageDraw.Draw(img)
    font_path = resolve_font_path(language, bold=False)
    font = ImageFont.truetype(str(font_path), 40) if font_path else ImageFont.load_default()
    y = 90
    for ln in lines:
        draw.text((80, y), ln, fill="black", font=font)
        y += 80

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=png_bytes)
    doc.save(str(pdf_path))
    doc.close()


def test_tesseract_installed_with_five_language_packs():
    status = get_ocr_status()
    assert status.available is True, status.message
    for lang in ("English", "Kannada", "Hindi", "Tamil", "Telugu"):
        ok, code, msg = check_language_pack(lang, status=status)
        assert ok is True, f"{lang} ({code}) missing: {msg}"


def test_scanned_english_pdf_triggers_tesseract_ocr(tmp_path: Path):
    scanned_pdf = tmp_path / "scanned_report.pdf"
    _create_scanned_pdf(
        scanned_pdf,
        [
            "Solar Microgrid Storage Architecture Report",
            "Battery storage reduces peak demand charges significantly.",
            "Grid forming inverters stabilize voltage during outages.",
        ],
        language="English",
    )

    # Confirm the fixture has zero selectable text
    with fitz.open(str(scanned_pdf)) as d:
        assert d[0].get_text("text").strip() == ""

    res = extract_pdf(scanned_pdf, source_language="English")
    assert res.ocr_used is True
    assert res.pages[0].method == "Tesseract OCR"
    low = res.full_text.lower()
    assert "microgrid" in low or "battery" in low or "inverters" in low


def test_preprocess_for_ocr_returns_grayscale_image():
    img = Image.new("RGB", (600, 400), color=(240, 240, 240))
    prepped = preprocess_for_ocr(img)
    assert prepped.mode == "L"
    assert prepped.width >= 600
