"""Tests for lazy-loaded TrOCR handwriting recognition engine, line segmentation, and script guardrails."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.trocr_engine import TrOCREngine


def test_trocr_not_loaded_at_startup():
    engine = TrOCREngine()
    status = engine.get_status()
    assert status.dependencies_installed is True
    assert status.loaded_in_memory is False
    assert "lazy-loaded" in status.message.lower()


def test_trocr_reports_regional_script_limitation_honestly():
    engine = TrOCREngine()
    dummy_img = Image.new("RGB", (800, 300), color="white")
    for regional_lang in ("Kannada", "Hindi", "Tamil", "Telugu"):
        res = engine.recognize_page(dummy_img, language=regional_lang)
        assert res.supported is False
        assert res.text == ""
        assert any(regional_lang in w for w in res.warnings)
    # Must NOT have triggered model download/load for unsupported scripts
    assert engine.get_status().loaded_in_memory is False


def test_trocr_line_segmentation_detects_multiple_lines():
    img = Image.new("RGB", (900, 400), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((80, 60, 720, 88), fill="black")
    draw.rectangle((80, 170, 650, 198), fill="black")
    draw.rectangle((80, 280, 700, 308), fill="black")

    crops = TrOCREngine.segment_handwritten_lines(img)
    assert len(crops) >= 2
