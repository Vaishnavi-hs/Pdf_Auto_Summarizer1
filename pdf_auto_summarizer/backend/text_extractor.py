"""Primary PDF validation and page-by-page extraction pipeline using PyMuPDF, Tesseract OCR, and TrOCR."""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pymupdf as fitz
from PIL import Image

from backend.config import AppConfig, DEFAULT_CONFIG
from backend.language_detector import LanguageDetectionResult, detect_language
from backend.ocr_engine import ocr_image
from backend.trocr_engine import TROCR_ENGINE


@dataclass
class PageExtraction:
    page_number: int
    text: str
    method: str  # "PyMuPDF", "Tesseract OCR", "TrOCR Handwriting", "Empty"
    char_count: int
    is_scanned: bool
    ocr_confidence: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class DocumentExtractionResult:
    file_name: str
    file_size_bytes: int
    total_pages: int
    processed_pages: int
    pages: List[PageExtraction]
    full_text: str
    detected_language: LanguageDetectionResult
    extraction_summary: str
    ocr_used: bool
    trocr_used: bool
    limit_reached: bool
    warnings: List[str] = field(default_factory=list)
    processing_seconds: float = 0.0

    @property
    def page_map(self) -> Dict[int, str]:
        return {p.page_number: p.text for p in self.pages}

    @property
    def total_characters(self) -> int:
        return sum(p.char_count for p in self.pages)


class PDFValidationError(ValueError):
    """Raised when an uploaded file is not a valid, readable, or permitted PDF."""


def validate_pdf_file(file_path: str | Path, config: AppConfig = DEFAULT_CONFIG) -> Tuple[int, int]:
    """Validate that file exists, has PDF signature, obeys size limits, and opens in PyMuPDF.

    Returns (file_size_bytes, total_page_count).
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise PDFValidationError("The selected file could not be found.")

    file_size = path.stat().st_size
    if file_size == 0:
        raise PDFValidationError("The uploaded file is empty (0 bytes).")

    max_bytes = int(config.max_file_size_mb * 1024 * 1024)
    if file_size > max_bytes:
        size_mb = file_size / (1024 * 1024)
        raise PDFValidationError(
            f"File size ({size_mb:.2f} MB) exceeds the configured limit of {config.max_file_size_mb:.0f} MB."
        )

    with path.open("rb") as fh:
        header = fh.read(1024)
    if b"%PDF-" not in header:
        raise PDFValidationError("Invalid PDF file: missing `%PDF-` header signature.")

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise PDFValidationError(f"Unable to open PDF with PyMuPDF: {exc}") from exc

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise PDFValidationError(
                "This PDF is password-protected/encrypted. Please upload an unlocked PDF."
            )
        page_count = doc.page_count
        if page_count <= 0:
            raise PDFValidationError("The PDF contains zero pages.")
        return file_size, page_count
    finally:
        doc.close()


def _clean_extracted_text(raw: str) -> str:
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Remove NULL bytes and non-XML ASCII control characters while preserving tabs/newlines
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _has_meaningful_selectable_text(text: str, min_chars: int) -> bool:
    """Determine whether a PDF page already has sufficient clean selectable text."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False

    # Reject garbage CMap output dominated by replacement characters or non-letter symbols
    replacement_count = stripped.count("\ufffd")
    if replacement_count / max(len(stripped), 1) > 0.10:
        return False

    meaningful_chars = sum(
        1
        for ch in stripped
        if ch.isalnum() or (0x0900 <= ord(ch) <= 0x0DFF)
    )
    if meaningful_chars < max(20, int(min_chars * 0.55)):
        return False
    return True


def _render_page_to_pil(page: fitz.Page, dpi: int) -> Image.Image:
    """Render a single PDF page to a Pillow RGB image at controlled DPI and release pixmap immediately."""
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    try:
        img_bytes = pix.tobytes("png")
    finally:
        pix = None
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def extract_pdf(
    file_path: str | Path,
    source_language: str = "Auto-detect",
    use_handwriting_trocr: bool = False,
    force_ocr: bool = False,
    display_name: Optional[str] = None,
    config: AppConfig = DEFAULT_CONFIG,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> DocumentExtractionResult:
    """Extract text page by page using PyMuPDF first, running OCR/TrOCR only where needed."""
    start_time = time.perf_counter()
    path = Path(file_path)
    file_size, total_pages = validate_pdf_file(path, config=config)

    warnings: List[str] = []
    limit_reached = False
    pages_to_process = total_pages
    if total_pages > config.max_pages:
        pages_to_process = config.max_pages
        limit_reached = True
        warnings.append(
            f"Document has {total_pages} pages, which exceeds the configured limit of {config.max_pages} pages. "
            f"Only the first {pages_to_process} pages were processed (no silent truncation)."
        )

    ocr_language_hint = "English" if source_language == "Auto-detect" else source_language
    page_results: List[PageExtraction] = []
    pymupdf_pages = 0
    ocr_pages = 0
    trocr_pages = 0

    doc = fitz.open(str(path))
    try:
        # Quick first-pass language check on selectable text if Auto-detect is selected
        if source_language == "Auto-detect":
            preview_chunks = []
            for p_idx in range(min(3, pages_to_process)):
                preview_chunks.append(doc[p_idx].get_text("text") or "")
            preview_text = "\n".join(preview_chunks)
            if len(preview_text.strip()) >= 40:
                ocr_language_hint = detect_language(preview_text, "Auto-detect").language

        for idx in range(pages_to_process):
            elapsed = time.perf_counter() - start_time
            if elapsed > config.processing_timeout_sec:
                limit_reached = True
                warnings.append(
                    f"Processing time limit ({config.processing_timeout_sec}s) reached after page {idx}. "
                    f"Processed {idx} of {total_pages} pages."
                )
                break

            page_num = idx + 1
            if progress_cb:
                progress_cb(
                    round((idx / max(pages_to_process, 1)) * 0.75, 3),
                    f"Extracting page {page_num} of {pages_to_process}...",
                )

            page = doc[idx]
            page_warnings: List[str] = []
            selectable_text = _clean_extracted_text(page.get_text("text") or "")
            has_selectable = _has_meaningful_selectable_text(
                selectable_text,
                min_chars=config.min_selectable_chars_per_page,
            )

            # Path 1: Explicit TrOCR handwriting recognition requested by user
            if use_handwriting_trocr and (force_ocr or not has_selectable):
                if progress_cb:
                    progress_cb(
                        round((idx / max(pages_to_process, 1)) * 0.75, 3),
                        f"Running TrOCR handwriting recognition on page {page_num}...",
                    )
                page_img = _render_page_to_pil(page, dpi=config.trocr_dpi)
                try:
                    trocr_res = TROCR_ENGINE.recognize_page(page_img, language=ocr_language_hint)
                finally:
                    page_img.close()

                page_warnings.extend(trocr_res.warnings)
                if trocr_res.supported and trocr_res.text.strip():
                    trocr_pages += 1
                    cleaned = _clean_extracted_text(trocr_res.text)
                    page_results.append(
                        PageExtraction(
                            page_number=page_num,
                            text=cleaned,
                            method="TrOCR Handwriting",
                            char_count=len(cleaned),
                            is_scanned=True,
                            warnings=page_warnings,
                        )
                    )
                    continue
                elif selectable_text:
                    # Keep selectable text if TrOCR was unsupported for the script
                    pymupdf_pages += 1
                    page_results.append(
                        PageExtraction(
                            page_number=page_num,
                            text=selectable_text,
                            method="PyMuPDF",
                            char_count=len(selectable_text),
                            is_scanned=False,
                            warnings=page_warnings,
                        )
                    )
                    continue
                else:
                    page_results.append(
                        PageExtraction(
                            page_number=page_num,
                            text="",
                            method="Empty",
                            char_count=0,
                            is_scanned=True,
                            warnings=page_warnings,
                        )
                    )
                    continue

            # Path 2: Clean selectable text exists and OCR is not forced -> skip OCR for efficiency!
            if has_selectable and not force_ocr:
                pymupdf_pages += 1
                page_results.append(
                    PageExtraction(
                        page_number=page_num,
                        text=selectable_text,
                        method="PyMuPDF",
                        char_count=len(selectable_text),
                        is_scanned=False,
                    )
                )
                continue

            # Path 3: Scanned / image-based page (or forced OCR) -> run Tesseract OCR
            if progress_cb:
                progress_cb(
                    round((idx / max(pages_to_process, 1)) * 0.75, 3),
                    f"Running Tesseract OCR on scanned page {page_num} ({ocr_language_hint})...",
                )
            page_img = _render_page_to_pil(page, dpi=config.ocr_dpi)
            try:
                ocr_res = ocr_image(page_img, language=ocr_language_hint)
            finally:
                page_img.close()

            page_warnings.extend(ocr_res.warnings)
            cleaned_ocr = _clean_extracted_text(ocr_res.text)
            if len(cleaned_ocr) >= len(selectable_text) and cleaned_ocr:
                ocr_pages += 1
                page_results.append(
                    PageExtraction(
                        page_number=page_num,
                        text=cleaned_ocr,
                        method="Tesseract OCR",
                        char_count=len(cleaned_ocr),
                        is_scanned=True,
                        ocr_confidence=ocr_res.confidence,
                        warnings=page_warnings,
                    )
                )
            elif selectable_text:
                pymupdf_pages += 1
                page_results.append(
                    PageExtraction(
                        page_number=page_num,
                        text=selectable_text,
                        method="PyMuPDF",
                        char_count=len(selectable_text),
                        is_scanned=False,
                        warnings=page_warnings,
                    )
                )
            else:
                page_results.append(
                    PageExtraction(
                        page_number=page_num,
                        text="",
                        method="Empty",
                        char_count=0,
                        is_scanned=True,
                        warnings=page_warnings or ["No readable text could be extracted from this page."],
                    )
                )
    finally:
        doc.close()

    # Aggregate unique warnings cleanly
    for p in page_results:
        for w in p.warnings:
            if w not in warnings:
                warnings.append(w)

    full_text = "\n\n".join(
        f"[Page {p.page_number}]\n{p.text}" for p in page_results if p.text.strip()
    )
    plain_for_lang = "\n".join(p.text for p in page_results if p.text.strip())
    detected = detect_language(plain_for_lang, preferred_hint=source_language)

    methods_used: List[str] = []
    if pymupdf_pages:
        methods_used.append(f"PyMuPDF ({pymupdf_pages}p)")
    if ocr_pages:
        methods_used.append(f"Tesseract OCR ({ocr_pages}p)")
    if trocr_pages:
        methods_used.append(f"TrOCR Handwriting ({trocr_pages}p)")
    extraction_summary = " + ".join(methods_used) if methods_used else "No extractable text"

    if progress_cb:
        progress_cb(0.85, "Extraction complete.")

    return DocumentExtractionResult(
        file_name=display_name or path.name,
        file_size_bytes=file_size,
        total_pages=total_pages,
        processed_pages=len(page_results),
        pages=page_results,
        full_text=full_text,
        detected_language=detected,
        extraction_summary=extraction_summary,
        ocr_used=ocr_pages > 0,
        trocr_used=trocr_pages > 0,
        limit_reached=limit_reached,
        warnings=warnings,
        processing_seconds=round(time.perf_counter() - start_time, 2),
    )
