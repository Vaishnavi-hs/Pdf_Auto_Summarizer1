"""Tesseract OCR engine with OpenCV/Pillow image preprocessing and language-pack verification."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from backend.config import DEFAULT_CONFIG, SUPPORTED_LANGUAGES

try:
    import pytesseract

    _HAS_PYTESSERACT = True
except Exception:
    pytesseract = None
    _HAS_PYTESSERACT = False


WINDOWS_TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


@dataclass
class OCRStatus:
    available: bool
    executable_path: Optional[str]
    version: Optional[str]
    installed_languages: List[str]
    message: str


@dataclass
class PageOCRResult:
    text: str
    language_used: str
    confidence: float
    rotation_applied: int
    warnings: List[str]


def _configure_tesseract_executable() -> Optional[str]:
    """Locate and bind the Tesseract binary on Linux, macOS, or Windows."""
    if not _HAS_PYTESSERACT:
        return None

    configured = DEFAULT_CONFIG.tesseract_cmd or os.getenv("TESSERACT_CMD")
    if configured and os.path.isfile(configured):
        pytesseract.pytesseract.tesseract_cmd = configured
        return configured

    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return found

    for win_path in WINDOWS_TESSERACT_CANDIDATES:
        if os.path.isfile(win_path):
            pytesseract.pytesseract.tesseract_cmd = win_path
            return win_path

    return None


def get_ocr_status() -> OCRStatus:
    """Check whether Tesseract executable and language packs are installed."""
    if not _HAS_PYTESSERACT:
        return OCRStatus(
            available=False,
            executable_path=None,
            version=None,
            installed_languages=[],
            message=(
                "Python package `pytesseract` is not installed. "
                "Install it with `pip install pytesseract` and install the Tesseract OCR binary."
            ),
        )

    exe = _configure_tesseract_executable()
    if not exe:
        return OCRStatus(
            available=False,
            executable_path=None,
            version=None,
            installed_languages=[],
            message=(
                "Tesseract OCR executable was not found in PATH. "
                "On Windows, install UB Mannheim Tesseract OCR and add it to PATH or set TESSERACT_CMD in .env. "
                "On Ubuntu/Debian, run: sudo apt-get install tesseract-ocr tesseract-ocr-kan tesseract-ocr-hin tesseract-ocr-tam tesseract-ocr-tel"
            ),
        )

    try:
        version = str(pytesseract.get_tesseract_version())
        langs = sorted(pytesseract.get_languages(config=""))
        return OCRStatus(
            available=True,
            executable_path=exe,
            version=version,
            installed_languages=langs,
            message=f"Tesseract {version} ready with {len(langs)} language packs.",
        )
    except Exception as exc:
        return OCRStatus(
            available=False,
            executable_path=exe,
            version=None,
            installed_languages=[],
            message=f"Tesseract binary found at {exe}, but failed to initialize: {exc}",
        )


def check_language_pack(language: str, status: Optional[OCRStatus] = None) -> Tuple[bool, str, str]:
    """Verify whether the requested language pack is installed in Tesseract.

    Returns (is_available, tess_code, guidance_message).
    """
    status = status or get_ocr_status()
    spec = SUPPORTED_LANGUAGES.get(language, SUPPORTED_LANGUAGES["English"])
    code = spec.tesseract_code

    if not status.available:
        return False, code, status.message

    if code in status.installed_languages:
        # Pair Indic scripts with eng so mixed Latin headings/numbers also decode cleanly
        combined = f"{code}+eng" if code != "eng" and "eng" in status.installed_languages else code
        return True, combined, ""

    guidance = (
        f"Tesseract language pack `{code}` for {language} is missing. "
        f"Installed packs: {', '.join(status.installed_languages) or 'none'}. "
        f"Download `{code}.traineddata` from https://github.com/tesseract-ocr/tessdata_fast "
        f"into your Tesseract `tessdata` folder (or run `sudo apt-get install tesseract-ocr-{code}` on Debian/Ubuntu)."
    )
    return False, code, guidance


def _correct_orientation(pil_image: Image.Image, installed_langs: List[str]) -> Tuple[Image.Image, int]:
    """Use Tesseract OSD when available to detect and correct 90/180/270-degree page rotations."""
    if not _HAS_PYTESSERACT or "osd" not in installed_langs:
        return pil_image, 0
    try:
        osd = pytesseract.image_to_osd(pil_image, output_type=pytesseract.Output.DICT)
        rotate = int(osd.get("rotate", 0) or 0)
        conf = float(osd.get("orientation_conf", 0.0) or 0.0)
        if rotate in (90, 180, 270) and conf >= 3.0:
            corrected = pil_image.rotate(-rotate, expand=True, fillcolor="white")
            return corrected, rotate
    except Exception:
        pass
    return pil_image, 0


def preprocess_for_ocr(pil_image: Image.Image) -> Image.Image:
    """Enhance scanned document legibility with Pillow + OpenCV without distorting Indic diacritics."""
    rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
    arr = np.array(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Upscale small scans so thin vowel signs/matras remain intact
    height, width = gray.shape[:2]
    if width < 1200:
        scale = min(2.0, 1400.0 / max(width, 1))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Mild contrast normalization (CLAHE) for uneven illumination/shadows
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Mild denoising without destroying fine diacritic strokes
    denoised = cv2.bilateralFilter(enhanced, d=5, sigmaColor=40, sigmaSpace=40)

    # Adaptive binarization only when image has noticeable background noise/darkness
    mean_val = float(np.mean(denoised))
    std_val = float(np.std(denoised))
    if mean_val < 215 and std_val > 20:
        processed = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )
    else:
        _, processed = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return Image.fromarray(processed)


def ocr_image(pil_image: Image.Image, language: str = "English") -> PageOCRResult:
    """Run Tesseract OCR on a single page image with preprocessing and orientation correction."""
    warnings: List[str] = []
    status = get_ocr_status()
    if not status.available:
        return PageOCRResult(
            text="",
            language_used=language,
            confidence=0.0,
            rotation_applied=0,
            warnings=[status.message],
        )

    pack_ok, tess_code, guidance = check_language_pack(language, status=status)
    if not pack_ok:
        warnings.append(guidance)
        if "eng" in status.installed_languages:
            tess_code = "eng"
            warnings.append("Fell back to English (`eng`) OCR pack because the requested regional pack is missing.")
        else:
            return PageOCRResult(
                text="",
                language_used=language,
                confidence=0.0,
                rotation_applied=0,
                warnings=warnings,
            )

    oriented_img, rotation = _correct_orientation(pil_image, status.installed_languages)
    prepped = preprocess_for_ocr(oriented_img)

    try:
        config = "--oem 3 --psm 6"
        data = pytesseract.image_to_data(
            prepped,
            lang=tess_code,
            config=config,
            output_type=pytesseract.Output.DICT,
        )
        raw_text = pytesseract.image_to_string(prepped, lang=tess_code, config=config)
        confs = [float(c) for c in data.get("conf", []) if str(c).strip() not in ("", "-1")]
        avg_conf = round(sum(confs) / len(confs), 1) if confs else 0.0
        cleaned = re.sub(r"[ \t]+\n", "\n", raw_text)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return PageOCRResult(
            text=cleaned,
            language_used=tess_code,
            confidence=avg_conf,
            rotation_applied=rotation,
            warnings=warnings,
        )
    except Exception as exc:
        warnings.append(f"Tesseract OCR error: {exc}")
        return PageOCRResult(
            text="",
            language_used=tess_code,
            confidence=0.0,
            rotation_applied=rotation,
            warnings=warnings,
        )


def get_supported_ocr_matrix() -> Dict[str, bool]:
    """Return a map of supported app language -> whether Tesseract pack is installed."""
    status = get_ocr_status()
    if not status.available:
        return {lang: False for lang in SUPPORTED_LANGUAGES}
    return {
        lang: spec.tesseract_code in status.installed_languages
        for lang, spec in SUPPORTED_LANGUAGES.items()
    }
