"""Unicode script & statistical language detection for English, Kannada, Hindi, Tamil, and Telugu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from backend.config import SUPPORTED_LANGUAGES

try:
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0
    _HAS_LANGDETECT = True
except Exception:
    _HAS_LANGDETECT = False


SCRIPT_RANGES = {
    "Kannada": (0x0C80, 0x0CFF),
    "Hindi": (0x0900, 0x097F),
    "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F),
}

ISO_TO_LANGUAGE = {
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
}


@dataclass(frozen=True)
class LanguageDetectionResult:
    language: str
    confidence: float
    method: str
    script_counts: Dict[str, int]


def count_scripts(text: str) -> Dict[str, int]:
    """Count characters belonging to supported Indic scripts and Latin letters."""
    counts = {"English": 0, "Kannada": 0, "Hindi": 0, "Tamil": 0, "Telugu": 0}
    for ch in text:
        cp = ord(ch)
        if 0x0041 <= cp <= 0x005A or 0x0061 <= cp <= 0x007A:
            counts["English"] += 1
            continue
        for lang, (start, end) in SCRIPT_RANGES.items():
            if start <= cp <= end:
                counts[lang] += 1
                break
    return counts


def detect_language(text: str, preferred_hint: str = "Auto-detect") -> LanguageDetectionResult:
    """Detect document language using Unicode script analysis with langdetect fallback.

    If `preferred_hint` is an explicit supported language (not 'Auto-detect'),
    returns it directly while still computing script statistics.
    """
    sample = (text or "")[:15000]
    counts = count_scripts(sample)

    if preferred_hint and preferred_hint != "Auto-detect" and preferred_hint in SUPPORTED_LANGUAGES:
        return LanguageDetectionResult(
            language=preferred_hint,
            confidence=1.0,
            method="user-selected",
            script_counts=counts,
        )

    indic_counts = {lang: counts[lang] for lang in SCRIPT_RANGES}
    total_indic = sum(indic_counts.values())
    total_latin = counts["English"]
    total_letters = total_indic + total_latin

    if total_letters == 0:
        return LanguageDetectionResult(
            language="English",
            confidence=0.0,
            method="default-empty",
            script_counts=counts,
        )

    # Indic scripts are unambiguous by Unicode block; prefer dominant Indic script when substantial
    if total_indic > 0:
        best_indic = max(indic_counts, key=lambda k: indic_counts[k])
        if indic_counts[best_indic] >= 25 or (indic_counts[best_indic] / max(total_letters, 1)) >= 0.20:
            conf = round(indic_counts[best_indic] / max(total_letters, 1), 3)
            return LanguageDetectionResult(
                language=best_indic,
                confidence=min(1.0, max(conf, 0.75)),
                method="unicode-script",
                script_counts=counts,
            )

    if _HAS_LANGDETECT and len(sample.strip()) >= 30:
        try:
            iso = detect(sample)
            mapped = ISO_TO_LANGUAGE.get(iso)
            if mapped:
                return LanguageDetectionResult(
                    language=mapped,
                    confidence=0.85,
                    method="langdetect",
                    script_counts=counts,
                )
        except Exception:
            pass

    return LanguageDetectionResult(
        language="English",
        confidence=round(total_latin / max(total_letters, 1), 3),
        method="latin-fallback",
        script_counts=counts,
    )


def get_tesseract_lang_code(language: str) -> str:
    spec = SUPPORTED_LANGUAGES.get(language, SUPPORTED_LANGUAGES["English"])
    return spec.tesseract_code
