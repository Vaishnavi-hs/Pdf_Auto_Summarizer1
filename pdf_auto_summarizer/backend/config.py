"""Central configuration, language metadata, limits, and temporary file hygiene."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent

# Load .env from project root or pdf_auto_summarizer directory (never fails if absent)
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(BASE_DIR / ".env", override=False)

ASSETS_DIR = BASE_DIR / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
IMAGES_DIR = ASSETS_DIR / "images"
SAMPLES_DIR = BASE_DIR / "samples"


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    iso_code: str
    tesseract_code: str
    native_name: str
    font_regular: str
    font_bold: str
    unicode_range: Optional[tuple[int, int]] = None
    trocr_latin_supported: bool = False


SUPPORTED_LANGUAGES: Dict[str, LanguageSpec] = {
    "English": LanguageSpec(
        name="English",
        iso_code="en",
        tesseract_code="eng",
        native_name="English",
        font_regular="NotoSans-Regular.ttf",
        font_bold="NotoSans-Bold.ttf",
        unicode_range=(0x0041, 0x007A),
        trocr_latin_supported=True,
    ),
    "Kannada": LanguageSpec(
        name="Kannada",
        iso_code="kn",
        tesseract_code="kan",
        native_name="ಕನ್ನಡ",
        font_regular="NotoSansKannada-Regular.ttf",
        font_bold="NotoSansKannada-Bold.ttf",
        unicode_range=(0x0C80, 0x0CFF),
        trocr_latin_supported=False,
    ),
    "Hindi": LanguageSpec(
        name="Hindi",
        iso_code="hi",
        tesseract_code="hin",
        native_name="हिन्दी",
        font_regular="NotoSansDevanagari-Regular.ttf",
        font_bold="NotoSansDevanagari-Bold.ttf",
        unicode_range=(0x0900, 0x097F),
        trocr_latin_supported=False,
    ),
    "Tamil": LanguageSpec(
        name="Tamil",
        iso_code="ta",
        tesseract_code="tam",
        native_name="தமிழ்",
        font_regular="NotoSansTamil-Regular.ttf",
        font_bold="NotoSansTamil-Bold.ttf",
        unicode_range=(0x0B80, 0x0BFF),
        trocr_latin_supported=False,
    ),
    "Telugu": LanguageSpec(
        name="Telugu",
        iso_code="te",
        tesseract_code="tel",
        native_name="తెలుగు",
        font_regular="NotoSansTelugu-Regular.ttf",
        font_bold="NotoSansTelugu-Bold.ttf",
        unicode_range=(0x0C00, 0x0C7F),
        trocr_latin_supported=False,
    ),
}

LANGUAGE_NAMES: List[str] = list(SUPPORTED_LANGUAGES.keys())
SOURCE_LANGUAGE_CHOICES: List[str] = ["Auto-detect"] + LANGUAGE_NAMES
SUMMARY_STYLES: List[str] = ["TL;DR", "Key Points", "Detailed Summary"]
SUMMARY_LENGTHS: List[str] = ["Short", "Medium", "Long"]
ENGINE_CHOICES: List[str] = ["Automatic", "Gemini AI", "Local NLP"]


@dataclass
class AppConfig:
    """Runtime limits and configurable model/processing parameters."""

    max_file_size_mb: float = float(os.getenv("MAX_FILE_SIZE_MB", "25"))
    max_pages: int = int(os.getenv("MAX_PAGES", "100"))
    ocr_dpi: int = int(os.getenv("OCR_DPI", "200"))
    trocr_dpi: int = int(os.getenv("TROCR_DPI", "180"))
    min_selectable_chars_per_page: int = int(os.getenv("MIN_SELECTABLE_CHARS", "45"))
    processing_timeout_sec: int = int(os.getenv("PROCESSING_TIMEOUT_SEC", "180"))
    chunk_char_limit: int = int(os.getenv("CHUNK_CHAR_LIMIT", "14000"))
    qa_chunk_chars: int = int(os.getenv("QA_CHUNK_CHARS", "900"))
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
    trocr_model: str = os.getenv("TROCR_MODEL", "microsoft/trocr-base-handwritten")
    tesseract_cmd: Optional[str] = os.getenv("TESSERACT_CMD") or None


DEFAULT_CONFIG = AppConfig()


@dataclass(frozen=True)
class SampleDocument:
    key: str
    language: str
    native_label: str
    title: str
    description: str
    relative_path: str

    @property
    def path(self) -> Path:
        return SAMPLES_DIR / self.relative_path


SAMPLE_DOCUMENTS: List[SampleDocument] = [
    SampleDocument(
        key="english",
        language="English",
        native_label="English",
        title="Grid Modernization & Microgrid Storage Architecture",
        description="3-page technical report on distributed solar integration, battery energy storage systems, inverter stability, and resilience economics.",
        relative_path="english/renewable_microgrid_architecture.pdf",
    ),
    SampleDocument(
        key="kannada",
        language="Kannada",
        native_label="ಕನ್ನಡ",
        title="ಕರ್ನಾಟಕದಲ್ಲಿ ಸುಸ್ಥಿರ ಕೃಷಿ ಮತ್ತು ಜಲ ಸಂರಕ್ಷಣೆ",
        description="3-page Kannada report on precision drip irrigation, watershed restoration, soil organic carbon, and farmer cooperatives in Karnataka.",
        relative_path="kannada/karnataka_sustainable_agriculture.pdf",
    ),
    SampleDocument(
        key="hindi",
        language="Hindi",
        native_label="हिन्दी",
        title="भारत में डिजिटल सार्वजनिक अवसंरचना और समावेशी विकास",
        description="3-page Hindi policy brief on digital identity, instant payments, open health registries, and rural financial inclusion across India.",
        relative_path="hindi/india_digital_public_infrastructure.pdf",
    ),
    SampleDocument(
        key="tamil",
        language="Tamil",
        native_label="தமிழ்",
        title="தமிழ்நாட்டின் புதுப்பிக்கத்தக்க ஆற்றல் மற்றும் கடலோர பாதுகாப்பு",
        description="3-page Tamil environmental study on wind-solar hybrid corridors, mangrove restoration, and coastal resilience in Tamil Nadu.",
        relative_path="tamil/tamilnadu_renewable_coastal_conservation.pdf",
    ),
    SampleDocument(
        key="telugu",
        language="Telugu",
        native_label="తెలుగు",
        title="తెలుగు రాష్ట్రాలలో ఆధునిక ఆరోగ్య సంరక్షణ మరియు టెలిమెడిసిన్",
        description="3-page Telugu healthcare analysis on rural telemedicine hubs, electronic health records, preventive diagnostics, and maternal care.",
        relative_path="telugu/telugu_rural_telemedicine_healthcare.pdf",
    ),
]


def resolve_font_path(language: str, bold: bool = False) -> Optional[Path]:
    """Locate the bundled or system Unicode TTF font for a given language."""
    spec = SUPPORTED_LANGUAGES.get(language, SUPPORTED_LANGUAGES["English"])
    filename = spec.font_bold if bold else spec.font_regular

    candidates = [
        FONTS_DIR / filename,
        Path("/usr/share/fonts/truetype/noto") / filename,
        Path("C:/Windows/Fonts") / filename,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    # Fallback to English Noto Sans if specific script bold font missing
    if bold:
        return resolve_font_path(language, bold=False)
    fallback = FONTS_DIR / "NotoSans-Regular.ttf"
    if fallback.exists():
        return fallback
    return None


def get_font_availability() -> Dict[str, bool]:
    """Check whether each supported language has a verified Unicode TTF font."""
    return {lang: resolve_font_path(lang) is not None for lang in LANGUAGE_NAMES}


class TempFileManager:
    """Tracks temporary session files and deletes them safely on cleanup."""

    def __init__(self, prefix: str = "pdf_auto_summarizer_") -> None:
        self._root_dir = Path(tempfile.mkdtemp(prefix=prefix))
        self._tracked_files: set[Path] = set()
        atexit.register(self.cleanup_all)

    @property
    def root_dir(self) -> Path:
        self._root_dir.mkdir(parents=True, exist_ok=True)
        return self._root_dir

    def create_temp_file(self, suffix: str = "", prefix: str = "doc_") -> Path:
        self._root_dir.mkdir(parents=True, exist_ok=True)
        fd, path_str = tempfile.mkstemp(suffix=suffix, prefix=prefix, dir=str(self._root_dir))
        os.close(fd)
        path = Path(path_str)
        self._tracked_files.add(path)
        return path

    def stage_upload(self, source_path: str | Path) -> Path:
        """Copy an uploaded file into ephemeral session storage so originals are untouched."""
        src = Path(source_path)
        safe_suffix = src.suffix.lower() if src.suffix else ".pdf"
        dst = self.create_temp_file(suffix=safe_suffix, prefix="upload_")
        shutil.copy2(src, dst)
        return dst

    def remove_file(self, path: Optional[str | Path]) -> None:
        if not path:
            return
        p = Path(path)
        try:
            if p.exists() and p.is_file():
                p.unlink()
        except OSError:
            pass
        finally:
            self._tracked_files.discard(p)

    def cleanup_all(self) -> None:
        for p in list(self._tracked_files):
            self.remove_file(p)
        try:
            if self._root_dir.exists():
                shutil.rmtree(self._root_dir, ignore_errors=True)
        except OSError:
            pass


TEMP_MANAGER = TempFileManager()
