"""Lazy-loaded TrOCR handwriting recognition engine using Hugging Face Transformers & PyTorch."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from backend.config import DEFAULT_CONFIG, SUPPORTED_LANGUAGES


@dataclass
class TrOCRStatus:
    dependencies_installed: bool
    model_name: str
    loaded_in_memory: bool
    device: str
    message: str


@dataclass
class TrOCRPageResult:
    text: str
    lines_processed: int
    model_used: str
    warnings: List[str]
    supported: bool = True


class TrOCREngine:
    """Manages lazy loading and session-level caching of Hugging Face TrOCR."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or DEFAULT_CONFIG.trocr_model
        self._lock = threading.Lock()
        self._processor = None
        self._model = None
        self._device: str = "cpu"
        self._load_error: Optional[str] = None

    def check_dependencies(self) -> Tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401

            return True, "PyTorch and Hugging Face Transformers are installed."
        except ImportError as exc:
            return (
                False,
                f"TrOCR handwriting dependencies are missing ({exc}). "
                "Install them with: pip install torch transformers sentencepiece",
            )

    def get_status(self) -> TrOCRStatus:
        deps_ok, dep_msg = self.check_dependencies()
        loaded = self._model is not None and self._processor is not None
        if not deps_ok:
            msg = dep_msg
        elif self._load_error:
            msg = f"Last load error: {self._load_error}"
        elif loaded:
            msg = f"Loaded `{self.model_name}` in session cache on {self._device}."
        else:
            msg = f"Ready (lazy-loaded on demand; `{self.model_name}` is not loaded at startup)."
        return TrOCRStatus(
            dependencies_installed=deps_ok,
            model_name=self.model_name,
            loaded_in_memory=loaded,
            device=self._device,
            message=msg,
        )

    def is_script_supported(self, language: str) -> Tuple[bool, str]:
        """Standard microsoft/trocr-*-handwritten models only recognize Latin/English scripts."""
        spec = SUPPORTED_LANGUAGES.get(language)
        model_lower = self.model_name.lower()
        is_default_latin_model = "microsoft/trocr" in model_lower
        if spec and not spec.trocr_latin_supported and is_default_latin_model:
            return (
                False,
                f"The configured TrOCR model (`{self.model_name}`) is trained for English/Latin handwriting "
                f"and cannot reliably recognize handwritten {language} ({spec.native_name}) script. "
                "To avoid returning fabricated text, TrOCR inference was skipped for this language. "
                "Use Tesseract OCR for printed regional-script scans, or configure a script-specific "
                "TrOCR checkpoint via TROCR_MODEL in .env.",
            )
        return True, ""

    def _ensure_loaded(self) -> Tuple[bool, str]:
        if self._model is not None and self._processor is not None:
            return True, ""

        deps_ok, dep_msg = self.check_dependencies()
        if not deps_ok:
            self._load_error = dep_msg
            return False, dep_msg

        with self._lock:
            if self._model is not None and self._processor is not None:
                return True, ""
            try:
                import torch
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                self._processor = TrOCRProcessor.from_pretrained(self.model_name)
                self._model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
                self._model.to(self._device)
                self._model.eval()
                self._load_error = None
                return True, ""
            except MemoryError:
                msg = (
                    f"Insufficient memory to load `{self.model_name}`. "
                    "Try setting TROCR_MODEL=microsoft/trocr-small-handwritten in .env."
                )
                self._load_error = msg
                return False, msg
            except Exception as exc:
                msg = (
                    f"Failed to download or initialize TrOCR model `{self.model_name}`: {exc}. "
                    "Verify internet connectivity or local Hugging Face cache."
                )
                self._load_error = msg
                return False, msg

    @staticmethod
    def segment_handwritten_lines(pil_image: Image.Image) -> List[Image.Image]:
        """Segment a page image into horizontal text-line crops suitable for TrOCR."""
        rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
        arr = np.array(rgb)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        # Invert binary ink mask for horizontal projection profile
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        binary_inv = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            25,
            12,
        )

        # Connect strokes horizontally so words form solid lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        dilated = cv2.dilate(binary_inv, kernel, iterations=1)

        row_sums = np.sum(dilated > 0, axis=1)
        h, w = gray.shape
        threshold = max(8, int(w * 0.015))

        line_bands: List[Tuple[int, int]] = []
        in_band = False
        start_y = 0
        for y, val in enumerate(row_sums):
            if val >= threshold and not in_band:
                in_band = True
                start_y = y
            elif val < threshold and in_band:
                in_band = False
                if y - start_y >= 12:
                    line_bands.append((start_y, y))
        if in_band and h - start_y >= 12:
            line_bands.append((start_y, h))

        crops: List[Image.Image] = []
        pad_y = 8
        for y1, y2 in line_bands[:45]:
            top = max(0, y1 - pad_y)
            bottom = min(h, y2 + pad_y)
            band_mask = binary_inv[top:bottom, :]
            cols = np.where(np.sum(band_mask > 0, axis=0) > 0)[0]
            if len(cols) < 10:
                continue
            left = max(0, int(cols[0]) - 10)
            right = min(w, int(cols[-1]) + 10)
            crop = rgb.crop((left, top, right, bottom))
            crops.append(crop)

        # If page appears to be a single handwritten strip/snippet, pass whole image
        if not crops and np.sum(binary_inv > 0) > 50:
            crops.append(rgb)

        return crops

    def recognize_page(self, pil_image: Image.Image, language: str = "English") -> TrOCRPageResult:
        """Recognize handwritten lines on a page image using cached TrOCR."""
        warnings: List[str] = []
        script_ok, script_msg = self.is_script_supported(language)
        if not script_ok:
            return TrOCRPageResult(
                text="",
                lines_processed=0,
                model_used=self.model_name,
                warnings=[script_msg],
                supported=False,
            )

        loaded, err = self._ensure_loaded()
        if not loaded:
            return TrOCRPageResult(
                text="",
                lines_processed=0,
                model_used=self.model_name,
                warnings=[err],
                supported=False,
            )

        lines = self.segment_handwritten_lines(pil_image)
        if not lines:
            return TrOCRPageResult(
                text="",
                lines_processed=0,
                model_used=self.model_name,
                warnings=["No handwritten text lines detected on this page."],
                supported=True,
            )

        import torch

        recognized_lines: List[str] = []
        batch_size = 4
        try:
            with torch.no_grad():
                for idx in range(0, len(lines), batch_size):
                    batch = lines[idx : idx + batch_size]
                    pixel_values = self._processor(images=batch, return_tensors="pt").pixel_values
                    pixel_values = pixel_values.to(self._device)
                    generated_ids = self._model.generate(pixel_values, max_new_tokens=96)
                    decoded = self._processor.batch_decode(generated_ids, skip_special_tokens=True)
                    for line_txt in decoded:
                        cleaned = line_txt.strip()
                        if cleaned:
                            recognized_lines.append(cleaned)
        except Exception as exc:
            warnings.append(f"TrOCR inference error: {exc}")

        return TrOCRPageResult(
            text="\n".join(recognized_lines),
            lines_processed=len(lines),
            model_used=self.model_name,
            warnings=warnings,
            supported=True,
        )


TROCR_ENGINE = TrOCREngine()
