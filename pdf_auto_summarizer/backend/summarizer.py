"""Hybrid summarization orchestrator with deterministic Gemini -> Local NLP fallback and result caching."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from backend.gemini_service import GEMINI_SERVICE, GeminiService, GeminiServiceError
from backend.local_nlp import summarize_locally
from backend.pdf_processor import ProcessedDocument


@dataclass
class PipelineStatuses:
    text_extracted: bool
    text_extracted_detail: str
    ocr_recognized: bool
    ocr_recognized_detail: str
    summarized: bool
    summarized_detail: str
    translated: bool
    translated_detail: str


@dataclass
class SummaryResponse:
    document_title: str
    style: str
    length: str
    source_language: str
    output_language: str
    actual_output_language: str
    summary_text: str
    key_points: List[str]
    important_terms: List[str]
    page_references: List[str]
    engine_used: str
    extraction_method: str
    fallback_triggered: bool
    notices: List[str] = field(default_factory=list)
    statuses: Optional[PipelineStatuses] = None


class HybridSummarizer:
    """Implements Automatic / Gemini AI / Local NLP routing with transparent status tracking."""

    def __init__(
        self,
        gemini_service: Optional[GeminiService] = None,
        max_cache_entries: int = 24,
    ) -> None:
        self.gemini = gemini_service or GEMINI_SERVICE
        self._max_cache = max_cache_entries
        self._cache: OrderedDict[Tuple[str, str, str, str, str, str], SummaryResponse] = OrderedDict()

    def _build_statuses(
        self,
        doc: ProcessedDocument,
        summarized_ok: bool,
        summarized_detail: str,
        translated_ok: bool,
        translated_detail: str,
    ) -> PipelineStatuses:
        ext = doc.extraction
        has_text = ext.total_characters > 0
        if ext.trocr_used:
            ocr_detail = f"Recognized via {ext.extraction_summary}"
            ocr_ok = True
        elif ext.ocr_used:
            ocr_detail = f"Scanned pages recognized via {ext.extraction_summary}"
            ocr_ok = True
        else:
            ocr_detail = "Not required (selectable text extracted directly by PyMuPDF)"
            ocr_ok = False

        return PipelineStatuses(
            text_extracted=has_text,
            text_extracted_detail=(
                f"{ext.total_characters:,} characters across {ext.processed_pages}/{ext.total_pages} pages"
                if has_text
                else "No readable text extracted"
            ),
            ocr_recognized=ocr_ok,
            ocr_recognized_detail=ocr_detail,
            summarized=summarized_ok,
            summarized_detail=summarized_detail,
            translated=translated_ok,
            translated_detail=translated_detail,
        )

    def summarize(
        self,
        processed_doc: ProcessedDocument,
        style: str = "Detailed Summary",
        length: str = "Medium",
        engine_preference: str = "Automatic",
        output_language: str = "English",
        force_regenerate: bool = False,
    ) -> SummaryResponse:
        extraction = processed_doc.extraction
        source_lang = extraction.detected_language.language
        requested_out_lang = output_language or source_lang
        cache_key = (
            processed_doc.content_hash,
            style,
            length,
            engine_preference,
            source_lang,
            requested_out_lang,
        )

        if not force_regenerate and cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        notices: List[str] = list(extraction.warnings)
        fallback_triggered = False

        # Determine whether to attempt Gemini
        want_gemini = engine_preference in ("Automatic", "Gemini AI")
        if want_gemini and self.gemini.is_configured():
            try:
                gem = self.gemini.summarize(
                    extraction=extraction,
                    style=style,
                    length=length,
                    source_language=source_lang,
                    output_language=requested_out_lang,
                )
                translated_ok = requested_out_lang != source_lang
                translated_detail = (
                    f"Translated from {source_lang} to {requested_out_lang} via Gemini AI"
                    if translated_ok
                    else f"Same as source language ({source_lang})"
                )
                result = SummaryResponse(
                    document_title=extraction.file_name,
                    style=style,
                    length=length,
                    source_language=source_lang,
                    output_language=requested_out_lang,
                    actual_output_language=requested_out_lang,
                    summary_text=gem.summary_text,
                    key_points=gem.key_points,
                    important_terms=gem.important_terms,
                    page_references=gem.page_references,
                    engine_used=f"Gemini AI ({gem.model_used})",
                    extraction_method=extraction.extraction_summary,
                    fallback_triggered=False,
                    notices=notices,
                    statuses=self._build_statuses(
                        processed_doc,
                        summarized_ok=True,
                        summarized_detail=f"Abstractive summary generated by Gemini ({gem.model_used})",
                        translated_ok=translated_ok,
                        translated_detail=translated_detail,
                    ),
                )
                self._store_cache(cache_key, result)
                return result
            except GeminiServiceError as exc:
                fallback_triggered = True
                notices.append(f"Automatic fallback activated ({exc.category}): {exc}")
            except Exception as exc:
                fallback_triggered = True
                notices.append(f"Automatic fallback activated after Gemini error: {exc}")
        elif want_gemini and not self.gemini.is_configured():
            fallback_triggered = engine_preference == "Gemini AI"
            notices.append(
                "Gemini API is not configured (GEMINI_API_KEY not set). "
                "Running independent Local Python NLP summarizer."
            )

        # Independent Local NLP engine
        local = summarize_locally(
            extraction=extraction,
            style=style,
            length=length,
            output_language=requested_out_lang,
        )
        notices.extend(local.notices)

        translated_detail = (
            f"Not translated (remained in {local.language_used}; no translation engine active)"
            if requested_out_lang != source_lang
            else f"Same as source language ({local.language_used})"
        )
        engine_label = (
            f"{local.engine_label} [Auto-Fallback]"
            if fallback_triggered
            else local.engine_label
        )
        result = SummaryResponse(
            document_title=extraction.file_name,
            style=style,
            length=length,
            source_language=source_lang,
            output_language=requested_out_lang,
            actual_output_language=local.language_used,
            summary_text=local.summary_text,
            key_points=local.key_points,
            important_terms=local.important_terms,
            page_references=local.page_references,
            engine_used=engine_label,
            extraction_method=extraction.extraction_summary,
            fallback_triggered=fallback_triggered,
            notices=notices,
            statuses=self._build_statuses(
                processed_doc,
                summarized_ok=local.summarized_successfully,
                summarized_detail=(
                    f"Extractive summary generated by {local.engine_label}"
                    if local.summarized_successfully
                    else "Extracted text displayed due to local summarization limitation"
                ),
                translated_ok=False,
                translated_detail=translated_detail,
            ),
        )
        self._store_cache(cache_key, result)
        return result

    def _store_cache(self, key: Tuple[str, str, str, str, str, str], value: SummaryResponse) -> None:
        self._cache[key] = value
        while len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)


HYBRID_SUMMARIZER = HybridSummarizer()
