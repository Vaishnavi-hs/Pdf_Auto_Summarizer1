"""Optional Google Gemini AI integration using the official Python `google-genai` SDK."""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from backend.config import DEFAULT_CONFIG
from backend.text_extractor import DocumentExtractionResult

try:
    from google import genai
    from google.genai import types as genai_types

    _HAS_GOOGLE_GENAI = True
except Exception:
    genai = None
    genai_types = None
    _HAS_GOOGLE_GENAI = False


class GeminiServiceError(RuntimeError):
    """Structured error enabling deterministic automatic fallback to Local NLP."""

    def __init__(self, message: str, category: str = "api_error") -> None:
        super().__init__(message)
        self.category = category


@dataclass
class GeminiSummaryPayload:
    summary_text: str
    key_points: List[str]
    important_terms: List[str]
    page_references: List[str]
    model_used: str


def _classify_gemini_exception(exc: Exception) -> GeminiServiceError:
    raw = str(exc)
    low = raw.lower()
    if "429" in low or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
        return GeminiServiceError(
            "Gemini API quota or rate limit exceeded. Automatically switched to Local NLP.",
            category="quota",
        )
    if "timeout" in low or "timed out" in low or "deadline" in low:
        return GeminiServiceError(
            "Gemini API request timed out. Automatically switched to Local NLP.",
            category="timeout",
        )
    if "api_key_invalid" in low or "403" in low or "permission_denied" in low or "unauthenticated" in low:
        return GeminiServiceError(
            "Gemini API key was rejected or lacks permission. Check GEMINI_API_KEY in your environment.",
            category="auth",
        )
    if "503" in low or "502" in low or "unavailable" in low or "overloaded" in low:
        return GeminiServiceError(
            "Gemini API service is temporarily unavailable. Automatically switched to Local NLP.",
            category="unavailable",
        )
    if "connection" in low or "dns" in low or "network" in low or "ssl" in low or "proxy" in low:
        return GeminiServiceError(
            "Network error while contacting Gemini API. Automatically switched to Local NLP.",
            category="network",
        )
    return GeminiServiceError(f"Gemini API error: {raw[:240]}", category="api_error")


def _extract_json_block(raw_text: str) -> Any:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from Gemini.")
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    return json.loads(text)


class GeminiService:
    """Session-cached wrapper around the official `google-genai` Python SDK."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self._model_override = model_name
        self._lock = threading.Lock()
        self._client = None
        self._client_key_hash: Optional[str] = None

    @property
    def model_name(self) -> str:
        return self._model_override or os.getenv("GEMINI_MODEL", DEFAULT_CONFIG.gemini_model)

    def _get_api_key(self) -> Optional[str]:
        key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not key or key.upper().startswith("MY_") or key.upper() == "YOUR_GEMINI_API_KEY":
            return None
        return key

    def is_configured(self) -> bool:
        return _HAS_GOOGLE_GENAI and self._get_api_key() is not None

    def get_status_message(self) -> str:
        if not _HAS_GOOGLE_GENAI:
            return "SDK `google-genai` is not installed (Local NLP active)."
        if not self._get_api_key():
            return "GEMINI_API_KEY not configured (Local NLP fallback active)."
        return f"Configured with model `{self.model_name}` via official `google-genai` SDK."

    def _get_client(self):
        if not _HAS_GOOGLE_GENAI:
            raise GeminiServiceError("`google-genai` SDK is not installed.", category="not_configured")
        api_key = self._get_api_key()
        if not api_key:
            raise GeminiServiceError(
                "GEMINI_API_KEY is not configured in environment variables.",
                category="not_configured",
            )

        with self._lock:
            # Reuse cached client across requests unless key changed
            key_sig = f"{len(api_key)}:{api_key[:4]}:{api_key[-4:]}"
            if self._client is None or self._client_key_hash != key_sig:
                self._client = genai.Client(
                    api_key=api_key,
                    http_options=genai_types.HttpOptions(
                        headers={"User-Agent": "aistudio-build"},
                    ),
                )
                self._client_key_hash = key_sig
            return self._client

    def _generate_text(
        self,
        prompt: str,
        system_instruction: str,
        json_output: bool = False,
    ) -> str:
        client = self._get_client()
        config_kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction,
        }
        if json_output:
            config_kwargs["response_mime_type"] = "application/json"

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=genai_types.GenerateContentConfig(**config_kwargs),
            )
            text = (response.text or "").strip()
            if not text:
                raise GeminiServiceError("Gemini returned an empty response.", category="api_error")
            return text
        except GeminiServiceError:
            raise
        except Exception as exc:
            raise _classify_gemini_exception(exc) from exc

    def _split_for_context(self, extraction: DocumentExtractionResult) -> List[str]:
        """Chunk long documents cleanly along page boundaries so large PDFs are never truncated."""
        limit = DEFAULT_CONFIG.chunk_char_limit
        chunks: List[str] = []
        current = ""
        for page in extraction.pages:
            block = f"[Page {page.page_number}]\n{page.text.strip()}" if page.text.strip() else ""
            if not block:
                continue
            if len(current) + len(block) + 2 <= limit:
                current = f"{current}\n\n{block}" if current else block
            else:
                if current:
                    chunks.append(current)
                if len(block) > limit:
                    for start in range(0, len(block), limit):
                        chunks.append(block[start : start + limit])
                    current = ""
                else:
                    current = block
        if current:
            chunks.append(current)
        return chunks

    def summarize(
        self,
        extraction: DocumentExtractionResult,
        style: str = "Detailed Summary",
        length: str = "Medium",
        source_language: str = "English",
        output_language: str = "English",
    ) -> GeminiSummaryPayload:
        """Generate grounded abstractive (and optionally cross-language) summary with page citations."""
        chunks = self._split_for_context(extraction)
        if not chunks:
            raise GeminiServiceError("No extracted text available for Gemini summarization.", category="api_error")

        # Hierarchical map-reduce for very long multi-chunk PDFs
        if len(chunks) > 1:
            partials: List[str] = []
            for idx, chunk in enumerate(chunks, start=1):
                map_prompt = (
                    f"Extract the core facts, definitions, findings, and page citations from section {idx}/{len(chunks)} "
                    f"of this {source_language} document. Preserve every [Page N] reference strictly.\n\n{chunk}"
                )
                partials.append(
                    self._generate_text(
                        prompt=map_prompt,
                        system_instruction="You are a precise multilingual document analyst. Only state facts supported by the source text and preserve [Page N] citations.",
                        json_output=False,
                    )
                )
            combined_source = "\n\n---\n\n".join(partials)
        else:
            combined_source = chunks[0]

        length_guidance = {
            "Short": "Keep the summary concise (around 90-140 words).",
            "Medium": "Provide a balanced summary (around 180-280 words).",
            "Long": "Provide a thorough, well-structured summary (around 350-500 words).",
        }.get(length, "Provide a balanced summary.")

        style_guidance = {
            "TL;DR": "Write a crisp executive TL;DR paragraph capturing the document's main purpose and outcome.",
            "Key Points": "Structure the summary as crisp bulleted key points with inline [Page N] references.",
            "Detailed Summary": "Write cohesive multi-paragraph synthesis covering thesis, core evidence, and recommendations with inline [Page N] references.",
        }.get(style, "Write a cohesive summary with [Page N] references.")

        translation_note = (
            f"Write ALL output fields (summary, key_points, important_terms) naturally in {output_language}."
            if output_language != source_language
            else f"Write ALL output fields in {output_language}."
        )

        prompt = (
            f"Document Name: {extraction.file_name}\n"
            f"Source Language: {source_language}\n"
            f"Target Output Language: {output_language}\n"
            f"Requested Style: {style}\n"
            f"Requested Length: {length}\n\n"
            f"Instructions:\n"
            f"- {style_guidance}\n"
            f"- {length_guidance}\n"
            f"- {translation_note}\n"
            f"- Strictly ground every claim in the document text. Do not invent facts.\n"
            f"- Cite page numbers using [Page N].\n"
            f"- Return ONLY valid JSON with keys: "
            f"`summary` (string), `key_points` (array of 5-8 strings with [Page N]), "
            f"`important_terms` (array of 6-10 key terms/concepts), "
            f"`page_references` (array of strings like 'Page 1').\n\n"
            f"DOCUMENT CONTENT:\n{combined_source}"
        )

        raw = self._generate_text(
            prompt=prompt,
            system_instruction="You are a rigorous multilingual document summarization engine. Never fabricate information outside the provided PDF text.",
            json_output=True,
        )

        try:
            data = _extract_json_block(raw)
            summary_text = str(data.get("summary", "")).strip()
            key_points = [str(x).strip() for x in data.get("key_points", []) if str(x).strip()]
            terms = [str(x).strip() for x in data.get("important_terms", []) if str(x).strip()]
            page_refs = [str(x).strip() for x in data.get("page_references", []) if str(x).strip()]
            if not summary_text:
                summary_text = raw
        except Exception:
            summary_text = raw
            key_points = []
            terms = []
            page_refs = [f"Page {p.page_number}" for p in extraction.pages if p.text.strip()]

        if not page_refs:
            page_refs = [f"Page {p.page_number}" for p in extraction.pages if p.text.strip()]

        return GeminiSummaryPayload(
            summary_text=summary_text,
            key_points=key_points,
            important_terms=terms,
            page_references=page_refs,
            model_used=self.model_name,
        )

    def answer_question(
        self,
        question: str,
        context_passages: List[str],
        output_language: str = "English",
    ) -> str:
        joined = "\n\n".join(context_passages)
        prompt = (
            f"Answer the user's question based ONLY on the provided PDF excerpts. "
            f"Respond in {output_language}. Always cite the relevant [Page N] markers. "
            f"If the answer is not present in the excerpts, state that clearly.\n\n"
            f"PDF EXCERPTS:\n{joined}\n\n"
            f"QUESTION: {question}"
        )
        return self._generate_text(
            prompt=prompt,
            system_instruction="You are a strictly grounded PDF question-answering assistant. Cite [Page N] for every factual answer.",
            json_output=False,
        )

    def generate_quiz(
        self,
        extraction: DocumentExtractionResult,
        num_questions: int = 5,
        output_language: str = "English",
    ) -> List[Dict[str, Any]]:
        context = self._split_for_context(extraction)[0]
        prompt = (
            f"Create {num_questions} multiple-choice quiz questions strictly supported by the PDF text below. "
            f"Write in {output_language}. Never invent facts not in the document.\n"
            f"Return ONLY valid JSON: an array of objects, each with:\n"
            f"- `question` (string)\n"
            f"- `options` (array of exactly 4 distinct strings)\n"
            f"- `correct_index` (integer 0-3)\n"
            f"- `explanation` (short string grounded in text)\n"
            f"- `page_reference` (string like 'Page 2')\n\n"
            f"DOCUMENT:\n{context}"
        )
        raw = self._generate_text(
            prompt=prompt,
            system_instruction="You generate accurate, document-grounded multiple-choice quizzes in JSON format.",
            json_output=True,
        )
        parsed = _extract_json_block(raw)
        if not isinstance(parsed, list):
            raise GeminiServiceError("Quiz response was not a JSON array.", category="api_error")
        valid_items = []
        for item in parsed:
            opts = item.get("options", [])
            idx = int(item.get("correct_index", 0))
            if isinstance(opts, list) and len(opts) == 4 and 0 <= idx < 4 and item.get("question"):
                valid_items.append(
                    {
                        "question": str(item["question"]).strip(),
                        "options": [str(o).strip() for o in opts],
                        "correct_index": idx,
                        "explanation": str(item.get("explanation", "")).strip(),
                        "page_reference": str(item.get("page_reference", "Page 1")).strip(),
                    }
                )
        return valid_items

    def generate_flashcards(
        self,
        extraction: DocumentExtractionResult,
        num_cards: int = 6,
        output_language: str = "English",
    ) -> List[Dict[str, str]]:
        context = self._split_for_context(extraction)[0]
        prompt = (
            f"Create {num_cards} study flashcards strictly grounded in the PDF text below. "
            f"Include important definitions and key concepts. Write in {output_language}. "
            f"Never fabricate facts outside the document.\n"
            f"Return ONLY valid JSON: an array of objects, each with:\n"
            f"- `concept` (short title or definition label)\n"
            f"- `question` (clear study prompt)\n"
            f"- `answer` (accurate concise answer grounded in the PDF)\n"
            f"- `page_reference` (string like 'Page 1')\n\n"
            f"DOCUMENT:\n{context}"
        )
        raw = self._generate_text(
            prompt=prompt,
            system_instruction="You generate strictly document-grounded educational flashcards in JSON format.",
            json_output=True,
        )
        parsed = _extract_json_block(raw)
        if not isinstance(parsed, list):
            raise GeminiServiceError("Flashcards response was not a JSON array.", category="api_error")
        cards = []
        for item in parsed:
            if item.get("question") and item.get("answer"):
                cards.append(
                    {
                        "concept": str(item.get("concept", "Key Concept")).strip(),
                        "question": str(item["question"]).strip(),
                        "answer": str(item["answer"]).strip(),
                        "page_reference": str(item.get("page_reference", "Page 1")).strip(),
                    }
                )
        return cards


GEMINI_SERVICE = GeminiService()
