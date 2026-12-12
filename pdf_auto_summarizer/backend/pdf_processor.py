"""Document orchestration, content-hash caching, reusable chunking, and ephemeral file handling."""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from backend.config import AppConfig, DEFAULT_CONFIG, TEMP_MANAGER
from backend.text_extractor import DocumentExtractionResult, extract_pdf


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: int
    page_number: int
    text: str


@dataclass
class ProcessedDocument:
    content_hash: str
    extraction: DocumentExtractionResult
    chunks: List[DocumentChunk]
    temp_path: Optional[Path] = None
    is_sample: bool = False


def compute_file_sha256(file_path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def build_page_chunks(
    extraction: DocumentExtractionResult,
    max_chunk_chars: int = DEFAULT_CONFIG.qa_chunk_chars,
) -> List[DocumentChunk]:
    """Divide extracted pages into meaningful overlapping-free page-tagged passages once."""
    chunks: List[DocumentChunk] = []
    chunk_id = 0

    for page in extraction.pages:
        text = page.text.strip()
        if not text:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        buffer = ""
        for para in paragraphs:
            if len(para) > max_chunk_chars:
                if buffer:
                    chunks.append(DocumentChunk(chunk_id=chunk_id, page_number=page.page_number, text=buffer))
                    chunk_id += 1
                    buffer = ""
                # Split oversized paragraph cleanly at sentence or whitespace boundaries
                start = 0
                while start < len(para):
                    end = min(len(para), start + max_chunk_chars)
                    if end < len(para):
                        split_at = para.rfind(" ", start + int(max_chunk_chars * 0.6), end)
                        if split_at > start:
                            end = split_at
                    piece = para[start:end].strip()
                    if piece:
                        chunks.append(DocumentChunk(chunk_id=chunk_id, page_number=page.page_number, text=piece))
                        chunk_id += 1
                    start = end
            elif len(buffer) + len(para) + 2 <= max_chunk_chars:
                buffer = f"{buffer}\n\n{para}" if buffer else para
            else:
                if buffer:
                    chunks.append(DocumentChunk(chunk_id=chunk_id, page_number=page.page_number, text=buffer))
                    chunk_id += 1
                buffer = para
        if buffer:
            chunks.append(DocumentChunk(chunk_id=chunk_id, page_number=page.page_number, text=buffer))
            chunk_id += 1

    return chunks


class PDFProcessor:
    """Caches processed documents in memory (LRU) to avoid repeated PDF loading/OCR."""

    def __init__(self, max_cache_entries: int = 8, config: AppConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self._max_entries = max_cache_entries
        self._cache: OrderedDict[Tuple[str, str, bool, bool], ProcessedDocument] = OrderedDict()

    def process_pdf(
        self,
        file_path: str | Path,
        source_language: str = "Auto-detect",
        use_handwriting_trocr: bool = False,
        force_ocr: bool = False,
        display_name: Optional[str] = None,
        is_sample: bool = False,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> ProcessedDocument:
        path = Path(file_path)
        file_hash = compute_file_sha256(path)
        cache_key = (file_hash, source_language, bool(use_handwriting_trocr), bool(force_ocr))

        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            if progress_cb:
                progress_cb(0.85, "Reused cached extraction for unchanged PDF.")
            return self._cache[cache_key]

        staged_path: Optional[Path] = None
        working_path = path
        if not is_sample:
            staged_path = TEMP_MANAGER.stage_upload(path)
            working_path = staged_path

        try:
            extraction = extract_pdf(
                file_path=working_path,
                source_language=source_language,
                use_handwriting_trocr=use_handwriting_trocr,
                force_ocr=force_ocr,
                display_name=display_name or path.name,
                config=self.config,
                progress_cb=progress_cb,
            )
            chunks = build_page_chunks(extraction, max_chunk_chars=self.config.qa_chunk_chars)
        finally:
            # Privacy hygiene: delete ephemeral staged upload immediately after extraction
            if staged_path is not None:
                TEMP_MANAGER.remove_file(staged_path)

        processed = ProcessedDocument(
            content_hash=file_hash,
            extraction=extraction,
            chunks=chunks,
            temp_path=None,
            is_sample=is_sample,
        )
        self._cache[cache_key] = processed
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)

        return processed

    def clear_cache(self) -> None:
        self._cache.clear()


PDF_PROCESSOR = PDFProcessor()
