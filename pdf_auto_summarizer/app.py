"""PDF Auto Summarizer — Complete Python + Gradio Multilingual Workspace Application."""

from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from backend.config import (
    DEFAULT_CONFIG,
    ENGINE_CHOICES,
    LANGUAGE_NAMES,
    SAMPLE_DOCUMENTS,
    SAMPLES_DIR,
    SOURCE_LANGUAGE_CHOICES,
    SUMMARY_LENGTHS,
    SUMMARY_STYLES,
    TEMP_MANAGER,
    get_font_availability,
)
from backend.document_qa import PRESET_QUESTIONS, answer_document_question
from backend.export_service import (
    export_extracted_text_txt,
    export_summary_docx,
    export_summary_pdf,
    export_summary_txt,
)
from backend.flashcard_generator import FlashcardDeck, generate_flashcards
from backend.gemini_service import GEMINI_SERVICE
from backend.ocr_engine import get_ocr_status, get_supported_ocr_matrix
from backend.pdf_processor import PDF_PROCESSOR, ProcessedDocument
from backend.quiz_generator import QuizQuestion, QuizResult, generate_quiz, grade_quiz
from backend.summarizer import HYBRID_SUMMARIZER, SummaryResponse
from backend.text_extractor import PDFValidationError, validate_pdf_file
from backend.trocr_engine import TROCR_ENGINE


MAX_QUIZ_SLOTS = 8


GOOGLE_FONTS_HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500&family=Inter:wght@400;500;600;700&family=Montserrat:wght@500;600;700&display=swap" rel="stylesheet">
"""


CUSTOM_CSS = """
:root {
  --charcoal: #2A2A2A;
  --moonlit-silver: #C0C0C0;
  --signal-red: #E10600;
  --light-silver: #EDEDED;
  --dark-charcoal: #1F1F1F;
  --elevated-charcoal: #363636;
  --pure-white: #FFFFFF;

  /* Initial Light Workspace Theme */
  --ws-bg: #EDEDED;
  --ws-surface: #FFFFFF;
  --ws-surface-alt: #F6F6F6;
  --ws-border: #D2D2D2;
  --ws-border-strong: #C0C0C0;
  --ws-text: #1F1F1F;
  --ws-text-muted: #525252;
  --ws-metallic: linear-gradient(135deg, #FFFFFF 0%, #F2F2F2 55%, #E7E7E7 100%);
  --ws-arch-bg: linear-gradient(180deg, #FFFFFF 0%, #F1F1F1 68%, #E5E5E5 100%);
  --ws-shadow: 0 8px 28px rgba(31, 31, 31, 0.08);
  --ws-chip-bg: #F3F3F3;
}

body.dark,
.dark {
  --ws-bg: #1F1F1F;
  --ws-surface: #2A2A2A;
  --ws-surface-alt: #363636;
  --ws-border: #444444;
  --ws-border-strong: #595959;
  --ws-text: #FFFFFF;
  --ws-text-muted: #C0C0C0;
  --ws-metallic: linear-gradient(135deg, #363636 0%, #2A2A2A 55%, #232323 100%);
  --ws-arch-bg: linear-gradient(180deg, #2A2A2A 0%, #222222 68%, #1A1A1A 100%);
  --ws-shadow: 0 12px 32px rgba(0, 0, 0, 0.42);
  --ws-chip-bg: #363636;
}

body,
.gradio-container {
  background: var(--ws-bg) !important;
  color: var(--ws-text) !important;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
  transition: background-color 0.25s ease, color 0.25s ease;
}

.gradio-container {
  max-width: 1380px !important;
  margin: 0 auto !important;
  padding: 16px 20px 36px 20px !important;
}

/* Architectural Arch Workspace Header with Signal Red Waves & Reflective Horizon */
.arch-header-shell {
  position: relative;
  overflow: hidden;
  border-radius: 16px;
  border: 1px solid var(--ws-border-strong);
  background: var(--ws-arch-bg);
  box-shadow: var(--ws-shadow);
  padding: 22px 28px 18px 28px;
  margin-bottom: 14px;
}

.arch-motif {
  position: absolute;
  top: -34px;
  right: 36px;
  width: 240px;
  height: 155px;
  border: 1.5px solid rgba(192, 192, 192, 0.55);
  border-bottom: none;
  border-radius: 130px 130px 0 0;
  pointer-events: none;
  opacity: 0.65;
}

.arch-motif::after {
  content: "";
  position: absolute;
  inset: 14px 14px 0 14px;
  border: 1px solid rgba(225, 6, 0, 0.28);
  border-bottom: none;
  border-radius: 116px 116px 0 0;
}

.arch-header-content {
  position: relative;
  z-index: 2;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 14px;
}

.arch-kicker {
  font-family: 'Montserrat', sans-serif;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--signal-red);
  margin-bottom: 4px;
}

.arch-title {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: clamp(28px, 3.2vw, 38px);
  font-weight: 700;
  line-height: 1.08;
  margin: 0;
  color: var(--ws-text);
  letter-spacing: -0.01em;
}

.arch-subtitle {
  font-family: 'Inter', sans-serif;
  font-size: 13.5px;
  color: var(--ws-text-muted);
  margin-top: 6px;
  max-width: 760px;
}

.arch-wave-wrap {
  position: relative;
  z-index: 1;
  height: 30px;
  margin-top: 12px;
  overflow: hidden;
}

.arch-wave-svg {
  width: 200%;
  height: 26px;
  display: block;
  animation: waveDrift 14s linear infinite;
}

.arch-horizon {
  height: 2px;
  width: 100%;
  background: linear-gradient(90deg, transparent 0%, #C0C0C0 18%, #E10600 50%, #C0C0C0 82%, transparent 100%);
  box-shadow: 0 2px 10px rgba(225, 6, 0, 0.28);
}

@keyframes waveDrift {
  0% { transform: translateX(0); }
  100% { transform: translateX(-50%); }
}

@media (prefers-reduced-motion: reduce) {
  .arch-wave-svg {
    animation: none !important;
  }
  * {
    transition-duration: 0.01ms !important;
  }
}

/* Panels & Metallic Cards */
.ws-panel {
  background: var(--ws-surface) !important;
  border: 1px solid var(--ws-border) !important;
  border-radius: 14px !important;
  padding: 16px !important;
  box-shadow: var(--ws-shadow) !important;
}

.section-kicker {
  font-family: 'Montserrat', sans-serif;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ws-text-muted);
  margin: 0 0 8px 0;
  display: flex;
  align-items: center;
  gap: 8px;
}

.section-kicker::before {
  content: "";
  display: inline-block;
  width: 14px;
  height: 2px;
  background: var(--signal-red);
}

/* Sample Cards */
.sample-grid-card {
  background: var(--ws-metallic);
  border: 1px solid var(--ws-border);
  border-radius: 12px;
  padding: 12px 13px 10px 13px;
  min-height: 118px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.sample-lang-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 5px;
}

.sample-lang-tag {
  font-family: 'Montserrat', sans-serif;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--signal-red);
}

.sample-native {
  font-size: 12px;
  font-weight: 600;
  color: var(--ws-text-muted);
}

.sample-title {
  font-weight: 600;
  font-size: 13.5px;
  line-height: 1.35;
  color: var(--ws-text);
  margin-bottom: 4px;
}

.sample-desc {
  font-size: 12px;
  line-height: 1.45;
  color: var(--ws-text-muted);
}

/* Metadata & Status Strips */
.meta-card {
  background: var(--ws-surface-alt);
  border: 1px solid var(--ws-border);
  border-left: 3px solid var(--signal-red);
  border-radius: 10px;
  padding: 11px 14px;
  font-size: 13px;
  line-height: 1.5;
  color: var(--ws-text);
}

.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 8px 14px;
}

.meta-label {
  font-family: 'Montserrat', sans-serif;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ws-text-muted);
}

.meta-value {
  font-size: 13px;
  font-weight: 600;
  color: var(--ws-text);
  word-break: break-word;
}

.status-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 8px;
  margin-bottom: 10px;
}

.status-box {
  background: var(--ws-surface-alt);
  border: 1px solid var(--ws-border);
  border-radius: 10px;
  padding: 9px 11px;
}

.status-box-title {
  font-family: 'Montserrat', sans-serif;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ws-text-muted);
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.status-dot-ok {
  color: #15803D;
  font-weight: 700;
}

.dark .status-dot-ok {
  color: #4ADE80;
}

.status-dot-neutral {
  color: var(--ws-text-muted);
  font-weight: 600;
}

.status-box-detail {
  font-size: 12px;
  margin-top: 3px;
  color: var(--ws-text);
  line-height: 1.35;
}

.notice-banner {
  background: rgba(225, 6, 0, 0.07);
  border: 1px solid rgba(225, 6, 0, 0.35);
  border-radius: 10px;
  padding: 10px 13px;
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--ws-text);
  margin-bottom: 10px;
}

.terms-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}

.term-tag {
  background: var(--ws-chip-bg);
  border: 1px solid var(--ws-border-strong);
  border-radius: 6px;
  padding: 4px 9px;
  font-size: 12px;
  font-weight: 500;
  color: var(--ws-text);
}

.privacy-bar {
  font-size: 12px;
  color: var(--ws-text-muted);
  border-top: 1px solid var(--ws-border);
  padding-top: 10px;
  margin-top: 10px;
  line-height: 1.45;
}

/* Flashcard Stage */
.flashcard-stage {
  background: var(--ws-metallic);
  border: 1px solid var(--ws-border-strong);
  border-top: 3px solid var(--signal-red);
  border-radius: 14px;
  padding: 20px 22px;
  min-height: 210px;
  box-shadow: var(--ws-shadow);
}

.flashcard-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: 'Montserrat', sans-serif;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--signal-red);
  margin-bottom: 10px;
}

.flashcard-question {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 23px;
  font-weight: 700;
  line-height: 1.3;
  color: var(--ws-text);
  margin-bottom: 14px;
}

.flashcard-answer {
  background: var(--ws-surface);
  border: 1px solid var(--ws-border);
  border-radius: 10px;
  padding: 13px 15px;
  font-size: 14px;
  line-height: 1.6;
  color: var(--ws-text);
}

/* Primary Signal Red CTA Styling */
button.primary,
.gr-button-primary {
  background: var(--signal-red) !important;
  border: 1px solid var(--signal-red) !important;
  color: #FFFFFF !important;
  font-family: 'Montserrat', sans-serif !important;
  font-weight: 600 !important;
  letter-spacing: 0.04em !important;
  border-radius: 9px !important;
}

button.primary:hover,
.gr-button-primary:hover {
  background: #BE0500 !important;
  border-color: #BE0500 !important;
}

button.secondary {
  border-radius: 9px !important;
  font-family: 'Montserrat', sans-serif !important;
  font-weight: 600 !important;
}

/* Respect Dark Theme inside Gradio native blocks */
.dark .block,
.dark .form,
.dark textarea,
.dark input,
.dark select {
  background-color: #2A2A2A !important;
  color: #FFFFFF !important;
  border-color: #464646 !important;
}

.dark .tab-nav button {
  color: #C0C0C0 !important;
}

.dark .tab-nav button.selected {
  color: #FFFFFF !important;
  border-bottom-color: #E10600 !important;
}
"""


THEME_TOGGLE_JS = """
() => {
  const isDark = document.body.classList.toggle('dark');
  const root = document.querySelector('.gradio-container');
  if (root) {
    root.classList.toggle('dark', isDark);
  }
  return isDark ? 'Switch to Light Theme' : 'Switch to Dark Theme';
}
"""


COPY_SUMMARY_JS = """
(summaryText) => {
  if (!summaryText || !summaryText.trim()) {
    return 'Nothing to copy yet — generate a summary first.';
  }
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(summaryText).catch(() => {});
    return 'Summary copied to clipboard.';
  }
  return 'Clipboard API unavailable in this browser context; select and copy from the summary box.';
}
"""


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _render_header_html() -> str:
    return """
    <div class="arch-header-shell">
      <div class="arch-motif" aria-hidden="true"></div>
      <div class="arch-header-content">
        <div>
          <div class="arch-kicker">Try It Out — Multilingual PDF Intelligence Workspace</div>
          <h1 class="arch-title">PDF Auto Summarizer</h1>
          <div class="arch-subtitle">
            Upload any PDF or launch a built-in sample in English, Kannada, Hindi, Tamil, or Telugu.
            PyMuPDF extraction · Tesseract OCR · TrOCR handwriting · Hybrid Gemini AI &amp; Local NLP.
          </div>
        </div>
      </div>
      <div class="arch-wave-wrap" aria-hidden="true">
        <svg class="arch-wave-svg" viewBox="0 0 1200 26" preserveAspectRatio="none">
          <path d="M0,14 C100,2 200,24 300,14 C400,4 500,24 600,14 C700,2 800,24 900,14 C1000,4 1100,24 1200,14"
                fill="none" stroke="#E10600" stroke-width="2" stroke-opacity="0.88" />
          <path d="M0,18 C120,8 220,24 340,15 C460,6 560,22 680,15 C800,8 920,24 1040,15 C1120,10 1160,16 1200,18"
                fill="none" stroke="#C0C0C0" stroke-width="1.2" stroke-opacity="0.7" />
        </svg>
      </div>
      <div class="arch-horizon" aria-hidden="true"></div>
    </div>
    """


def _render_empty_doc_card() -> str:
    return """
    <div class="meta-card">
      <strong>No document loaded yet.</strong> Upload a PDF file above or select one of the five multilingual sample documents to begin immediately.
    </div>
    """


def _render_doc_card(
    file_name: str,
    file_size: int,
    page_count: int,
    status_text: str,
    detected_lang: str = "Pending extraction",
    extraction_method: str = "Not run yet",
) -> str:
    return f"""
    <div class="meta-card">
      <div class="meta-grid">
        <div><div class="meta-label">Document</div><div class="meta-value">{html.escape(file_name)}</div></div>
        <div><div class="meta-label">File Size</div><div class="meta-value">{_format_size(file_size)}</div></div>
        <div><div class="meta-label">Pages</div><div class="meta-value">{page_count}</div></div>
        <div><div class="meta-label">Language</div><div class="meta-value">{html.escape(detected_lang)}</div></div>
        <div><div class="meta-label">Extraction</div><div class="meta-value">{html.escape(extraction_method)}</div></div>
        <div><div class="meta-label">Status</div><div class="meta-value">{html.escape(status_text)}</div></div>
      </div>
    </div>
    """


def _render_summary_meta_html(resp: SummaryResponse) -> str:
    st = resp.statuses
    status_cards = ""
    if st:
        items = [
            ("Text Extracted", st.text_extracted, st.text_extracted_detail),
            ("OCR / Handwriting", st.ocr_recognized, st.ocr_recognized_detail),
            ("Summarized", st.summarized, st.summarized_detail),
            ("Translated", st.translated, st.translated_detail),
        ]
        blocks = []
        for label, ok, detail in items:
            badge_cls = "status-dot-ok" if ok else "status-dot-neutral"
            badge_txt = "YES" if ok else "NO"
            blocks.append(
                f"<div class='status-box'>"
                f"<div class='status-box-title'><span>{html.escape(label)}</span><span class='{badge_cls}'>{badge_txt}</span></div>"
                f"<div class='status-box-detail'>{html.escape(detail)}</div>"
                f"</div>"
            )
        status_cards = f"<div class='status-strip'>{''.join(blocks)}</div>"

    notices_html = ""
    if resp.notices:
        joined = "<br/>".join(f"• {html.escape(n)}" for n in resp.notices)
        notices_html = f"<div class='notice-banner'><strong>Processing Notes:</strong><br/>{joined}</div>"

    terms_html = "".join(f"<span class='term-tag'>{html.escape(t)}</span>" for t in resp.important_terms)
    refs_html = "".join(f"<span class='term-tag'>{html.escape(r)}</span>" for r in resp.page_references)

    return f"""
    {status_cards}
    {notices_html}
    <div class="meta-card">
      <div class="meta-grid">
        <div><div class="meta-label">Processing Engine</div><div class="meta-value">{html.escape(resp.engine_used)}</div></div>
        <div><div class="meta-label">Extraction Method</div><div class="meta-value">{html.escape(resp.extraction_method)}</div></div>
        <div><div class="meta-label">Summary Format</div><div class="meta-value">{html.escape(resp.style)} · {html.escape(resp.length)}</div></div>
        <div><div class="meta-label">Language Flow</div><div class="meta-value">{html.escape(resp.source_language)} → {html.escape(resp.actual_output_language)}</div></div>
      </div>
      <div style="margin-top:10px;">
        <div class="meta-label">Important Terms</div>
        <div class="terms-wrap">{terms_html or '<span class="term-tag">None extracted</span>'}</div>
      </div>
      <div style="margin-top:10px;">
        <div class="meta-label">Page References</div>
        <div class="terms-wrap">{refs_html or '<span class="term-tag">N/A</span>'}</div>
      </div>
    </div>
    """


def _render_flashcard_html(deck: Optional[FlashcardDeck], index: int, revealed: bool) -> str:
    if not deck or not deck.cards:
        return """
        <div class="flashcard-stage">
          <div class="flashcard-meta"><span>Study Flashcards</span><span>0 / 0</span></div>
          <div class="flashcard-question">Generate flashcards from the active PDF to start studying key concepts and definitions.</div>
        </div>
        """
    idx = max(0, min(index, len(deck.cards) - 1))
    card = deck.cards[idx]
    answer_block = (
        f"<div class='flashcard-answer'><strong>Answer:</strong><br/>{html.escape(card.answer)}</div>"
        if revealed
        else "<div class='flashcard-answer' style='opacity:0.75;'><em>Answer hidden — click <strong>Flip / Reveal Answer</strong> to verify your recall.</em></div>"
    )
    return f"""
    <div class="flashcard-stage">
      <div class="flashcard-meta">
        <span>{html.escape(card.concept)} · {html.escape(card.page_reference)}</span>
        <span>Card {idx + 1} of {len(deck.cards)} · {html.escape(deck.engine_used)}</span>
      </div>
      <div class="flashcard-question">{html.escape(card.question)}</div>
      {answer_block}
    </div>
    """


def _render_diagnostics_markdown() -> str:
    ocr = get_ocr_status()
    ocr_matrix = get_supported_ocr_matrix()
    trocr = TROCR_ENGINE.get_status()
    fonts = get_font_availability()

    ocr_packs = ", ".join(
        f"{lang} ({'Ready' if ok else 'Missing'})" for lang, ok in ocr_matrix.items()
    )
    font_list = ", ".join(
        f"{lang} ({'Verified' if ok else 'Missing'})" for lang, ok in fonts.items()
    )
    return (
        f"### Runtime & Pipeline Status\n\n"
        f"- **Primary PDF Engine:** PyMuPDF (`fitz`) — active\n"
        f"- **Tesseract OCR:** {'Available (' + (ocr.version or '') + ')' if ocr.available else 'Unavailable'} — {ocr.message}\n"
        f"- **Tesseract Language Packs:** {ocr_packs}\n"
        f"- **TrOCR Handwriting:** {trocr.message}\n"
        f"- **Gemini AI:** {GEMINI_SERVICE.get_status_message()}\n"
        f"- **Local NLP Fallback:** Active (NLTK + Scikit-learn TF-IDF + NetworkX TextRank)\n"
        f"- **Unicode Export Fonts:** {font_list}\n"
        f"- **Configured Limits:** Max {DEFAULT_CONFIG.max_file_size_mb:.0f} MB · Max {DEFAULT_CONFIG.max_pages} pages · "
        f"OCR {DEFAULT_CONFIG.ocr_dpi} DPI · Timeout {DEFAULT_CONFIG.processing_timeout_sec}s\n"
    )


def _format_extracted_pages(doc: ProcessedDocument) -> str:
    blocks = []
    for p in doc.extraction.pages:
        conf_txt = f" | OCR conf: {p.ocr_confidence}%" if p.ocr_confidence is not None else ""
        blocks.append(f"=== Page {p.page_number} | Method: {p.method}{conf_txt} | {p.char_count} chars ===\n{p.text}\n")
    return "\n".join(blocks) if blocks else "No extractable text found."


def _format_keypoints_markdown(key_points: List[str]) -> str:
    if not key_points:
        return "_No key points extracted yet._"
    return "\n".join(f"- {kp}" for kp in key_points)


def create_app() -> gr.Blocks:
    """Build and wire the complete Gradio Blocks workspace."""
    with gr.Blocks(title="PDF Auto Summarizer", analytics_enabled=False) as demo:
        # Session state (isolated per user session)
        active_file_state = gr.State(value=None)  # dict: {"path", "name", "is_sample"}
        processed_doc_state = gr.State(value=None)  # ProcessedDocument
        summary_state = gr.State(value=None)  # SummaryResponse
        quiz_state = gr.State(value=None)  # QuizResult
        flashcards_state = gr.State(value=None)  # FlashcardDeck
        flashcard_idx_state = gr.State(value=0)
        flashcard_rev_state = gr.State(value=False)

        # Compact Architectural Arch Header + Theme Toggle
        gr.HTML(_render_header_html())
        with gr.Row():
            gr.HTML(
                "<div class='section-kicker' style='margin:6px 0 0 0;'>Workspace Ready — Direct Upload or Sample Launch</div>"
            )
            theme_toggle_btn = gr.Button(
                "Switch to Dark Theme",
                variant="secondary",
                size="sm",
                scale=0,
                min_width=190,
            )

        # Main Two-Column Responsive Workspace
        with gr.Row(equal_height=False):
            # LEFT COLUMN: Upload, Sample Documents, Language & Summarization Settings
            with gr.Column(scale=5, min_width=340, elem_classes=["ws-panel"]):
                gr.HTML("<div class='section-kicker'>1. Upload PDF Document</div>")
                pdf_upload = gr.File(
                    label="Drag & Drop PDF or Browse Files",
                    file_types=[".pdf"],
                    file_count="single",
                    type="filepath",
                )
                with gr.Row():
                    clear_doc_btn = gr.Button("Replace / Clear Document", variant="secondary", size="sm")

                doc_meta_html = gr.HTML(_render_empty_doc_card())

                gr.HTML("<div class='section-kicker' style='margin-top:14px;'>2. Language &amp; Summarization Settings</div>")
                with gr.Row():
                    source_lang_dd = gr.Dropdown(
                        choices=SOURCE_LANGUAGE_CHOICES,
                        value="Auto-detect",
                        label="Source Document Language",
                    )
                    output_lang_dd = gr.Dropdown(
                        choices=LANGUAGE_NAMES,
                        value="English",
                        label="Summary Output Language",
                    )

                with gr.Row():
                    style_radio = gr.Radio(
                        choices=SUMMARY_STYLES,
                        value="Detailed Summary",
                        label="Summary Style",
                    )

                with gr.Row():
                    length_radio = gr.Radio(
                        choices=SUMMARY_LENGTHS,
                        value="Medium",
                        label="Summary Length",
                    )
                    engine_dd = gr.Dropdown(
                        choices=ENGINE_CHOICES,
                        value="Automatic",
                        label="Summarization Engine",
                    )

                with gr.Accordion("OCR & Handwriting Recognition Options", open=False):
                    use_trocr_chk = gr.Checkbox(
                        value=False,
                        label="Enable TrOCR Handwriting Recognition (English/Latin)",
                        info="Lazy-loaded only when enabled. Standard TrOCR supports English/Latin handwriting; regional script limitations are reported transparently.",
                    )
                    force_ocr_chk = gr.Checkbox(
                        value=False,
                        label="Force OCR on all pages (bypass PyMuPDF selectable text)",
                        info="By default, OCR runs only on scanned/image-based pages to stay fast and memory-efficient.",
                    )

                with gr.Row():
                    summarize_btn = gr.Button("Extract & Summarize PDF", variant="primary", size="lg")
                    regenerate_btn = gr.Button("Regenerate", variant="secondary", size="lg", scale=0, min_width=130)

                gr.HTML(
                    "<div class='privacy-bar'>"
                    "<strong>Privacy &amp; Temporary Processing:</strong> Uploaded PDFs are processed in ephemeral session "
                    "storage and deleted immediately after extraction. Document contents are never logged or saved permanently. "
                    "API keys remain strictly server-side in environment variables."
                    "</div>"
                )

            # RIGHT COLUMN: Output Workspace (Summary, Q&A, Quiz, Flashcards, Extracted Text)
            with gr.Column(scale=7, min_width=420, elem_classes=["ws-panel"]):
                gr.HTML("<div class='section-kicker'>3. Output Workspace</div>")

                with gr.Tabs():
                    # TAB 1: SUMMARY & EXPORTS
                    with gr.Tab("Summary & Exports"):
                        summary_meta_html = gr.HTML(
                            "<div class='meta-card'>Select a built-in sample below or upload a PDF and click <strong>Extract &amp; Summarize PDF</strong>.</div>"
                        )
                        summary_box = gr.Textbox(
                            label="Generated Summary",
                            lines=11,
                            max_lines=22,
                            interactive=False,
                            buttons=["copy"],
                            placeholder="Your document summary with page references will appear here...",
                        )
                        keypoints_md = gr.Markdown(
                            value="_Key points with page citations will appear here._",
                            label="Key Points",
                        )

                        with gr.Row():
                            copy_btn = gr.Button("Copy Summary", variant="secondary", size="sm")
                            export_pdf_btn = gr.Button("Export PDF", variant="secondary", size="sm")
                            export_docx_btn = gr.Button("Export DOCX", variant="secondary", size="sm")
                            export_txt_btn = gr.Button("Export TXT", variant="secondary", size="sm")
                            export_raw_btn = gr.Button("Download Extracted Text", variant="secondary", size="sm")

                        export_status_md = gr.Markdown(value="")
                        export_file_out = gr.File(label="Generated Export File", interactive=False, visible=False)

                    # TAB 2: DOCUMENT QUESTION ANSWERING
                    with gr.Tab("Ask Questions (Q&A)"):
                        gr.Markdown(
                            "Ask grounded questions about the loaded PDF. Uses **Gemini AI** when configured, "
                            "or **Local Document Retrieval (TF-IDF)** with page references offline."
                        )
                        with gr.Row():
                            preset_btns = [
                                gr.Button(q, variant="secondary", size="sm")
                                for q in PRESET_QUESTIONS
                            ]
                        with gr.Row():
                            qa_input = gr.Textbox(
                                label="Your Question",
                                placeholder="e.g., Which page discusses cybersecurity? or What are the key findings?",
                                scale=4,
                            )
                            qa_ask_btn = gr.Button("Ask Document", variant="primary", scale=1)

                        qa_meta_html = gr.HTML("")
                        qa_answer_md = gr.Markdown(value="_Load a PDF and ask a question to get grounded answers with page references._")

                    # TAB 3: INTERACTIVE QUIZ
                    with gr.Tab("Quiz"):
                        with gr.Row():
                            quiz_count_slider = gr.Slider(
                                minimum=3,
                                maximum=MAX_QUIZ_SLOTS,
                                value=5,
                                step=1,
                                label="Number of Questions",
                            )
                            generate_quiz_btn = gr.Button("Generate Quiz", variant="primary")
                        quiz_info_md = gr.Markdown(value="_Generate a document-grounded multiple-choice quiz after loading a PDF._")

                        quiz_radios: List[gr.Radio] = []
                        for slot in range(MAX_QUIZ_SLOTS):
                            r = gr.Radio(
                                choices=[],
                                value=None,
                                label=f"Question {slot + 1}",
                                visible=False,
                                interactive=True,
                            )
                            quiz_radios.append(r)

                        grade_quiz_btn = gr.Button("Submit & Calculate Score", variant="primary", visible=False)
                        quiz_score_md = gr.Markdown(value="")

                    # TAB 4: FLASHCARDS
                    with gr.Tab("Flashcards"):
                        with gr.Row():
                            fc_count_slider = gr.Slider(
                                minimum=4,
                                maximum=10,
                                value=6,
                                step=1,
                                label="Number of Flashcards",
                            )
                            generate_fc_btn = gr.Button("Generate Flashcards", variant="primary")
                        fc_notices_md = gr.Markdown(value="")
                        fc_stage_html = gr.HTML(_render_flashcard_html(None, 0, False))
                        with gr.Row():
                            fc_prev_btn = gr.Button("Previous Card", variant="secondary", size="sm")
                            fc_flip_btn = gr.Button("Flip / Reveal Answer", variant="primary", size="sm")
                            fc_next_btn = gr.Button("Next Card", variant="secondary", size="sm")
                        fc_table = gr.Dataframe(
                            headers=["Page", "Concept / Definition", "Question", "Answer"],
                            datatype=["str", "str", "str", "str"],
                            interactive=False,
                            wrap=True,
                            label="Complete Flashcard Deck",
                        )

                    # TAB 5: EXTRACTED TEXT & DIAGNOSTICS
                    with gr.Tab("Extracted Text & Status"):
                        extracted_text_box = gr.Textbox(
                            label="Page-by-Page Extracted Document Text",
                            lines=14,
                            max_lines=24,
                            interactive=False,
                            buttons=["copy"],
                            placeholder="Extracted text with page numbers and method labels will appear here.",
                        )
                        diagnostics_md = gr.Markdown(value=_render_diagnostics_markdown())
                        refresh_diag_btn = gr.Button("Refresh System Status", variant="secondary", size="sm")

        # TRY IT OUT — SAMPLE DOCUMENTS STRIP (All 5 Languages Directly Accessible)
        with gr.Column(elem_classes=["ws-panel"]):
            gr.HTML(
                "<div class='section-kicker'>Try It Out — Built-In Multilingual Sample PDFs (Loads Actual PDF Through Full Pipeline)</div>"
            )
            sample_buttons: List[Tuple[str, gr.Button]] = []
            with gr.Row(equal_height=True):
                for sample in SAMPLE_DOCUMENTS:
                    with gr.Column(min_width=210):
                        gr.HTML(
                            f"""
                            <div class="sample-grid-card">
                              <div>
                                <div class="sample-lang-row">
                                  <span class="sample-lang-tag">{html.escape(sample.language)}</span>
                                  <span class="sample-native">{html.escape(sample.native_label)}</span>
                                </div>
                                <div class="sample-title">{html.escape(sample.title)}</div>
                                <div class="sample-desc">{html.escape(sample.description)}</div>
                              </div>
                            </div>
                            """
                        )
                        btn = gr.Button(
                            f"Try {sample.language} Sample",
                            variant="secondary",
                            size="sm",
                        )
                        sample_buttons.append((sample.key, btn))

        # ------------------------------------------------------------------
        # CALLBACK HANDLERS
        # ------------------------------------------------------------------

        def on_file_uploaded(file_path: Optional[str]):
            if not file_path:
                return None, _render_empty_doc_card()
            try:
                size_bytes, page_count = validate_pdf_file(file_path, config=DEFAULT_CONFIG)
                p = Path(file_path)
                file_info = {"path": str(p), "name": p.name, "is_sample": False}
                card = _render_doc_card(
                    file_name=p.name,
                    file_size=size_bytes,
                    page_count=page_count,
                    status_text="Validated — ready to extract & summarize",
                )
                return file_info, card
            except PDFValidationError as exc:
                err_card = f"<div class='notice-banner'><strong>Validation Failed:</strong> {html.escape(str(exc))}</div>"
                return None, err_card

        def on_clear_document():
            empty_quiz_updates = [gr.update(visible=False, choices=[], value=None) for _ in range(MAX_QUIZ_SLOTS)]
            return (
                None,  # pdf_upload
                None,  # active_file_state
                None,  # processed_doc_state
                None,  # summary_state
                None,  # quiz_state
                None,  # flashcards_state
                0,
                False,
                _render_empty_doc_card(),
                "<div class='meta-card'>Document cleared. Upload a new PDF or choose a sample document.</div>",
                "",
                "_Key points cleared._",
                "",
                gr.update(visible=False, value=None),
                "",
                "_Load a PDF to ask questions._",
                "_Load a PDF to generate a quiz._",
                gr.update(visible=False),
                "",
                _render_flashcard_html(None, 0, False),
                "",
                [],
                "",
                *empty_quiz_updates,
            )

        def _run_pipeline(
            file_info: Optional[Dict[str, Any]],
            source_lang: str,
            output_lang: str,
            style: str,
            length: str,
            engine_pref: str,
            use_trocr: bool,
            force_ocr: bool,
            force_regenerate: bool,
            progress: gr.Progress = gr.Progress(),
        ):
            if not file_info or not file_info.get("path"):
                warn = "<div class='notice-banner'>Please upload a valid PDF or click one of the <strong>Try Sample</strong> buttons first.</div>"
                return (
                    None,
                    None,
                    _render_empty_doc_card(),
                    warn,
                    "",
                    "_No document loaded._",
                    "",
                    "",
                    gr.update(visible=False, value=None),
                )

            def _prog(pct: float, desc: str) -> None:
                progress(pct, desc=desc)

            try:
                progress(0.05, desc="Validating & opening PDF...")
                processed = PDF_PROCESSOR.process_pdf(
                    file_path=file_info["path"],
                    source_language=source_lang,
                    use_handwriting_trocr=use_trocr,
                    force_ocr=force_ocr,
                    display_name=file_info.get("name"),
                    is_sample=bool(file_info.get("is_sample", False)),
                    progress_cb=_prog,
                )
                progress(0.88, desc="Generating summary...")
                summary_resp = HYBRID_SUMMARIZER.summarize(
                    processed_doc=processed,
                    style=style,
                    length=length,
                    engine_preference=engine_pref,
                    output_language=output_lang,
                    force_regenerate=force_regenerate,
                )
                progress(1.0, desc="Completed.")

                ext = processed.extraction
                doc_card = _render_doc_card(
                    file_name=ext.file_name,
                    file_size=ext.file_size_bytes,
                    page_count=ext.total_pages,
                    status_text=f"Processed {ext.processed_pages}/{ext.total_pages} pages in {ext.processing_seconds}s",
                    detected_lang=f"{ext.detected_language.language} ({ext.detected_language.method})",
                    extraction_method=ext.extraction_summary,
                )
                return (
                    processed,
                    summary_resp,
                    doc_card,
                    _render_summary_meta_html(summary_resp),
                    summary_resp.summary_text,
                    _format_keypoints_markdown(summary_resp.key_points),
                    _format_extracted_pages(processed),
                    "",
                    gr.update(visible=False, value=None),
                )
            except PDFValidationError as exc:
                err = f"<div class='notice-banner'><strong>PDF Validation Error:</strong> {html.escape(str(exc))}</div>"
                return None, None, err, err, "", "", "", "", gr.update(visible=False, value=None)
            except Exception as exc:
                err = f"<div class='notice-banner'><strong>Processing Error:</strong> {html.escape(str(exc))}</div>"
                return None, None, err, err, "", "", "", "", gr.update(visible=False, value=None)

        def on_summarize(
            file_info, source_lang, output_lang, style, length, engine_pref, use_trocr, force_ocr, progress=gr.Progress()
        ):
            return _run_pipeline(
                file_info, source_lang, output_lang, style, length, engine_pref, use_trocr, force_ocr, False, progress
            )

        def on_regenerate(
            file_info, source_lang, output_lang, style, length, engine_pref, use_trocr, force_ocr, progress=gr.Progress()
        ):
            return _run_pipeline(
                file_info, source_lang, output_lang, style, length, engine_pref, use_trocr, force_ocr, True, progress
            )

        def _make_sample_handler(sample_key: str):
            sample_obj = next(s for s in SAMPLE_DOCUMENTS if s.key == sample_key)

            def _load_sample(style, length, engine_pref, use_trocr, force_ocr, progress=gr.Progress()):
                sample_path = sample_obj.path
                if not sample_path.exists():
                    err = f"<div class='notice-banner'>Sample PDF not found at {html.escape(str(sample_path))}.</div>"
                    return (
                        None, None, None, sample_obj.language, sample_obj.language,
                        err, err, "", "", "", "", gr.update(visible=False, value=None),
                    )
                file_info = {"path": str(sample_path), "name": sample_path.name, "is_sample": True}
                (
                    processed,
                    summary_resp,
                    doc_card,
                    sum_meta,
                    sum_text,
                    kp_md,
                    raw_txt,
                    exp_status,
                    exp_file,
                ) = _run_pipeline(
                    file_info=file_info,
                    source_lang=sample_obj.language,
                    output_lang=sample_obj.language,
                    style=style,
                    length=length,
                    engine_pref=engine_pref,
                    use_trocr=use_trocr,
                    force_ocr=force_ocr,
                    force_regenerate=False,
                    progress=progress,
                )
                return (
                    file_info,
                    processed,
                    summary_resp,
                    sample_obj.language,
                    sample_obj.language,
                    doc_card,
                    sum_meta,
                    sum_text,
                    kp_md,
                    raw_txt,
                    exp_status,
                    exp_file,
                )

            return _load_sample

        # Exports
        def on_export(fmt: str, summary_resp: Optional[SummaryResponse], processed_doc: Optional[ProcessedDocument]):
            if fmt == "raw":
                if not processed_doc:
                    return "Load and extract a PDF first to download extracted text.", gr.update(visible=False, value=None)
                art = export_extracted_text_txt(processed_doc.extraction)
                return f"**{art.format_name} ready:** {art.note}", gr.update(visible=True, value=str(art.file_path))

            if not summary_resp:
                return "Generate a summary first before exporting.", gr.update(visible=False, value=None)
            if fmt == "pdf":
                art = export_summary_pdf(summary_resp)
            elif fmt == "docx":
                art = export_summary_docx(summary_resp)
            else:
                art = export_summary_txt(summary_resp)
            return f"**{art.format_name} exported:** {art.note}", gr.update(visible=True, value=str(art.file_path))

        # Q&A
        def on_ask_question(question: str, processed_doc: Optional[ProcessedDocument], engine_pref: str, output_lang: str):
            if not processed_doc:
                return (
                    "<div class='notice-banner'>Please upload or load a sample PDF before asking questions.</div>",
                    "",
                )
            qa_res = answer_document_question(
                processed_doc=processed_doc,
                question=question,
                engine_preference=engine_pref,
                output_language=output_lang,
            )
            notice_html = (
                "<div class='notice-banner'>" + "<br/>".join(html.escape(n) for n in qa_res.notices) + "</div>"
                if qa_res.notices
                else ""
            )
            refs = ", ".join(qa_res.page_references) or "N/A"
            meta = (
                f"{notice_html}"
                f"<div class='meta-card'>"
                f"<div class='meta-grid'>"
                f"<div><div class='meta-label'>Q&amp;A Engine</div><div class='meta-value'>{html.escape(qa_res.engine_label)}</div></div>"
                f"<div><div class='meta-label'>Mode</div><div class='meta-value'>{'Generative Grounded Answer' if qa_res.is_generative else 'Local Document Retrieval'}</div></div>"
                f"<div><div class='meta-label'>Page References</div><div class='meta-value'>{html.escape(refs)}</div></div>"
                f"</div></div>"
            )
            return meta, qa_res.answer_markdown

        # Quiz
        def on_generate_quiz(processed_doc: Optional[ProcessedDocument], num_q: int, engine_pref: str, output_lang: str):
            empty_updates = [gr.update(visible=False, choices=[], value=None) for _ in range(MAX_QUIZ_SLOTS)]
            if not processed_doc:
                return (
                    None,
                    "Please load and extract a PDF first before generating a quiz.",
                    gr.update(visible=False),
                    "",
                    *empty_updates,
                )
            quiz = generate_quiz(
                processed_doc=processed_doc,
                num_questions=int(num_q),
                engine_preference=engine_pref,
                output_language=output_lang,
            )
            notices = "  \n".join(f"- {n}" for n in quiz.notices)
            info = f"**Quiz Engine:** {quiz.engine_used} ({len(quiz.questions)} questions)" + (f"\n{notices}" if notices else "")
            updates = []
            for i in range(MAX_QUIZ_SLOTS):
                if i < len(quiz.questions):
                    q = quiz.questions[i]
                    updates.append(
                        gr.update(
                            visible=True,
                            label=f"Q{i + 1} ({q.page_reference}): {q.question}",
                            choices=q.options,
                            value=None,
                        )
                    )
                else:
                    updates.append(gr.update(visible=False, choices=[], value=None))
            return quiz, info, gr.update(visible=len(quiz.questions) > 0), "", *updates

        def on_grade_quiz(quiz: Optional[QuizResult], *answers):
            if not quiz or not quiz.questions:
                return "Generate a quiz first."
            _, _, feedback_md = grade_quiz(quiz.questions, list(answers))
            return feedback_md

        # Flashcards
        def on_generate_flashcards(processed_doc: Optional[ProcessedDocument], num_cards: int, engine_pref: str, output_lang: str):
            if not processed_doc:
                return (
                    None,
                    0,
                    False,
                    "Please load and extract a PDF first before generating flashcards.",
                    _render_flashcard_html(None, 0, False),
                    [],
                )
            deck = generate_flashcards(
                processed_doc=processed_doc,
                num_cards=int(num_cards),
                engine_preference=engine_pref,
                output_language=output_lang,
            )
            notice_txt = f"**Engine:** {deck.engine_used} ({len(deck.cards)} flashcards)"
            if deck.notices:
                notice_txt += "\n" + "\n".join(f"- {n}" for n in deck.notices)
            rows = [[c.page_reference, c.concept, c.question, c.answer] for c in deck.cards]
            return deck, 0, False, notice_txt, _render_flashcard_html(deck, 0, False), rows

        def on_fc_step(deck: Optional[FlashcardDeck], idx: int, delta: int):
            if not deck or not deck.cards:
                return 0, False, _render_flashcard_html(None, 0, False)
            new_idx = (idx + delta) % len(deck.cards)
            return new_idx, False, _render_flashcard_html(deck, new_idx, False)

        def on_fc_flip(deck: Optional[FlashcardDeck], idx: int, revealed: bool):
            new_rev = not revealed
            return new_rev, _render_flashcard_html(deck, idx, new_rev)

        # ------------------------------------------------------------------
        # WIRE EVENTS
        # ------------------------------------------------------------------

        theme_toggle_btn.click(fn=None, inputs=[], outputs=[theme_toggle_btn], js=THEME_TOGGLE_JS)

        pdf_upload.change(
            fn=on_file_uploaded,
            inputs=[pdf_upload],
            outputs=[active_file_state, doc_meta_html],
        )

        clear_doc_btn.click(
            fn=on_clear_document,
            inputs=[],
            outputs=[
                pdf_upload,
                active_file_state,
                processed_doc_state,
                summary_state,
                quiz_state,
                flashcards_state,
                flashcard_idx_state,
                flashcard_rev_state,
                doc_meta_html,
                summary_meta_html,
                summary_box,
                keypoints_md,
                export_status_md,
                export_file_out,
                qa_meta_html,
                qa_answer_md,
                quiz_info_md,
                grade_quiz_btn,
                quiz_score_md,
                fc_stage_html,
                fc_notices_md,
                fc_table,
                extracted_text_box,
                *quiz_radios,
            ],
        )

        pipeline_inputs = [
            active_file_state,
            source_lang_dd,
            output_lang_dd,
            style_radio,
            length_radio,
            engine_dd,
            use_trocr_chk,
            force_ocr_chk,
        ]
        pipeline_outputs = [
            processed_doc_state,
            summary_state,
            doc_meta_html,
            summary_meta_html,
            summary_box,
            keypoints_md,
            extracted_text_box,
            export_status_md,
            export_file_out,
        ]

        summarize_btn.click(fn=on_summarize, inputs=pipeline_inputs, outputs=pipeline_outputs)
        regenerate_btn.click(fn=on_regenerate, inputs=pipeline_inputs, outputs=pipeline_outputs)

        for sample_key, btn in sample_buttons:
            btn.click(
                fn=_make_sample_handler(sample_key),
                inputs=[style_radio, length_radio, engine_dd, use_trocr_chk, force_ocr_chk],
                outputs=[
                    active_file_state,
                    processed_doc_state,
                    summary_state,
                    source_lang_dd,
                    output_lang_dd,
                    doc_meta_html,
                    summary_meta_html,
                    summary_box,
                    keypoints_md,
                    extracted_text_box,
                    export_status_md,
                    export_file_out,
                ],
            )

        copy_btn.click(fn=None, inputs=[summary_box], outputs=[export_status_md], js=COPY_SUMMARY_JS)
        export_pdf_btn.click(
            fn=lambda s, d: on_export("pdf", s, d),
            inputs=[summary_state, processed_doc_state],
            outputs=[export_status_md, export_file_out],
        )
        export_docx_btn.click(
            fn=lambda s, d: on_export("docx", s, d),
            inputs=[summary_state, processed_doc_state],
            outputs=[export_status_md, export_file_out],
        )
        export_txt_btn.click(
            fn=lambda s, d: on_export("txt", s, d),
            inputs=[summary_state, processed_doc_state],
            outputs=[export_status_md, export_file_out],
        )
        export_raw_btn.click(
            fn=lambda s, d: on_export("raw", s, d),
            inputs=[summary_state, processed_doc_state],
            outputs=[export_status_md, export_file_out],
        )

        # Q&A wiring
        qa_ask_btn.click(
            fn=on_ask_question,
            inputs=[qa_input, processed_doc_state, engine_dd, output_lang_dd],
            outputs=[qa_meta_html, qa_answer_md],
        )
        qa_input.submit(
            fn=on_ask_question,
            inputs=[qa_input, processed_doc_state, engine_dd, output_lang_dd],
            outputs=[qa_meta_html, qa_answer_md],
        )
        for q_text, p_btn in zip(PRESET_QUESTIONS, preset_btns):
            p_btn.click(
                fn=lambda doc, eng, out_lang, q=q_text: (q, *on_ask_question(q, doc, eng, out_lang)),
                inputs=[processed_doc_state, engine_dd, output_lang_dd],
                outputs=[qa_input, qa_meta_html, qa_answer_md],
            )

        # Quiz wiring
        generate_quiz_btn.click(
            fn=on_generate_quiz,
            inputs=[processed_doc_state, quiz_count_slider, engine_dd, output_lang_dd],
            outputs=[quiz_state, quiz_info_md, grade_quiz_btn, quiz_score_md, *quiz_radios],
        )
        grade_quiz_btn.click(
            fn=on_grade_quiz,
            inputs=[quiz_state, *quiz_radios],
            outputs=[quiz_score_md],
        )

        # Flashcard wiring
        generate_fc_btn.click(
            fn=on_generate_flashcards,
            inputs=[processed_doc_state, fc_count_slider, engine_dd, output_lang_dd],
            outputs=[
                flashcards_state,
                flashcard_idx_state,
                flashcard_rev_state,
                fc_notices_md,
                fc_stage_html,
                fc_table,
            ],
        )
        fc_prev_btn.click(
            fn=lambda d, i: on_fc_step(d, i, -1),
            inputs=[flashcards_state, flashcard_idx_state],
            outputs=[flashcard_idx_state, flashcard_rev_state, fc_stage_html],
        )
        fc_next_btn.click(
            fn=lambda d, i: on_fc_step(d, i, +1),
            inputs=[flashcards_state, flashcard_idx_state],
            outputs=[flashcard_idx_state, flashcard_rev_state, fc_stage_html],
        )
        fc_flip_btn.click(
            fn=on_fc_flip,
            inputs=[flashcards_state, flashcard_idx_state, flashcard_rev_state],
            outputs=[flashcard_rev_state, fc_stage_html],
        )

        refresh_diag_btn.click(fn=_render_diagnostics_markdown, inputs=[], outputs=[diagnostics_md])

    return demo


def build_gradio_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.Color(
            c50="#FFF1F0",
            c100="#FFDCD9",
            c200="#FFB8B3",
            c300="#FF837A",
            c400="#F44336",
            c500="#E10600",
            c600="#C40500",
            c700="#9E0400",
            c800="#7A0300",
            c900="#570200",
            c950="#3B0100",
        ),
        neutral_hue=gr.themes.Color(
            c50="#FFFFFF",
            c100="#F6F6F6",
            c200="#EDEDED",
            c300="#D8D8D8",
            c400="#C0C0C0",
            c500="#8A8A8A",
            c600="#5E5E5E",
            c700="#363636",
            c800="#2A2A2A",
            c900="#1F1F1F",
            c950="#141414",
        ),
        font=["Inter", "system-ui", "sans-serif"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch PDF Auto Summarizer Gradio workspace.")
    parser.add_argument("--host", default=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("GRADIO_SERVER_PORT", os.getenv("PORT", "7860"))))
    parser.add_argument("--share", action="store_true", default=False)
    args, _ = parser.parse_known_args()

    demo = create_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=build_gradio_theme(),
        css=CUSTOM_CSS,
        head=GOOGLE_FONTS_HEAD,
        allowed_paths=[str(TEMP_MANAGER.root_dir), str(SAMPLES_DIR)],
        strict_cors=False,
        ssr_mode=False,
    )


if __name__ == "__main__":
    main()
