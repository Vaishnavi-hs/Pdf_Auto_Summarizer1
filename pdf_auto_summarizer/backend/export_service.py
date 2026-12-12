"""Unicode-safe export service for PDF (ReportLab), DOCX (python-docx), TXT, and Extracted Text."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from docx import Document as DocxDocument
from docx.shared import Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from backend.config import TEMP_MANAGER, resolve_font_path
from backend.language_detector import detect_language
from backend.summarizer import SummaryResponse
from backend.text_extractor import DocumentExtractionResult


@dataclass
class ExportArtifact:
    file_path: Path
    format_name: str
    font_verified: bool
    note: str


def _xml_safe(text: str) -> str:
    """Strip NULL bytes and XML-illegal ASCII control characters while preserving Unicode text."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text or "")


def _safe_filename_stem(name: str) -> str:
    stem = Path(name or "summary").stem
    cleaned = re.sub(r"[^\w\-\s]", "", stem, flags=re.UNICODE).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:50] or "pdf_summary"


def _register_unicode_fonts(language: str) -> Tuple[str, str, bool]:
    """Verify and register Noto Sans TTF fonts for ReportLab export."""
    reg_path = resolve_font_path(language, bold=False)
    bold_path = resolve_font_path(language, bold=True)
    if not reg_path:
        return "Helvetica", "Helvetica-Bold", False

    reg_name = f"ExportFont_{language}_Reg"
    bold_name = f"ExportFont_{language}_Bold"
    registered = set(pdfmetrics.getRegisteredFontNames())
    if reg_name not in registered:
        pdfmetrics.registerFont(TTFont(reg_name, str(reg_path)))
    if bold_path and bold_name not in registered:
        pdfmetrics.registerFont(TTFont(bold_name, str(bold_path)))
    elif not bold_path:
        bold_name = reg_name
    return reg_name, bold_name, True


def _rl_mixed_markup(text: str, script_lang: str, latin_font: str) -> str:
    """Escape text for ReportLab Paragraph and wrap ASCII/Latin runs in Latin Noto font when using Indic fonts."""
    safe = _xml_safe(text)
    if script_lang == "English":
        return html.escape(safe).replace("\n", "<br/>")
    # Wrap contiguous Latin/ASCII letter runs (including [p. 1], URLs, acronyms) in Latin font
    parts = re.split(r"([A-Za-z0-9\[\]\(\)\.\,\:\-\_\/\|]+(?:\s+[A-Za-z0-9\[\]\(\)\.\,\:\-\_\/\|]+)*)", safe)
    out_parts: List[str] = []
    for part in parts:
        if not part:
            continue
        escaped = html.escape(part).replace("\n", "<br/>")
        if re.search(r"[A-Za-z]", part):
            out_parts.append(f'<font name="{latin_font}">{escaped}</font>')
        else:
            out_parts.append(escaped)
    return "".join(out_parts)


def export_summary_txt(summary: SummaryResponse) -> ExportArtifact:
    """Export structured summary to UTF-8 plain text."""
    out = TEMP_MANAGER.create_temp_file(
        suffix=".txt",
        prefix=f"{_safe_filename_stem(summary.document_title)}_summary_",
    )
    lines = [
        f"DOCUMENT TITLE : {summary.document_title}",
        f"SUMMARY TYPE   : {summary.style} ({summary.length})",
        f"SOURCE LANG    : {summary.source_language}",
        f"OUTPUT LANG    : {summary.actual_output_language}",
        f"ENGINE USED    : {summary.engine_used}",
        f"EXTRACTION     : {summary.extraction_method}",
        f"PAGE REFS      : {', '.join(summary.page_references) or 'N/A'}",
        "=" * 72,
        "",
        "SUMMARY",
        "-" * 72,
        summary.summary_text.strip(),
        "",
    ]
    if summary.key_points:
        lines.extend(["KEY POINTS", "-" * 72])
        lines.extend(f"- {kp}" for kp in summary.key_points)
        lines.append("")
    if summary.important_terms:
        lines.extend(["IMPORTANT TERMS", "-" * 72, ", ".join(summary.important_terms), ""])

    out.write_text("\n".join(lines), encoding="utf-8")
    return ExportArtifact(
        file_path=out,
        format_name="TXT",
        font_verified=True,
        note="UTF-8 plain text exported with full Unicode support.",
    )


def export_extracted_text_txt(extraction: DocumentExtractionResult) -> ExportArtifact:
    """Export raw page-referenced extracted text to UTF-8 TXT."""
    out = TEMP_MANAGER.create_temp_file(
        suffix=".txt",
        prefix=f"{_safe_filename_stem(extraction.file_name)}_extracted_",
    )
    header = [
        f"DOCUMENT TITLE : {extraction.file_name}",
        f"PAGES PROCESSED: {extraction.processed_pages} / {extraction.total_pages}",
        f"DETECTED LANG  : {extraction.detected_language.language}",
        f"EXTRACTION     : {extraction.extraction_summary}",
        "=" * 72,
        "",
    ]
    page_blocks = []
    for p in extraction.pages:
        page_blocks.append(f"--- PAGE {p.page_number} ({p.method}) ---\n{p.text}\n")
    out.write_text("\n".join(header + page_blocks), encoding="utf-8")
    return ExportArtifact(
        file_path=out,
        format_name="Extracted TXT",
        font_verified=True,
        note="Extracted page-by-page UTF-8 text exported.",
    )


def export_summary_pdf(summary: SummaryResponse) -> ExportArtifact:
    """Export summary to PDF via ReportLab using verified Unicode TTF fonts with Latin fallback for mixed text."""
    script_lang = detect_language(summary.summary_text, "Auto-detect").language
    font_lang = script_lang if script_lang != "English" else summary.actual_output_language
    font_reg, font_bold, font_ok = _register_unicode_fonts(font_lang)
    latin_reg, latin_bold, _ = _register_unicode_fonts("English")

    out = TEMP_MANAGER.create_temp_file(
        suffix=".pdf",
        prefix=f"{_safe_filename_stem(summary.document_title)}_summary_",
    )

    signal_red = colors.HexColor("#E10600")
    charcoal = colors.HexColor("#2A2A2A")
    dark = colors.HexColor("#1F1F1F")
    muted = colors.HexColor("#555555")

    title_style = ParagraphStyle("Title", fontName=font_bold, fontSize=16, leading=22, textColor=dark, spaceAfter=4)
    meta_style = ParagraphStyle("Meta", fontName=latin_reg, fontSize=9.2, leading=14, textColor=muted, spaceAfter=3)
    h2_style = ParagraphStyle("H2", fontName=latin_bold, fontSize=12, leading=17, textColor=charcoal, spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle("Body", fontName=font_reg, fontSize=10.5, leading=16.5, textColor=dark, spaceAfter=7)
    bullet_style = ParagraphStyle("Bullet", fontName=font_reg, fontSize=10.2, leading=15.5, textColor=charcoal, leftIndent=12, spaceAfter=5)

    story = [
        Paragraph(_rl_mixed_markup(summary.document_title, font_lang, latin_bold), title_style),
        Paragraph(
            html.escape(
                f"Summary Type: {summary.style} ({summary.length})  |  "
                f"Output Language: {summary.actual_output_language}  |  "
                f"Engine: {summary.engine_used}"
            ),
            meta_style,
        ),
        Paragraph(
            html.escape(
                f"Extraction: {summary.extraction_method}  |  "
                f"Page References: {', '.join(summary.page_references) or 'N/A'}"
            ),
            meta_style,
        ),
        HRFlowable(width="100%", thickness=1.5, color=signal_red, spaceBefore=6, spaceAfter=12),
        Paragraph("Summary", h2_style),
    ]

    for para in summary.summary_text.split("\n\n"):
        clean_p = para.strip()
        if clean_p:
            story.append(Paragraph(_rl_mixed_markup(clean_p, font_lang, latin_reg), body_style))

    if summary.key_points:
        story.append(Spacer(1, 4))
        story.append(Paragraph("Key Points", h2_style))
        for kp in summary.key_points:
            story.append(Paragraph(f'<font name="{latin_reg}">•</font> {_rl_mixed_markup(kp, font_lang, latin_reg)}', bullet_style))

    if summary.important_terms:
        story.append(Spacer(1, 4))
        story.append(Paragraph("Important Terms", h2_style))
        story.append(Paragraph(_rl_mixed_markup(", ".join(summary.important_terms), font_lang, latin_reg), body_style))

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=f"Summary — {summary.document_title}",
    )
    doc.build(story)

    note = (
        f"PDF exported using verified Noto Unicode font for {font_lang}."
        if font_ok
        else f"PDF exported with fallback Helvetica font (Unicode TTF font for {font_lang} was not found)."
    )
    return ExportArtifact(file_path=out, format_name="PDF", font_verified=font_ok, note=note)


def export_summary_docx(summary: SummaryResponse) -> ExportArtifact:
    """Export summary to DOCX via python-docx with Unicode-friendly Noto Sans font metadata."""
    script_lang = detect_language(summary.summary_text, "Auto-detect").language
    font_lang = script_lang if script_lang != "English" else summary.actual_output_language
    font_path = resolve_font_path(font_lang, bold=False)
    font_family_map = {
        "English": "Noto Sans",
        "Kannada": "Noto Sans Kannada",
        "Hindi": "Noto Sans Devanagari",
        "Tamil": "Noto Sans Tamil",
        "Telugu": "Noto Sans Telugu",
    }
    chosen_font = font_family_map.get(font_lang, "Noto Sans")

    doc = DocxDocument()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = chosen_font
    normal_style.font.size = Pt(11)

    title_p = doc.add_heading(_xml_safe(summary.document_title), level=1)
    for run in title_p.runs:
        run.font.name = chosen_font
        run.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)

    meta_lines = [
        f"Summary Type: {summary.style} ({summary.length})",
        f"Source Language: {summary.source_language} | Output Language: {summary.actual_output_language}",
        f"Processing Engine: {summary.engine_used}",
        f"Extraction Method: {summary.extraction_method}",
        f"Page References: {', '.join(summary.page_references) or 'N/A'}",
    ]
    meta_p = doc.add_paragraph(_xml_safe("\n".join(meta_lines)))
    for run in meta_p.runs:
        run.font.name = chosen_font
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    h1 = doc.add_heading("Summary", level=2)
    for run in h1.runs:
        run.font.name = chosen_font
        run.font.color.rgb = RGBColor(0xE1, 0x06, 0x00)

    for para in summary.summary_text.split("\n\n"):
        if para.strip():
            p = doc.add_paragraph(_xml_safe(para.strip()))
            for run in p.runs:
                run.font.name = chosen_font

    if summary.key_points:
        h2 = doc.add_heading("Key Points", level=2)
        for run in h2.runs:
            run.font.name = chosen_font
        for kp in summary.key_points:
            p = doc.add_paragraph(_xml_safe(kp), style="List Bullet")
            for run in p.runs:
                run.font.name = chosen_font

    if summary.important_terms:
        h3 = doc.add_heading("Important Terms", level=2)
        for run in h3.runs:
            run.font.name = chosen_font
        p = doc.add_paragraph(_xml_safe(", ".join(summary.important_terms)))
        for run in p.runs:
            run.font.name = chosen_font

    out = TEMP_MANAGER.create_temp_file(
        suffix=".docx",
        prefix=f"{_safe_filename_stem(summary.document_title)}_summary_",
    )
    doc.save(str(out))

    return ExportArtifact(
        file_path=out,
        format_name="DOCX",
        font_verified=font_path is not None,
        note=f"DOCX exported with UTF-8 Unicode text and `{chosen_font}` font family.",
    )
