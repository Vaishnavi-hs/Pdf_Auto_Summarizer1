"""Document-grounded multiple-choice Quiz Generator with Gemini AI and Local NLP cloze fallback."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from backend.gemini_service import GEMINI_SERVICE, GeminiService, GeminiServiceError
from backend.local_nlp import (
    _extract_important_terms,
    _score_sentences_tfidf_textrank,
    _unicode_word_tokens,
    extract_indexed_sentences,
)
from backend.pdf_processor import ProcessedDocument


@dataclass
class QuizQuestion:
    question: str
    options: List[str]
    correct_index: int
    explanation: str
    page_reference: str


@dataclass
class QuizResult:
    questions: List[QuizQuestion]
    engine_used: str
    notices: List[str] = field(default_factory=list)


def _deterministic_rng(seed_str: str) -> random.Random:
    digest = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:8], 16)
    return random.Random(digest)


def _build_local_quiz(processed_doc: ProcessedDocument, num_questions: int = 5) -> QuizResult:
    """Build strictly grounded fill-in-the-blank & factual MCQs from actual extracted sentences."""
    ext = processed_doc.extraction
    lang = ext.detected_language.language
    sentences = extract_indexed_sentences(ext, language=lang)
    notices: List[str] = [
        "Generated via Local NLP (strictly grounded in extracted document sentences and key terms)."
    ]

    if len(sentences) < 2:
        return QuizResult(
            questions=[],
            engine_used="Local NLP Quiz Generator",
            notices=notices + ["Not enough extracted sentences to build quiz questions."],
        )

    scores, _ = _score_sentences_tfidf_textrank(sentences, language=lang)
    ranked_indices = sorted(range(len(sentences)), key=lambda i: float(scores[i]), reverse=True)
    key_terms = _extract_important_terms(sentences, language=lang, top_k=24)

    # Collect candidate vocabulary tokens across document for realistic distractors
    all_vocab: List[str] = []
    seen_vocab = set()
    for term in key_terms:
        if " " not in term and len(term) >= 4:
            low = term.lower()
            if low not in seen_vocab:
                seen_vocab.add(low)
                all_vocab.append(term)
    for sent in sentences:
        for tok in _unicode_word_tokens(sent.text, language=lang):
            if len(tok) >= 4 and tok.lower() not in seen_vocab:
                seen_vocab.add(tok.lower())
                all_vocab.append(tok)

    rng = _deterministic_rng(processed_doc.content_hash)
    questions: List[QuizQuestion] = []
    used_answers = set()

    for idx in ranked_indices:
        if len(questions) >= num_questions:
            break
        sent = sentences[idx]
        if len(sent.text) < 45 or len(sent.text) > 320:
            continue

        # Find a salient document term appearing verbatim in this sentence
        sent_tokens = _unicode_word_tokens(sent.text, language=lang)
        candidates = [
            t for t in all_vocab[:30]
            if t.lower() not in used_answers
            and t.lower() in [st.lower() for st in sent_tokens]
        ]
        if not candidates:
            # Fall back to longest informative token in sentence
            candidates = sorted(
                [t for t in sent_tokens if len(t) >= 5 and t.lower() not in used_answers],
                key=len,
                reverse=True,
            )
        if not candidates:
            continue

        answer_term = candidates[0]
        # Replace exact term once in sentence (case-insensitive)
        pattern = re.compile(re.escape(answer_term), flags=re.IGNORECASE)
        match = pattern.search(sent.text)
        if not match:
            continue
        exact_surface = match.group(0)
        blanked = sent.text[: match.start()] + "________" + sent.text[match.end() :]

        distractor_pool = [
            w for w in all_vocab
            if w.lower() != exact_surface.lower()
            and w.lower() not in sent.text.lower()
            and abs(len(w) - len(exact_surface)) <= 8
        ]
        if len(distractor_pool) < 3:
            distractor_pool = [w for w in all_vocab if w.lower() != exact_surface.lower()]
        if len(distractor_pool) < 3:
            continue

        distractors = rng.sample(distractor_pool[:20], 3)
        options = [exact_surface] + distractors
        rng.shuffle(options)
        correct_idx = options.index(exact_surface)
        used_answers.add(answer_term.lower())

        questions.append(
            QuizQuestion(
                question=f"According to Page {sent.page_number}, complete the statement from the document:\n\"{blanked}\"",
                options=options,
                correct_index=correct_idx,
                explanation=f"Source text (Page {sent.page_number}): \"{sent.text}\"",
                page_reference=f"Page {sent.page_number}",
            )
        )

    return QuizResult(
        questions=questions,
        engine_used="Local NLP Quiz Generator",
        notices=notices,
    )


def generate_quiz(
    processed_doc: ProcessedDocument,
    num_questions: int = 5,
    engine_preference: str = "Automatic",
    output_language: str = "English",
    gemini_service: Optional[GeminiService] = None,
) -> QuizResult:
    """Generate a grounded quiz via Gemini AI with automatic Local NLP fallback."""
    gemini = gemini_service or GEMINI_SERVICE
    notices: List[str] = []

    want_gemini = engine_preference in ("Automatic", "Gemini AI")
    if want_gemini and gemini.is_configured():
        try:
            raw_items = gemini.generate_quiz(
                extraction=processed_doc.extraction,
                num_questions=num_questions,
                output_language=output_language,
            )
            if raw_items:
                questions = [
                    QuizQuestion(
                        question=it["question"],
                        options=it["options"],
                        correct_index=it["correct_index"],
                        explanation=it["explanation"],
                        page_reference=it["page_reference"],
                    )
                    for it in raw_items
                ]
                return QuizResult(
                    questions=questions,
                    engine_used=f"Gemini AI ({gemini.model_name})",
                    notices=notices,
                )
        except GeminiServiceError as exc:
            notices.append(f"Gemini quiz generation unavailable ({exc.category}); used Local NLP fallback.")
        except Exception as exc:
            notices.append(f"Gemini quiz error ({exc}); used Local NLP fallback.")
    elif want_gemini and not gemini.is_configured():
        notices.append("GEMINI_API_KEY not configured; using Local NLP Quiz Generator.")

    local_res = _build_local_quiz(processed_doc, num_questions=num_questions)
    local_res.notices = notices + local_res.notices
    return local_res


def grade_quiz(
    questions: List[QuizQuestion],
    selected_answers: List[Optional[str]],
) -> Tuple[int, int, str]:
    """Evaluate user answers, compute score, and format detailed feedback markdown."""
    if not questions:
        return 0, 0, "Generate a quiz first to grade your answers."

    correct = 0
    total = len(questions)
    lines: List[str] = []

    for i, q in enumerate(questions):
        chosen = selected_answers[i] if i < len(selected_answers) else None
        correct_opt = q.options[q.correct_index]
        is_right = chosen == correct_opt
        if is_right:
            correct += 1
        status_icon = "Correct" if is_right else "Incorrect"
        lines.append(
            f"**Q{i + 1} ({q.page_reference}) — {status_icon}**  \n"
            f"- Your answer: `{chosen or 'Not answered'}`  \n"
            f"- Correct answer: **`{correct_opt}`**  \n"
            f"- Explanation: {q.explanation}\n"
        )

    pct = round((correct / max(total, 1)) * 100)
    header = f"### Quiz Score: {correct} / {total} ({pct}%)\n\n"
    return correct, total, header + "\n".join(lines)
