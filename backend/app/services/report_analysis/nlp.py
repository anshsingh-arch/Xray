"""Deterministic medical NLP for radiology report sections, findings, negation, and summaries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

from backend.app.schemas.report import (
    ExtractedRecommendation,
    ExtractedReportFinding,
    ReportSection,
)


SECTION_ALIASES: Dict[str, str] = {
    "clinical history": "Clinical History",
    "history": "Clinical History",
    "indication": "Clinical History",
    "clinical indication": "Clinical History",
    "reason for exam": "Clinical History",
    "comparison": "Comparison",
    "technique": "Technique",
    "examination": "Technique",
    "exam": "Technique",
    "findings": "Findings",
    "radiographic findings": "Findings",
    "impression": "Impression",
    "conclusion": "Impression",
    "summary": "Impression",
    "assessment": "Impression",
    "recommendation": "Recommendations",
    "recommendations": "Recommendations",
    "follow-up": "Recommendations",
    "follow up": "Recommendations",
}

SECTION_HEADER_RE = re.compile(
    r"(?im)^\s*(clinical\s+history|clinical\s+indication|reason\s+for\s+exam|history|indication|"
    r"comparison|technique|examination|exam|radiographic\s+findings|findings|"
    r"impression|conclusion|summary|assessment|recommendations?|follow[-\s]?up)\s*[:\-]\s*(.*)$"
)

# Curated chest radiology concepts mapped to regex patterns and simple-language explanations
RADIOLOGY_CONCEPTS: List[Tuple[str, re.Pattern[str], str]] = [
    ("Pleural effusion", re.compile(r"\b(?:pleural\s+effusions?|effusions?|blunting\s+of\s+the\s+costophrenic\s+angles?)\b", re.I), "fluid around the lungs"),
    ("Pneumothorax", re.compile(r"\b(?:pneumothoraces|pneumothorax|apical\s+air)\b", re.I), "air in the space outside the lung"),
    ("Cardiomegaly", re.compile(r"\b(?:cardiomegaly|enlarged\s+(?:cardiac\s+silhouette|heart)|cardiac\s+enlargement)\b", re.I), "an enlarged heart shadow"),
    ("Consolidation", re.compile(r"\b(?:consolidations?|airspace\s+consolidation)\b", re.I), "a dense area of lung tissue often caused by fluid or infection"),
    ("Pulmonary edema", re.compile(r"\b(?:pulmonary\s+edema|vascular\s+congestion|pulmonary\s+venous\s+congestion|interstitial\s+edema)\b", re.I), "excess fluid in the lung tissue or blood vessels"),
    ("Atelectasis", re.compile(r"\b(?:atelectasis|atelectatic\s+changes?|subsegmental\s+collapse|volume\s+loss)\b", re.I), "partial collapse or incomplete expansion of part of the lung"),
    ("Pneumonia", re.compile(r"\b(?:pneumonia|infectious\s+process|bronchopneumonia)\b", re.I), "lung infection/inflammation"),
    ("Infiltrate / Opacity", re.compile(r"\b(?:infiltrates?|infiltration|pulmonary\s+opacit(?:y|ies)|airspace\s+opacit(?:y|ies)|lung\s+opacit(?:y|ies)|focal\s+opacit(?:y|ies))\b", re.I), "an area of increased haziness or density in the lungs"),
    ("Emphysema / COPD", re.compile(r"\b(?:emphysema|emphysematous\s+changes?|hyperinflation|hyperinflated\s+lungs?)\b", re.I), "chronic lung air-trapping or emphysema changes"),
    ("Pulmonary fibrosis / Interstitial markings", re.compile(r"\b(?:pulmonary\s+fibrosis|fibrotic\s+changes?|interstitial\s+markings|reticular\s+opacities)\b", re.I), "scarring or thickened tissue markings in the lungs"),
    ("Pulmonary nodule", re.compile(r"\b(?:pulmonary\s+nodules?|lung\s+nodules?|nodular\s+opacit(?:y|ies)|nodules?)\b", re.I), "a small rounded spot in the lung"),
    ("Pulmonary mass", re.compile(r"\b(?:pulmonary\s+mass(?:es)?|lung\s+mass(?:es)?|mediastinal\s+mass(?:es)?)\b", re.I), "a larger abnormal growth or shadow"),
    ("Rib or bone fracture", re.compile(r"\b(?:rib\s+fractures?|clavicle\s+fractures?|acute\s+fractures?|fractures?)\b", re.I), "a bone fracture"),
    ("Hiatal hernia", re.compile(r"\b(?:hiatal\s+hernia)\b", re.I), "part of the stomach protruding upward through the diaphragm"),
    ("Widened mediastinum", re.compile(r"\b(?:widened\s+mediastinum|enlarged\s+cardiomediastin(?:um|al)|mediastinal\s+widening)\b", re.I), "widening of the central chest compartment"),
    ("Pleural thickening", re.compile(r"\b(?:pleural\s+thickening|apical\s+capping)\b", re.I), "thickening of the lining around the lung"),
    ("Support devices / lines", re.compile(r"\b(?:endotracheal\s+tube|central\s+venous\s+catheter|picc\s+line|pacemaker|chest\s+tube|nasogastric\s+tube)\b", re.I), "medical tubes, lines, or implanted devices"),
]

# Negation and uncertainty cues ordered from longest/most-specific to shortest
PRE_NEGATION_CUES: List[str] = [
    "no radiographic evidence of",
    "no definite evidence of",
    "no convincing evidence of",
    "no evidence of",
    "no sign of",
    "no signs of",
    "negative for",
    "absence of",
    "ruled out for",
    "ruled out",
    "rule out",
    "without evidence of",
    "without acute",
    "without",
    "free of",
    "clear of",
    "unremarkable for",
    "no acute",
    "no significant",
    "no focal",
    "no large",
    "no",
    "nor",
    "neither",
]

POST_NEGATION_CUES: List[str] = [
    "is not seen",
    "are not seen",
    "not seen",
    "not identified",
    "not present",
    "not detected",
    "is absent",
    "are absent",
    "is ruled out",
    "are ruled out",
    "has resolved",
    "have resolved",
]

PRE_UNCERTAINTY_CUES: List[str] = [
    "cannot be excluded",
    "cannot exclude",
    "cannot be ruled out",
    "cannot rule out",
    "could not exclude",
    "difficult to exclude",
    "suspicious for",
    "suggestive of",
    "concerning for",
    "compatible with",
    "consistent with possible",
    "differential includes",
    "may represent",
    "might represent",
    "could represent",
    "equivocal for",
    "questionable",
    "possible",
    "possibly",
    "probable",
    "probably",
    "suspected",
    "likely",
    "versus",
]

POST_UNCERTAINTY_CUES: List[str] = [
    "cannot be excluded",
    "cannot be ruled out",
    "is possible",
    "is suspected",
    "is equivocal",
]

CLAUSE_BREAK_RE = re.compile(r"\b(?:but|however|although|except|whereas)\b|[;.]")

RECOMMENDATION_RE = re.compile(
    r"\b(?:recommend(?:ed|s|ation)?|suggest(?:ed|s)?\s+(?:follow[-\s]?up|ct|chest\s+ct|clinical\s+correlation|repeat)|"
    r"correlate\s+clinically|clinical\s+correlation\s+(?:is\s+)?(?:advised|recommended|suggested)|"
    r"follow[-\s]?up\s+(?:imaging|radiograph|x-?ray|ct|chest\s+ct|in\s+\d+)|"
    r"repeat\s+(?:chest\s+)?(?:radiograph|x-?ray|imaging)|"
    r"further\s+evaluation\s+with)\b",
    re.I,
)


def split_sections(text: str) -> List[ReportSection]:
    """Detect structured radiology report sections while preserving order and text."""
    lines = text.splitlines()
    sections: List[ReportSection] = []
    current_name = "General"
    current_lines: List[str] = []

    def _flush() -> None:
        joined = "\n".join(current_lines).strip()
        if joined:
            sections.append(ReportSection(name=current_name, text=joined))

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if current_lines:
                current_lines.append("")
            continue
        match = SECTION_HEADER_RE.match(line)
        if match:
            _flush()
            raw_header = re.sub(r"\s+", " ", match.group(1).strip().lower())
            current_name = SECTION_ALIASES.get(raw_header, match.group(1).strip().title())
            current_lines = []
            trailing = match.group(2).strip()
            if trailing:
                current_lines.append(trailing)
        else:
            current_lines.append(line)

    _flush()
    return sections


def split_sentences(text: str) -> List[str]:
    """Split section text into clean, verbatim sentences."""
    normalized = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n"))
    # Split on newlines or sentence-ending punctuation followed by whitespace
    chunks = re.split(r"(?<=[.!?])\s+|\n+", normalized)
    return [c.strip() for c in chunks if c and c.strip()]


@dataclass
class _ClausePolarity:
    status: Literal["present", "absent_negated", "uncertain"]
    cue: Optional[str]


def _classify_mention_in_sentence(sentence: str, match_start: int, match_end: int) -> _ClausePolarity:
    """Apply NegEx-inspired clause-scoped negation and uncertainty detection."""
    # Restrict context to the local clause around the matched medical phrase
    left_full = sentence[:match_start]
    right_full = sentence[match_end:]

    left_parts = CLAUSE_BREAK_RE.split(left_full)
    left_clause = left_parts[-1].lower()

    right_parts = CLAUSE_BREAK_RE.split(right_full)
    right_clause = right_parts[0].lower()

    # Check uncertainty cues first if explicitly hedging (e.g., "cannot exclude" vs "no")
    for cue in PRE_UNCERTAINTY_CUES:
        if re.search(rf"\b{re.escape(cue)}\b", left_clause):
            return _ClausePolarity(status="uncertain", cue=cue)

    for cue in POST_UNCERTAINTY_CUES:
        if re.search(rf"\b{re.escape(cue)}\b", right_clause):
            return _ClausePolarity(status="uncertain", cue=cue)

    # Check negation cues within the same clause (also handle comma-separated lists like "No pneumothorax, pleural effusion, or consolidation")
    # Walk backward across commas within the same non-contrastive sentence fragment if preceded by a negation trigger
    left_sentence_frag = re.split(r"\b(?:but|however|although|except|whereas)\b|[;.]", left_full)[-1].lower()
    for cue in PRE_NEGATION_CUES:
        # Look for cue starting a negated list (e.g. "no pneumothorax, effusion, or consolidation")
        if re.search(rf"\b{re.escape(cue)}\b", left_clause):
            return _ClausePolarity(status="absent_negated", cue=cue)
        # If there's a comma-separated list under an initial "no ..." / "without ..." in the same fragment
        list_match = re.search(rf"\b{re.escape(cue)}\b([^.;]*)$", left_sentence_frag)
        if list_match:
            between = list_match.group(1)
            # Ensure no affirmative verb intervened between the cue and our term
            if not re.search(r"\b(?:is|are|was|were|demonstrates?|shows?|reveals?|present)\b", between):
                return _ClausePolarity(status="absent_negated", cue=cue)

    for cue in POST_NEGATION_CUES:
        if re.search(rf"\b{re.escape(cue)}\b", right_clause):
            return _ClausePolarity(status="absent_negated", cue=cue)

    return _ClausePolarity(status="present", cue=None)


def analyze_report_text(
    extracted_text: str,
) -> Tuple[List[ReportSection], List[ExtractedReportFinding], List[ExtractedRecommendation], str]:
    """Extract sections, negated/uncertain/present findings, recommendations, and plain summary."""
    sections = split_sections(extracted_text)
    if not sections and extracted_text.strip():
        sections = [ReportSection(name="General", text=extracted_text.strip())]

    findings: List[ExtractedReportFinding] = []
    recommendations: List[ExtractedRecommendation] = []
    seen_finding_keys: set[tuple[str, str, str]] = set()
    seen_rec_sentences: set[str] = set()

    for section in sections:
        sentences = split_sentences(section.text)
        for sentence in sentences:
            # Skip pure clinical history questions from being marked as confirmed present findings unless clearly stated,
            # though we still record section name so provenance is transparent!
            for term, pattern, _ in RADIOLOGY_CONCEPTS:
                for m in pattern.finditer(sentence):
                    polarity = _classify_mention_in_sentence(sentence, m.start(), m.end())
                    dedup_key = (term, section.name, sentence)
                    if dedup_key in seen_finding_keys:
                        continue
                    seen_finding_keys.add(dedup_key)
                    findings.append(
                        ExtractedReportFinding(
                            term=term,
                            matched_phrase=m.group(0),
                            status=polarity.status,
                            polarity_cue=polarity.cue,
                            section=section.name,
                            source_sentence=sentence,
                        )
                    )

            if section.name == "Recommendations" or RECOMMENDATION_RE.search(sentence):
                if sentence not in seen_rec_sentences:
                    seen_rec_sentences.add(sentence)
                    recommendations.append(
                        ExtractedRecommendation(
                            recommendation_text=sentence,
                            section=section.name,
                            source_sentence=sentence,
                        )
                    )

    summary = _build_plain_language_summary(sections, findings, recommendations)
    return sections, findings, recommendations, summary


def _build_plain_language_summary(
    sections: List[ReportSection],
    findings: List[ExtractedReportFinding],
    recommendations: List[ExtractedRecommendation],
) -> str:
    """Build a strictly grounded plain-language summary without inventing or altering findings."""
    gloss_map = {term: gloss for term, _, gloss in RADIOLOGY_CONCEPTS}

    # Prefer Impression & Findings over Clinical History when summarizing reported observations
    clinical_findings = [f for f in findings if f.section != "Clinical History"]
    if not clinical_findings:
        clinical_findings = findings

    present = [f for f in clinical_findings if f.status == "present"]
    uncertain = [f for f in clinical_findings if f.status == "uncertain"]
    negated = [f for f in clinical_findings if f.status == "absent_negated"]

    parts: List[str] = []

    if present:
        items = [f"{f.term} ({gloss_map.get(f.term, f.term)})" for f in present]
        unique_items = list(dict.fromkeys(items))
        parts.append("Reported findings noted as present: " + "; ".join(unique_items) + ".")

    if uncertain:
        items = [f"{f.term} ({gloss_map.get(f.term, f.term)})" for f in uncertain]
        unique_items = list(dict.fromkeys(items))
        parts.append("Findings described as uncertain or possible: " + "; ".join(unique_items) + ".")

    if negated:
        items = list(dict.fromkeys(f.term for f in negated))
        parts.append("Findings explicitly described as absent or ruled out: " + ", ".join(items) + ".")

    if not present and not uncertain and not negated:
        impression_secs = [s.text for s in sections if s.name == "Impression"]
        if impression_secs:
            parts.append(
                "No specific chest abnormality keywords from the extractor vocabulary were matched; "
                f"see the original Impression section: \"{impression_secs[0][:300]}\"."
            )
        else:
            parts.append(
                "No specific chest abnormality keywords from the extractor vocabulary were matched in the extracted text."
            )

    if recommendations:
        parts.append(
            f"{len(recommendations)} follow-up or clinical correlation note(s) were explicitly identified in the report."
        )

    parts.append(
        "This plain-language summary is strictly derived from the extracted report sentences and does not replace the radiologist's full report."
    )
    return " ".join(parts)
