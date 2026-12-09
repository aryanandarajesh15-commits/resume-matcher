"""Core logic: PDF text extraction, TF-IDF similarity and skill-gap analysis.

Kept free of any Streamlit imports so it can be tested and reused on its own.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import BinaryIO

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skills import IMPLIES, SKILLS

# Keeps tokens like "c++", "c#" and "node.js" intact instead of splitting them.
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.]*[a-zA-Z0-9+#]|\b[a-zA-Z]\b"

# The verdict is driven by skill coverage when the job description names known
# skills. Raw TF-IDF cosine similarity between a resume and a job description is
# naturally low (a good match often scores 10-30%), so it is only the fallback.
SKILL_STRONG, SKILL_MODERATE = 70.0, 40.0
TEXT_STRONG, TEXT_MODERATE = 30.0, 15.0

# Common job-post filler that would otherwise crowd the keyword suggestions.
BOILERPLATE = {
    "ability", "able", "build", "building", "candidate", "candidates", "company",
    "developer", "engineer", "experience", "familiarity", "good", "hiring",
    "intern", "internship", "job", "knowledge", "looking", "need", "needed",
    "plus", "preferred", "problem", "required", "requirements", "responsibilities",
    "role", "senior", "skills", "solving", "strong", "team", "teams", "using",
    "work", "working", "year", "years",
}


class PDFExtractionError(ValueError):
    """Raised when text cannot be extracted from an uploaded PDF."""


@dataclass(frozen=True)
class MatchResult:
    match_percent: float
    skill_coverage_percent: float | None
    required_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    extra_skills: list[str]
    missing_keywords: list[str]


def normalize_text(text: str) -> str:
    """Collapse whitespace and replace odd PDF whitespace characters."""
    text = text.replace(" ", " ").replace("​", "")
    return re.sub(r"\s+", " ", text).strip()


def extract_text_from_pdf(file: BinaryIO) -> str:
    """Extract and normalize text from a PDF file-like object."""
    try:
        reader = PdfReader(file)
        if reader.is_encrypted:
            # Many "encrypted" resumes only use an empty user password.
            if not reader.decrypt(""):
                raise PDFExtractionError("This PDF is password-protected.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PDFExtractionError:
        raise
    except Exception as exc:  # pypdf raises many types for malformed files
        raise PDFExtractionError(
            "Could not read this file as a PDF. Please upload a valid PDF resume."
        ) from exc

    text = normalize_text(" ".join(pages))
    if not text:
        raise PDFExtractionError(
            "No text found in this PDF. It may be a scanned image; "
            "export it as a text-based PDF or paste the text instead."
        )
    return text


def _compile_skill_patterns() -> dict[str, re.Pattern[str]]:
    patterns: dict[str, re.Pattern[str]] = {}
    for skill, aliases in SKILLS.items():
        alternation = "|".join(
            re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)
        )
        patterns[skill] = re.compile(
            rf"(?<![A-Za-z0-9+#.])(?:{alternation})(?![A-Za-z0-9+#])",
            re.IGNORECASE,
        )
    return patterns


_SKILL_PATTERNS = _compile_skill_patterns()


def count_skills(text: str) -> Counter[str]:
    """Return how many times each known skill is mentioned in the text."""
    counts: Counter[str] = Counter()
    for skill, pattern in _SKILL_PATTERNS.items():
        found = len(pattern.findall(text))
        if found:
            counts[skill] = found
    return counts


def _ranked(counts: Counter[str], skills: set[str]) -> list[str]:
    """Order skills by how often the job description mentions them."""
    return sorted(skills, key=lambda s: (-counts[s], s.lower()))


def _missing_keywords(
    terms: list[str],
    resume_weights,
    jd_weights,
    ignore: set[str],
    top_n: int,
) -> list[str]:
    candidates = []
    for term, r_weight, j_weight in zip(terms, resume_weights, jd_weights):
        if j_weight <= 0 or r_weight > 0:
            continue
        if " " in term or len(term) < 3 or term.isdigit():
            continue
        if term in ignore or term in BOILERPLATE:
            continue
        candidates.append((j_weight, term))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [term for _, term in candidates[:top_n]]


def analyze(resume_text: str, jd_text: str, top_keywords: int = 10) -> MatchResult:
    """Compare a resume with a job description.

    The headline score is the cosine similarity between the TF-IDF vectors of the
    two documents (unigrams and bigrams). The skill report is a separate,
    dictionary-based check of which skills the job description asks for and
    whether the resume mentions them.
    """
    resume_text = normalize_text(resume_text)
    jd_text = normalize_text(jd_text)
    if not resume_text:
        raise ValueError("The resume is empty.")
    if not jd_text:
        raise ValueError("The job description is empty.")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=TOKEN_PATTERN,
    )
    try:
        matrix = vectorizer.fit_transform([resume_text, jd_text])
    except ValueError as exc:  # sklearn: "empty vocabulary"
        raise ValueError(
            "Not enough meaningful text to compare. Add more detail and try again."
        ) from exc

    similarity = float(cosine_similarity(matrix[0], matrix[1])[0, 0])
    match_percent = round(similarity * 100, 1)

    jd_counts = count_skills(jd_text)
    resume_skills = set(count_skills(resume_text))
    required = set(jd_counts)

    # A skill the resume implies (MySQL -> SQL) counts as covered.
    covered = set(resume_skills)
    for skill in resume_skills:
        covered.update(IMPLIES.get(skill, []))

    matched = required & covered
    missing = required - covered
    extra = resume_skills - required

    coverage = round(len(matched) / len(required) * 100, 1) if required else None

    # Don't repeat words already reported as skills, including the individual
    # words of multi-word skills such as "spring boot" or "rest apis".
    skill_words: set[str] = set()
    for skill in required:
        for name in [skill, *SKILLS[skill]]:
            lowered = name.lower()
            skill_words.add(lowered)
            skill_words.update(lowered.split())
    dense = matrix.toarray()
    keywords = _missing_keywords(
        list(vectorizer.get_feature_names_out()),
        dense[0],
        dense[1],
        skill_words,
        top_keywords,
    )

    return MatchResult(
        match_percent=match_percent,
        skill_coverage_percent=coverage,
        required_skills=_ranked(jd_counts, required),
        matched_skills=_ranked(jd_counts, matched),
        missing_skills=_ranked(jd_counts, missing),
        extra_skills=sorted(extra, key=str.lower),
        missing_keywords=keywords,
    )


def verdict(result: MatchResult) -> tuple[str, str]:
    """Return (level, message). Level is a Streamlit status: success/info/warning."""
    if result.skill_coverage_percent is not None:
        score = result.skill_coverage_percent
        strong, moderate = SKILL_STRONG, SKILL_MODERATE
    else:
        score = result.match_percent
        strong, moderate = TEXT_STRONG, TEXT_MODERATE

    if score >= strong:
        return "success", "Strong alignment: your resume already covers most of what this job asks for."
    if score >= moderate:
        return "info", "Moderate alignment: add the missing skills below where they are true."
    return "warning", "Low alignment: tailor your resume to this role before applying."


def format_report(result: MatchResult) -> str:
    """Plain-text version of the analysis, used for the download button."""
    coverage = (
        f"{result.skill_coverage_percent}%"
        if result.skill_coverage_percent is not None
        else "n/a (no known skills found in the job description)"
    )
    lines = [
        "RESUME & JOB DESCRIPTION MATCH REPORT",
        "=" * 40,
        f"Overall match (TF-IDF cosine similarity): {result.match_percent}%",
        f"Skill coverage: {coverage}",
        "",
        "Matched skills: " + (", ".join(result.matched_skills) or "none"),
        "Missing skills: " + (", ".join(result.missing_skills) or "none"),
        "Other missing keywords: " + (", ".join(result.missing_keywords) or "none"),
        "Extra skills on your resume: " + (", ".join(result.extra_skills) or "none"),
    ]
    return "\n".join(lines) + "\n"
