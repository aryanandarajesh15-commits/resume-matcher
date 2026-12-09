from io import BytesIO

import pytest
from pypdf import PdfWriter

from matcher import (
    PDFExtractionError,
    analyze,
    count_skills,
    extract_text_from_pdf,
    format_report,
    verdict,
)

RESUME = (
    "BCA student. Skills: Python, Java, MySQL, Git, GitHub, HTML, CSS, JavaScript, "
    "machine learning, data structures and algorithms. Built a tourism website."
)
JD = (
    "Python developer intern. Requires Python, scikit-learn, SQL, Docker, Git "
    "and REST APIs. Knowledge of machine learning is a plus."
)


def make_pdf(text: str) -> bytes:
    """Build a tiny one-page PDF containing the given (simple) text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


# --- similarity -----------------------------------------------------------


def test_identical_text_scores_100():
    assert analyze(JD, JD).match_percent == pytest.approx(100.0, abs=0.1)


def test_unrelated_text_scores_near_zero():
    unrelated = "Gardening, pottery and landscape painting in the countryside."
    assert analyze(unrelated, JD).match_percent < 5


def test_tailored_resume_scores_higher_than_generic_one():
    tailored = RESUME + " Docker, scikit-learn, SQL and REST APIs projects."
    assert analyze(tailored, JD).match_percent > analyze(RESUME, JD).match_percent


# --- skills ---------------------------------------------------------------


def test_special_character_skills_are_detected():
    found = set(count_skills("Experience with C++, C#, Node.js and CI/CD pipelines."))
    assert {"C++", "C#", "Node.js", "CI/CD"} <= found


def test_java_is_not_detected_inside_javascript():
    assert "Java" not in count_skills("I write JavaScript every day.")
    assert "JavaScript" in count_skills("I write JavaScript every day.")


def test_skill_at_end_of_sentence_is_detected():
    assert "Docker" in count_skills("We deploy with Docker.")


def test_matched_and_missing_skills():
    result = analyze(RESUME, JD)
    assert "Python" in result.matched_skills
    assert "Machine Learning" in result.matched_skills
    assert {"scikit-learn", "Docker", "REST APIs"} <= set(result.missing_skills)


def test_implied_skill_counts_as_covered():
    # The resume lists MySQL, which satisfies the job's SQL requirement.
    assert "SQL" in analyze(RESUME, JD).matched_skills


def test_skill_coverage_percentage():
    result = analyze("Python and Git", "Requires Python, Git, Docker and Linux")
    assert result.skill_coverage_percent == 50.0


def test_no_known_skills_in_job_description():
    result = analyze(RESUME, "Seeking a friendly and punctual receptionist.")
    assert result.required_skills == []
    assert result.skill_coverage_percent is None


def test_missing_keywords_do_not_repeat_missing_skills():
    result = analyze(RESUME, JD)
    assert "docker" not in result.missing_keywords
    assert "apis" not in result.missing_keywords


# --- validation and reporting ---------------------------------------------


@pytest.mark.parametrize("resume, jd", [("", JD), ("   ", JD), (RESUME, ""), (RESUME, "  \n ")])
def test_empty_input_raises(resume, jd):
    with pytest.raises(ValueError):
        analyze(resume, jd)


def test_text_with_no_words_raises():
    with pytest.raises(ValueError):
        analyze("1234 5678", "9999 0000")


def test_verdict_follows_skill_coverage():
    assert verdict(analyze("Python and Git", "Requires Python and Git"))[0] == "success"
    assert verdict(analyze("Python", "Requires Docker, Linux and Kubernetes"))[0] == "warning"


def test_report_contains_scores_and_skills():
    report = format_report(analyze(RESUME, JD))
    assert "Overall match" in report
    assert "Docker" in report


# --- PDF extraction -------------------------------------------------------


def test_extract_text_from_pdf():
    text = extract_text_from_pdf(BytesIO(make_pdf("Python and Docker developer")))
    assert "Python and Docker developer" in text


def test_pdf_without_text_raises():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = BytesIO()
    writer.write(buffer)
    buffer.seek(0)
    with pytest.raises(PDFExtractionError, match="No text found"):
        extract_text_from_pdf(buffer)


def test_non_pdf_file_raises():
    with pytest.raises(PDFExtractionError):
        extract_text_from_pdf(BytesIO(b"this is not a pdf"))
