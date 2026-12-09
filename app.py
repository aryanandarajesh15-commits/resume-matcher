"""Streamlit front end for the AI Resume & Job Description Matcher."""

import streamlit as st

from matcher import (
    PDFExtractionError,
    analyze,
    extract_text_from_pdf,
    format_report,
    verdict,
)

st.set_page_config(page_title="AI Resume & JD Matcher", page_icon="📄", layout="wide")

st.title("AI Resume & Job Description Matcher")
st.caption(
    "Upload your resume, paste a job description, and see how well they align. "
    "Scoring uses TF-IDF vectors and cosine similarity; everything runs locally."
)

left, right = st.columns(2)

with left:
    st.subheader("1. Your resume")
    mode = st.radio("Input method", ["Upload PDF", "Paste text"], horizontal=True)
    uploaded = None
    pasted = ""
    if mode == "Upload PDF":
        uploaded = st.file_uploader("Resume (PDF)", type=["pdf"])
    else:
        pasted = st.text_area("Resume text", height=260)

with right:
    st.subheader("2. Job description")
    jd_text = st.text_area(
        "Paste the full job description", height=320, label_visibility="collapsed"
    )

if st.button("Analyze match", type="primary"):
    try:
        if mode == "Upload PDF":
            if uploaded is None:
                raise ValueError("Please upload a PDF resume.")
            resume_text = extract_text_from_pdf(uploaded)
        else:
            resume_text = pasted
        with st.spinner("Analyzing..."):
            st.session_state["result"] = analyze(resume_text, jd_text)
            st.session_state["resume_text"] = resume_text
    except (PDFExtractionError, ValueError) as err:
        st.session_state.pop("result", None)
        st.error(str(err))

result = st.session_state.get("result")
if result:
    st.divider()
    st.subheader("Results")

    c1, c2, c3 = st.columns(3)
    c1.metric("Overall match", f"{result.match_percent}%")
    coverage = result.skill_coverage_percent
    c2.metric("Skill coverage", f"{coverage}%" if coverage is not None else "n/a")
    c3.metric("Skills matched", f"{len(result.matched_skills)} / {len(result.required_skills)}")
    st.progress(min(max(result.match_percent, 0.0), 100.0) / 100)

    level, message = verdict(result)
    getattr(st, level)(message)
    st.caption(
        "Overall match is the cosine similarity of the TF-IDF vectors, which is "
        "naturally lower than an intuitive score; use it to compare resume versions "
        "against the same job description. The verdict above follows skill coverage."
    )

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### Matched skills")
        if result.matched_skills:
            st.markdown(" ".join(f"`{s}`" for s in result.matched_skills))
        else:
            st.write("None of the skills in this job description were found on your resume.")
    with m2:
        st.markdown("#### Missing skills")
        if result.missing_skills:
            st.markdown(" ".join(f"`{s}`" for s in result.missing_skills))
            st.caption("Add these only where you genuinely have the experience.")
        elif result.required_skills:
            st.write("Nothing missing. Your resume covers every skill listed.")
        else:
            st.write("No known skills were detected in this job description.")

    if result.missing_keywords:
        st.markdown("#### Other keywords from the job description not on your resume")
        st.markdown(" ".join(f"`{k}`" for k in result.missing_keywords))

    if result.extra_skills:
        with st.expander("Skills on your resume that this job does not ask for"):
            st.markdown(" ".join(f"`{s}`" for s in result.extra_skills))

    with st.expander("Extracted resume text"):
        st.text(st.session_state.get("resume_text", ""))

    st.download_button(
        "Download report (.txt)",
        data=format_report(result),
        file_name="match_report.txt",
        mime="text/plain",
    )
