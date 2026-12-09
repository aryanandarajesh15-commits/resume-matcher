# AI Resume & Job Description Matcher

A Streamlit web app that reads a PDF resume, compares it with a job description, and reports a match percentage plus the skills the resume is missing.

**Stack:** Python, Streamlit, scikit-learn, pypdf, Docker, Git

## Features

- Extracts text from PDF resumes (or accepts pasted text)
- Scores resume vs. job description with TF-IDF vectors and cosine similarity
- Reports skill coverage, matched skills, missing skills and other missing keywords
- Downloadable plain-text report
- Runs entirely locally; no resume data leaves your machine

## How it works

1. `pypdf` extracts and cleans the text from the uploaded PDF.
2. `TfidfVectorizer` (unigrams + bigrams, English stop words, sublinear TF) turns the resume and job description into vectors.
3. Cosine similarity between the two vectors becomes the **overall match %**.
4. A curated skill dictionary (`skills.py`) finds the skills the job description asks for and checks which ones the resume mentions. Missing ones form the **missing-skill report**. Related skills count (a resume with MySQL satisfies SQL).
5. The highest-weighted job-description words absent from the resume are listed as extra keywords to consider.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501.

## Run with Docker

```bash
docker build -t resume-matcher .
docker run -p 8501:8501 resume-matcher
```

## Run the tests

```bash
pip install pytest
pytest
```

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit user interface |
| `matcher.py` | PDF extraction, TF-IDF similarity, skill analysis |
| `skills.py` | Skill dictionary and implied-skill rules |
| `test_matcher.py` | Unit tests |
| `Dockerfile` | Container image |

## Limitations

- The overall match % is raw cosine similarity, which is naturally low (a good match often lands between 10% and 30%). It is best used to compare resume versions against the same job description. The verdict follows skill coverage instead.
- Skill detection is dictionary-based, so skills not in `skills.py` are not reported. Add your own entries there.
- Scanned (image-only) PDFs have no text layer; the app asks for a text-based PDF or pasted text.

## Ideas for next steps

- Semantic matching with sentence embeddings
- Section-aware parsing (experience, education, projects)
- Support for DOCX resumes
