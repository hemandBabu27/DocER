# ⚡ ER Docs — RAG Chatbot for B.Tech ER Students

**ER Docs** is a closed-book Retrieval-Augmented Generation (RAG) Streamlit chatbot built strictly from the two official **TKM College of Engineering — B.Tech Electrical and Computer Engineering (2024 Scheme)** documents:

1. `data/er-curriculum-syllabus.pdf` (2024 Curriculum, Academic Regulations, S1–S8 Scheme Summary, Electives, Minors, Honours & S1–S2 Syllabi — 113 pages)
2. `data/b-tech-e-r-s3-s8-syllabus-2024-scheme.pdf` (Semester III–VIII Detailed Syllabi, CIA/ESE Patterns, Lesson Plans, Labs, Minors & Honours — 418 pages)

## Features
- **Strictly Grounded Closed-Book RAG:** Answers only from the two indexed ER PDFs with exact `[filename, Page X]` and course code citations, refusing out-of-scope questions.
- **Course- & Structure-Aware Indexing:** Propagates semester, track (Core / PEC / OEC / IEC / Minor / Honours), course code, title, and section labels (`Course Overview & COs`, `Marks & ESE Pattern`, `Syllabus Modules`, `Textbooks & References`, `Lesson Plan / Lecture Schedule`, `Academic Regulations`, `Semester Curriculum Table`).
- **Hybrid Retrieval:** Combines word n-gram TF-IDF, character n-gram TF-IDF (robust to typos), query abbreviation expansion (`DBMS`, `OS`, `COA`, `DSA`, `CIA`, `ESE`, etc.), and metadata boosting for course codes, course titles, semesters, and sections.
- **Zero-API Default + Optional LLM Modes:** Works immediately in **Offline Grounded** mode without any API key, and optionally supports **Gemini (`google-genai`)** or **Local Ollama** synthesis.

## Quick Start

```powershell
cd c:\Users\HP\OneDrive\Desktop\er-docs
pip install -r requirements.txt
python -m src.ingest
streamlit run app.py
```

## Running Verification Tests

```powershell
cd c:\Users\HP\OneDrive\Desktop\er-docs
python -m unittest discover -s tests -v
```
