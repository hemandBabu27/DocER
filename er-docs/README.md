# ⚡ ER Docs — TKMCE Electrical & Computer Engineering

A closed-book syllabus assistant for the TKMCE B.Tech Electrical and Computer Engineering 2024 Scheme. The only knowledge source is the repository-root `syllabus.md`.

## Run locally

From the repository root:

```bash
cd er-docs
pip install -r requirements.txt
python -m src.ingest
streamlit run app.py
```

The app also rebuilds its local search index automatically when `syllabus.md` changes.

## How answers are grounded

- Hybrid word/character TF-IDF retrieval supports natural-language queries and common typos.
- Course codes, course titles, semester labels, modules, credits, assessment, and regulations are indexed from the Markdown source.
- Offline answers quote or summarize retrieved source passages and cite `syllabus.md` page markers.
- If the source does not support an answer, DocER says it could not find the information.
- No external PDF files or API key are required for normal offline use.

## Deploy with Streamlit Community Cloud

- Repository: `hemandBabu27/DocER`
- Main file path: `er-docs/app.py`
- Requirements file: `er-docs/requirements.txt`

The app expects `syllabus.md` at the repository root, as committed in this repository.
