from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent
SOURCE_PATH = REPO_ROOT / "syllabus.md"
SOURCE_FILES = [
    {
        "filename": "syllabus.md",
        "label": "TKMCE B.Tech Electrical and Computer Engineering — 2024 Scheme",
        "default_scope": "Curriculum and S1-S8 syllabus",
    }
]

STORAGE_DIR = PROJECT_ROOT / "storage"
CHUNKS_PATH = STORAGE_DIR / "chunks.json"
COURSES_PATH = STORAGE_DIR / "courses.json"
META_PATH = STORAGE_DIR / "index_meta.json"
VECTORIZER_WORD_PATH = STORAGE_DIR / "vectorizer_word.pkl"
VECTORIZER_CHAR_PATH = STORAGE_DIR / "vectorizer_char.pkl"
MATRIX_WORD_PATH = STORAGE_DIR / "matrix_word.npz"
MATRIX_CHAR_PATH = STORAGE_DIR / "matrix_char.npz"

STRICT_SYSTEM_PROMPT = """You are ER Docs, a closed-book syllabus assistant for TKM College of Engineering, B.Tech Electrical and Computer Engineering, 2024 Scheme.

GROUNDING RULES:
1. Answer only with facts explicitly present in the supplied excerpts from syllabus.md.
2. Do not use outside knowledge, assumptions, or remembered facts.
3. If the excerpts do not support an answer, say: "I could not find this in syllabus.md."
4. Cite the source as [syllabus.md, Page N]. Use only page numbers supplied with the excerpts.
5. Preserve exact course codes, credit values, L-T-P-J-S-C patterns, marks, formulas, module names, and textbook details.
6. Be concise, clear, and student-friendly. Use tables for course or marks comparisons.
"""
