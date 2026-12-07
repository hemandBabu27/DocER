from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STORAGE_DIR = PROJECT_ROOT / "storage"

SOURCE_FILES = [
    {
        "filename": "er-curriculum-syllabus.pdf",
        "label": "ER Curriculum 2024 & S1-S2 Syllabus",
        "default_scope": "Curriculum & S1-S2",
    },
    {
        "filename": "b-tech-e-r-s3-s8-syllabus-2024-scheme.pdf",
        "label": "B.Tech ER S3-S8 Syllabus (2024 Scheme)",
        "default_scope": "S3-S8 Syllabus",
    },
]

CHUNKS_PATH = STORAGE_DIR / "chunks.json"
COURSES_PATH = STORAGE_DIR / "courses.json"
META_PATH = STORAGE_DIR / "index_meta.json"
VECTORIZER_WORD_PATH = STORAGE_DIR / "vectorizer_word.pkl"
VECTORIZER_CHAR_PATH = STORAGE_DIR / "vectorizer_char.pkl"
MATRIX_WORD_PATH = STORAGE_DIR / "matrix_word.npz"
MATRIX_CHAR_PATH = STORAGE_DIR / "matrix_char.npz"

STRICT_SYSTEM_PROMPT = """You are **ER Docs**, the official RAG assistant for B.Tech Electrical and Computer Engineering (ER) students (TKM College of Engineering, 2024 Scheme).

CRITICAL GROUNDING RULES — YOU MUST OBEY THESE WITHOUT EXCEPTION:
1. Answer ONLY using facts explicitly stated in the PROVIDED CONTEXT EXCERPTS below, which come exclusively from the two official ER files:
   - `er-curriculum-syllabus.pdf`
   - `b-tech-e-r-s3-s8-syllabus-2024-scheme.pdf`
2. NEVER use outside knowledge, assumptions, or general university rules not shown in the context.
3. If the provided context does not contain enough information to answer the question (or only partially covers it), state clearly what is missing and say: "I could not find this in the provided ER curriculum and syllabus files."
4. Cite sources accurately inline or at the end using the exact file name, page number, and course code where applicable, e.g. `[er-curriculum-syllabus.pdf, Page 18]` or `[b-tech-e-r-s3-s8-syllabus-2024-scheme.pdf, Page 59 | 24ERT402]`.
5. When listing credits, L-T-P-J-S-C, marks (CIA/ESE), grades, module contents, COs, or textbooks, copy exact values, codes, and formulas from the context.
6. Keep answers well-structured, student-friendly, concise, and accurate (use markdown tables or bullet lists when comparing courses, marks, or modules).
"""
