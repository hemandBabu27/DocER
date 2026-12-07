import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import (
    CHUNKS_PATH,
    COURSES_PATH,
    DATA_DIR,
    MATRIX_CHAR_PATH,
    MATRIX_WORD_PATH,
    META_PATH,
    SOURCE_FILES,
    STORAGE_DIR,
    VECTORIZER_CHAR_PATH,
    VECTORIZER_WORD_PATH,
)

CODE_RE = re.compile(r"\b(24[A-Z]{2,4}[0-9X]{3})\b")
CONCRETE_CODE_RE = re.compile(r"\b(24[A-Z]{2,4}[0-9]{3})\b")

ROMAN_TO_SEM = {
    "I": "S1",
    "1": "S1",
    "FIRST": "S1",
    "II": "S2",
    "2": "S2",
    "SECOND": "S2",
    "III": "S3",
    "3": "S3",
    "THIRD": "S3",
    "IV": "S4",
    "4": "S4",
    "FOURTH": "S4",
    "V": "S5",
    "5": "S5",
    "FIFTH": "S5",
    "VI": "S6",
    "6": "S6",
    "SIXTH": "S6",
    "VII": "S7",
    "7": "S7",
    "SEVENTH": "S7",
    "VIII": "S8",
    "8": "S8",
    "EIGHTH": "S8",
}

RUNNING_HEADER_PATTERNS = [
    re.compile(r"^B\.\s*Tech\s+Electrical\s*(&|and)\s*Computer\s+Engineering(?:\s*\|\s*2024)?$", re.I),
    re.compile(r"^TKM\s+College\s+[0o]f\s+Engineering.*$", re.I),
    re.compile(r"^\d{1,3}$"),
]

SECTION_SPLIT_RE = re.compile(
    r"(?=^(?:"
    r"MODULE\s*[-:]?\s*(?:I|II|III|IV|V|VI|1|2|3|4|5|6)\b|"
    r"SYLLABUS\b|"
    r"Course\s+Outcomes\b|"
    r"CO\s*-\s*PO\s+Mapping\b|"
    r"Mark\s+Distribution\b|"
    r"End\s+Semester\s+Examination\b|"
    r"Text\s*Books?\b|"
    r"Reference\s*Books?\b|"
    r"Lesson\s*Plan\b|"
    r"Lecture\s*Schedule\b|"
    r"CO\s+Assessment\s+Questions\b|"
    r"(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH)\s+SEMESTER\b|"
    r"SEMESTER\s+(?:I|II|III|IV|V|VI|VII|VIII)\b|"
    r"LIST\s+OF\s+(?:ELECTIVES|MINORS|HONOURS|OPEN\s+ELECTIVES)\b|"
    r"Professional\s+Elective\s+Course\b|"
    r"Open\s+Elective\b"
    r"))",
    re.IGNORECASE | re.MULTILINE,
)


def clean_cell(val: Optional[str]) -> str:
    if not val:
        return ""
    # Collapse single-letter vertical breaks often seen in rotated PDF headers
    text = re.sub(r"\s*\n\s*", " ", str(val)).strip()
    text = re.sub(r"\s{2,}", " ", text)
    return text


def table_to_markdown(rows: List[List[Optional[str]]]) -> str:
    cleaned_rows = []
    for row in rows:
        cells = [clean_cell(c) for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    lines = []
    for r in cleaned_rows:
        # Remove empty trailing columns while preserving alignment structure simply
        compact = [c for c in r if c != ""]
        if compact:
            lines.append("| " + " | ".join(compact) + " |")
    return "\n".join(lines)


def clean_page_text(raw_text: str) -> str:
    out_lines = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if any(pat.match(s) for pat in RUNNING_HEADER_PATTERNS):
            continue
        out_lines.append(s)
    text = "\n".join(out_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def infer_sem_from_code(code: str) -> Optional[str]:
    m = CONCRETE_CODE_RE.search(code)
    if not m:
        return None
    digits = re.search(r"([1-8])\d{2}$", m.group(1))
    if digits:
        return f"S{digits.group(1)}"
    return None


def detect_semester_banner(lines: List[str]) -> Optional[str]:
    top = "\n".join(lines[:6])
    m = re.search(
        r"\b(?:SEMESTER[-\s]+(VIII|VII|VI|IV|III|II|V|I|[1-8])\b|"
        r"(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH)\s+SEMESTER\b)",
        top,
        re.IGNORECASE,
    )
    if not m:
        return None
    token = (m.group(1) or m.group(2) or "").upper()
    return ROMAN_TO_SEM.get(token)


def detect_course_start(lines: List[str], full_text: str) -> Optional[Tuple[str, str]]:
    """Detect whether this page starts a new course syllabus block."""
    if not lines:
        return None
    head_block = "\n".join(lines[:12])
    top_1500 = full_text[:1800]
    has_syllabus_markers = (
        "Preamble:" in top_1500
        or "Course Outcomes:" in top_1500
        or bool(re.search(r"\bL\s+T\s+P\s+J\s+S\s+C\b", head_block))
    )
    if not has_syllabus_markers:
        return None

    # Exclude the curriculum numbering legend page ("Year of Regulation YY...")
    if "Year of Regulation" in head_block:
        return None

    codes = CONCRETE_CODE_RE.findall(head_block)
    if not codes:
        return None

    # Support dual codes like "24MCP110/ 24MCP210" or "24EEH409/ 24ERH409"
    first_code_idx = None
    for idx, ln in enumerate(lines[:10]):
        if CONCRETE_CODE_RE.search(ln):
            first_code_idx = idx
            break
    if first_code_idx is None:
        return None

    # Combine lines around the code up to "L T P" or "Year of" or "Preamble:"
    title_parts = []
    code_list = []
    for ln in lines[first_code_idx : min(len(lines), first_code_idx + 8)]:
        if re.search(r"^(?:Preamble:|Prerequisite:|Course Outcomes:|L\s+T\s+P\b|Year\s+[Oo]f\b)", ln, re.I):
            break
        # Strip inline "L T P J S C" or "Year of Introduction" trailing on the same line
        cleaned = re.split(r"\bL\s+T\s+P\b|\bYear\s+[Oo]f\s+Introduction\b|\bIntroduction\b\s+\d", ln, maxsplit=1)[0].strip()
        for c in CONCRETE_CODE_RE.findall(cleaned):
            if c not in code_list:
                code_list.append(c)
        cleaned_no_code = CONCRETE_CODE_RE.sub("", cleaned).strip(" /-:")
        if cleaned_no_code and not re.match(r"^[0-9\s]+$", cleaned_no_code):
            title_parts.append(cleaned_no_code)

    primary_code = " / ".join(code_list) if code_list else codes[0]
    title = re.sub(r"\s{2,}", " ", " ".join(title_parts)).strip(" -:/")
    title = re.sub(r"\bL\s+T\s+P(?:\s+J(?:\s+S(?:\s+C)?)?)?\b.*$", "", title, flags=re.I).strip(" -:/")
    if not title:
        title = "Course Syllabus"
    return primary_code, title


def detect_section_label(text: str, default_label: str) -> str:
    head = text[:260]
    checks = [
        (r"CO\s+Assessment\s+Questions", "CO Assessment Questions"),
        (r"Lesson\s*Plan|Lecture\s*Schedule", "Lesson Plan / Lecture Schedule"),
        (r"Text\s*Books?|Reference\s*Books?", "Textbooks & References"),
        (r"MODULE\s*[-:]?\s*(?:I|II|III|IV|V|VI|1|2|3|4|5|6)\b|SYLLABUS\b", "Syllabus Modules"),
        (r"Mark\s+Distribution|End\s+Semester\s+Examination", "Marks & ESE Pattern"),
        (r"Course\s+Outcomes|Preamble:|Prerequisite:", "Course Overview & COs"),
        (r"LIST\s+OF\s+(?:ELECTIVES|MINORS|HONOURS)|Professional\s+Elective", "Electives / Minors / Honours"),
        (r"(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH)\s+SEMESTER|SEMESTER\s+(?:I|II|III|IV|V|VI|VII|VIII)", "Semester Curriculum Table"),
        (r"GRADING|CGPA|SGPA|ATTENDANCE|ACTIVITY\s+POINT|ASSESSMENT|CREDIT", "Academic Regulations"),
    ]
    for pat, label in checks:
        if re.search(pat, head, re.I):
            return label
    return default_label


def split_into_chunks(text: str, max_chars: int = 1250, overlap: int = 180) -> List[str]:
    """Split text cleanly along section boundaries, then paragraphs/lines with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    raw_sections = [s.strip() for s in SECTION_SPLIT_RE.split(text) if s and s.strip()]
    if not raw_sections:
        raw_sections = [text]

    pieces: List[str] = []
    for sec in raw_sections:
        if len(sec) <= max_chars:
            pieces.append(sec)
            continue
        # Sub-split by lines
        lines = sec.splitlines()
        cur = ""
        for ln in lines:
            if len(cur) + len(ln) + 1 <= max_chars:
                cur = f"{cur}\n{ln}".strip() if cur else ln
            else:
                if cur:
                    pieces.append(cur)
                if len(ln) > max_chars:
                    # Hard wrap very long lines with overlap
                    start = 0
                    while start < len(ln):
                        end = min(len(ln), start + max_chars)
                        pieces.append(ln[start:end])
                        if end >= len(ln):
                            break
                        start = max(0, end - overlap)
                    cur = ""
                else:
                    # Add slight line overlap from previous chunk tail
                    tail = cur[-overlap:] if cur and overlap > 0 else ""
                    if tail and "\n" in tail:
                        tail = tail.split("\n", 1)[-1]
                    cur = f"{tail}\n{ln}".strip() if tail else ln
        if cur:
            pieces.append(cur)

    # Merge tiny pieces (both leading and trailing headers) into adjacent chunks
    merged: List[str] = []
    for p in pieces:
        if merged and (len(merged[-1]) < 150 or len(p) < 280) and len(merged[-1]) + len(p) + 2 <= max_chars + 200:
            merged[-1] = f"{merged[-1]}\n\n{p}"
        else:
            merged.append(p)
    return merged


def extract_all_pages() -> Tuple[List[dict], List[dict]]:
    all_chunks: List[dict] = []
    courses_map: Dict[str, dict] = {}
    chunk_counter = 0

    for src in SOURCE_FILES:
        pdf_path = DATA_DIR / src["filename"]
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing required source file: {pdf_path}")

        doc = pymupdf.open(str(pdf_path))
        current_semester = "General / Regulations" if src["filename"] == "er-curriculum-syllabus.pdf" else "S3"
        current_track = "Curriculum & Core"
        current_course_code = ""
        current_course_title = ""
        in_curriculum_tables = False

        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            page = doc[page_idx]
            raw_text = page.get_text("text") or ""
            cleaned_text = clean_page_text(raw_text)
            lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]

            if not lines:
                continue

            top_3 = " ".join(lines[:3]).upper()

            # Track section / divider resets
            if "CURRICULUM" in top_3 and "ELECTRICAL & COMPUTER" in top_3 and page_num <= 20:
                in_curriculum_tables = True
                current_course_code = ""
                current_course_title = ""
                current_semester = "Curriculum Overview"

            if "SEMESTER-I SYLLABUS" in top_3 or "SEMESTER I SYLLABUS" in top_3:
                in_curriculum_tables = False
                current_semester = "S1"
                current_course_code = ""
                current_course_title = ""

            if re.match(r"^(MINORS?|HONOURS?)\b", lines[0], re.I) and len(lines) <= 5:
                current_track = "Minor" if "MINOR" in lines[0].upper() else "Honours"
                current_course_code = ""
                current_course_title = ""
                continue

            sem_hit = detect_semester_banner(lines)
            if (
                sem_hit
                and not (src["filename"] == "er-curriculum-syllabus.pdf" and page_num < 18)
                and (len(lines) <= 45 or "SL" in top_3 or "CODE" in top_3 or "SYLLABUS" in top_3)
            ):
                current_semester = sem_hit
                if not detect_course_start(lines, cleaned_text):
                    # New semester curriculum summary page -> reset course tracking
                    current_course_code = ""
                    current_course_title = ""
                    if "MINORS" in cleaned_text.upper() or "HONOURS" in cleaned_text.upper():
                        current_track = "Semester Curriculum Summary"
                    else:
                        current_track = "Core / Curriculum"

            course_hit = detect_course_start(lines, cleaned_text)
            if course_hit:
                in_curriculum_tables = False
                current_course_code, current_course_title = course_hit
                inferred_sem = infer_sem_from_code(current_course_code)
                if inferred_sem and current_semester in ("General / Regulations", "Curriculum Overview"):
                    current_semester = inferred_sem
                elif inferred_sem and not ("24MCP110" in current_course_code or "24MCT110" in current_course_code):
                    current_semester = inferred_sem

                if re.search(r"24[A-Z]{2}M\d{3}", current_course_code):
                    current_track = "Minor"
                elif re.search(r"24[A-Z]{2}H\d{3}", current_course_code):
                    current_track = "Honours"
                elif re.search(r"24[A-Z]{2}E\d{3}", current_course_code):
                    current_track = "Professional Elective (PEC)"
                elif re.search(r"24[A-Z]{2}O\d{3}", current_course_code):
                    current_track = "Open Elective (OEC)"
                elif re.search(r"24[A-Z]{2}I\d{3}", current_course_code):
                    current_track = "Industry Elective (IEC)"
                else:
                    current_track = "Core / Curriculum"

                if current_course_code not in courses_map:
                    # Extract L T P J S C if nearby
                    ltp_match = re.search(
                        r"L\s+T\s+P\s+J\s+S\s+C[^\n]*\n\s*(?:2024\s*\n\s*)?([0-9]+\s+[0-9]+\s+[0-9]+\s+[0-9]+\s+[0-9]+\s+[0-9\*]+)",
                        cleaned_text[:800],
                    )
                    if not ltp_match:
                        ltp_match = re.search(
                            r"\b([0-4]\s+[0-3]\s+[0-4]\s+[0-3]\s+[0-9]\s+[0-9\*]+)\b",
                            cleaned_text[:800],
                        )
                    ltp_val = re.sub(r"\s+", " ", ltp_match.group(1)).strip() if ltp_match else ""
                    courses_map[current_course_code] = {
                        "course_code": current_course_code,
                        "course_title": current_course_title,
                        "semester": current_semester,
                        "track": current_track,
                        "ltpjsc": ltp_val,
                        "source_file": src["filename"],
                        "page_start": page_num,
                        "page_end": page_num,
                    }
            elif current_course_code and current_course_code in courses_map:
                courses_map[current_course_code]["page_end"] = page_num

            # Build normalized page text: for curriculum/summary/rules pages (without active course syllabus or first page of course),
            # also append clean markdown tables from find_tables() so column headers & numbers stay unambiguous.
            page_content = cleaned_text
            is_summary_or_table_page = (
                in_curriculum_tables
                or (sem_hit is not None and not course_hit)
                or bool(re.search(r"LIST OF ELECTIVES|LIST OF MINORS|GRADE POINT|CREDITS FOR|ACTIVITY POINTS", cleaned_text, re.I))
            )
            if is_summary_or_table_page:
                try:
                    tabs = page.find_tables()
                    md_tables = []
                    for t in tabs.tables:
                        rows = t.extract()
                        # Only convert useful non-trivial tables (curriculum / marks / grading / lists)
                        if rows and len(rows) >= 2 and len(rows[0]) >= 3:
                            md = table_to_markdown(rows)
                            if md and len(md) > 30:
                                md_tables.append(md)
                    if md_tables:
                        page_content = f"{cleaned_text}\n\n[Structured Table Data]\n" + "\n\n".join(md_tables)
                except Exception:
                    pass

            default_sec = (
                "Course Syllabus"
                if current_course_code
                else ("Curriculum Summary" if is_summary_or_table_page else "Academic Regulations")
            )

            sub_chunks = split_into_chunks(page_content, max_chars=1250, overlap=180)
            for idx_in_page, body in enumerate(sub_chunks):
                section_label = detect_section_label(body, default_sec)
                all_codes_in_chunk = sorted(set(CODE_RE.findall(body)))
                chunk_counter += 1
                banner_parts = [
                    f"Source: {src['filename']}",
                    f"Page: {page_num}",
                    f"Semester: {current_semester}",
                    f"Section: {section_label}",
                ]
                if current_course_code:
                    banner_parts.append(f"Course: {current_course_code} - {current_course_title}")
                banner = " | ".join(banner_parts)

                all_chunks.append(
                    {
                        "id": f"chunk_{chunk_counter:05d}",
                        "source_file": src["filename"],
                        "source_label": src["label"],
                        "page": page_num,
                        "chunk_in_page": idx_in_page + 1,
                        "semester": current_semester,
                        "track": current_track,
                        "course_code": current_course_code,
                        "course_title": current_course_title,
                        "section": section_label,
                        "mentioned_codes": all_codes_in_chunk,
                        "text": body,
                        "search_text": f"[{banner}]\n{body}",
                    }
                )

    courses_list = sorted(
        courses_map.values(),
        key=lambda c: (c["semester"], c["course_code"]),
    )
    return all_chunks, courses_list


def build_index() -> dict:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    chunks, courses = extract_all_pages()

    texts = [c["search_text"] for c in chunks]

    vectorizer_word = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_df=0.85,
        min_df=1,
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-\+\*\/]{0,}\b",
    )
    matrix_word = vectorizer_word.fit_transform(texts)

    vectorizer_char = TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        max_df=0.90,
        min_df=2,
    )
    matrix_char = vectorizer_char.fit_transform(texts)

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    with open(COURSES_PATH, "w", encoding="utf-8") as f:
        json.dump(courses, f, ensure_ascii=False, indent=2)

    with open(VECTORIZER_WORD_PATH, "wb") as f:
        pickle.dump(vectorizer_word, f)
    with open(VECTORIZER_CHAR_PATH, "wb") as f:
        pickle.dump(vectorizer_char, f)
    sparse.save_npz(MATRIX_WORD_PATH, matrix_word)
    sparse.save_npz(MATRIX_CHAR_PATH, matrix_char)

    sem_counts = Counter(c["semester"] for c in chunks)
    file_counts = Counter(c["source_file"] for c in chunks)
    meta = {
        "total_chunks": len(chunks),
        "total_courses": len(courses),
        "chunks_per_file": dict(file_counts),
        "chunks_per_semester": dict(sem_counts),
        "source_files": [s["filename"] for s in SOURCE_FILES],
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


if __name__ == "__main__":
    summary = build_index()
    print(json.dumps(summary, indent=2))
