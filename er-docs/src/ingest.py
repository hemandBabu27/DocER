import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import (
    CHUNKS_PATH,
    COURSES_PATH,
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
    """Index the uploaded syllabus.md while preserving its printed page markers."""
    from .config import SOURCE_PATH

    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"Missing syllabus source: {SOURCE_PATH}. Place syllabus.md at the repository root."
        )

    raw = SOURCE_PATH.read_text(encoding="utf-8")
    lines = raw.splitlines()
    pages: List[Tuple[int, str]] = []
    current_page = 1
    buffer: List[str] = []

    # The merged Markdown retains printed page numbers as standalone lines.
    # A marker starts the next page; repeated page numbers are valid because
    # multiple official syllabus sections were merged into this one file.
    for line in lines:
        marker = re.fullmatch(r"\s*(\d{1,3})\s*", line)
        if marker and buffer and any(x.strip() for x in buffer):
            pages.append((current_page, "\n".join(buffer).strip()))
            current_page = int(marker.group(1))
            buffer = []
        else:
            buffer.append(line)
    if buffer and any(x.strip() for x in buffer):
        pages.append((current_page, "\n".join(buffer).strip()))

    all_chunks: List[dict] = []
    courses_map: Dict[str, dict] = {}
    chunk_counter = 0
    current_semester = "General / Curriculum"
    current_course_code = ""
    current_course_title = ""

    semester_names = {
        "FIRST": "S1", "SECOND": "S2", "THIRD": "S3", "FOURTH": "S4",
        "FIFTH": "S5", "SIXTH": "S6", "SEVENTH": "S7", "EIGHTH": "S8",
        "I": "S1", "II": "S2", "III": "S3", "IV": "S4",
        "V": "S5", "VI": "S6", "VII": "S7", "VIII": "S8",
    }

    for page_num, page_text in pages:
        cleaned = re.sub(r"\n{3,}", "\n\n", page_text).strip()
        if not cleaned:
            continue
        # Some merged sections omit printed page separators. Avoid false page citations.
        page_ref = page_num if len(cleaned) <= 6000 else None

        sem_match = re.search(
            r"\b(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH)\s+SEMESTER\b"
            r"|\bSEMESTER\s*[- ]\s*(VIII|VII|VI|IV|III|II|V|I|[1-8])\b",
            cleaned[:1800], re.I
        )
        if sem_match:
            token = (sem_match.group(1) or sem_match.group(2)).upper()
            current_semester = semester_names.get(token, f"S{token}" if token.isdigit() else current_semester)

        # Extract detailed course sections. These headers occur as Markdown
        # table rows such as |**24ERT402**|**SIGNALS AND SYSTEMS**|.
        for match in re.finditer(
            r"\|\s*\*\*(24[A-Z]{2,4}\d{3})\*\*\s*\|\s*\*\*([^*\n]+)\*\*",
            cleaned, re.I
        ):
            code = match.group(1).upper()
            title = re.sub(r"\s+", " ", match.group(2)).strip(" *")
            inferred = infer_sem_from_code(code)
            sem = inferred or current_semester
            track = (
                "Minor" if re.search(r"24[A-Z]{2}M\d{3}", code) else
                "Honours" if re.search(r"24[A-Z]{2}H\d{3}", code) else
                "Professional Elective" if re.search(r"24[A-Z]{2}E\d{3}", code) else
                "Open Elective" if re.search(r"24[A-Z]{2}O\d{3}", code) else
                "Core"
            )
            after = cleaned[match.end():match.end()+500]
            ltp = re.search(r"\b([0-4])\s+([0-3])\s+([0-6])\s+([0-4])\s+([0-9]{1,2})\s+([0-9]{1,2}\*?)\b", after)
            ltpjsc = " ".join(ltp.groups()) if ltp else ""
            if code not in courses_map:
                courses_map[code] = {
                    "course_code": code,
                    "course_title": title,
                    "semester": sem,
                    "track": track,
                    "ltpjsc": ltpjsc,
                    "source_file": "syllabus.md",
                    "page_start": page_ref,
                    "page_end": page_ref,
                }

        # Course codes in curriculum tables are also useful for lookup even
        # when the detailed syllabus section is not present in this page.
        for row in re.finditer(
            r"\|\s*\d+\s*\|[^|\n]*\|\s*(24[A-Z]{2,4}\d{3})\s*\|\s*([^|\n]+)\|\s*([^|\n]+)",
            cleaned, re.I
        ):
            code = row.group(1).upper()
            category = re.sub(r"<[^>]+>", " ", row.group(2))
            category = re.sub(r"\s+", " ", category).strip(" *")
            title = re.sub(r"<[^>]+>", " ", row.group(3))
            title = re.sub(r"\s+", " ", title).strip(" *")
            if code not in courses_map and title:
                sem = infer_sem_from_code(code) or current_semester
                courses_map[code] = {
                    "course_code": code,
                    "course_title": title,
                    "semester": sem,
                    "track": category or "Curriculum",
                    "ltpjsc": "",
                    "source_file": "syllabus.md",
                    "page_start": page_num,
                    "page_end": page_num,
                }

        # Break page content into overlapping passages, retaining table rows
        # and headings. This is the canonical retrieval source for every answer.
        for idx, body in enumerate(split_into_chunks(cleaned, max_chars=1450, overlap=220)):
            codes = sorted(set(CODE_RE.findall(body)))
            code = codes[0] if len(codes) == 1 else ""
            course = courses_map.get(code, {})
            section = detect_section_label(body, "Curriculum / Syllabus")
            chunk_counter += 1
            banner = (
                f"Source: syllabus.md | Page: {page_num} | "
                f"Semester: {course.get('semester', current_semester)} | Section: {section}"
            )
            if code:
                banner += f" | Course: {code} - {course.get('course_title', '')}"
            all_chunks.append({
                "id": f"chunk_{chunk_counter:05d}",
                "source_file": "syllabus.md",
                "source_label": "TKMCE B.Tech Electrical and Computer Engineering — 2024 Scheme",
                "page": page_ref,
                "chunk_in_page": idx + 1,
                "semester": course.get("semester", current_semester),
                "track": course.get("track", "Curriculum"),
                "course_code": code,
                "course_title": course.get("course_title", ""),
                "section": section,
                "mentioned_codes": codes,
                "text": body,
                "search_text": f"[{banner}]\n{body}",
            })

    courses_list = sorted(courses_map.values(), key=lambda c: (c["semester"], c["course_code"]))
    if not all_chunks:
        raise ValueError("No readable content was found in syllabus.md.")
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
