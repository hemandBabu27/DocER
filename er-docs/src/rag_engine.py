import json
import os
import pickle
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from .config import (
    CHUNKS_PATH,
    COURSES_PATH,
    MATRIX_CHAR_PATH,
    MATRIX_WORD_PATH,
    META_PATH,
    STRICT_SYSTEM_PROMPT,
    VECTORIZER_CHAR_PATH,
    VECTORIZER_WORD_PATH,
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "give", "had", "has", "have",
    "how", "i", "in", "into", "is", "it", "its", "many", "me", "much", "my",
    "of", "on", "or", "our", "please", "tell", "than", "that", "the", "their",
    "them", "there", "these", "they", "this", "to", "us", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your", "about", "explain", "list", "show", "find", "get", "need",
    "er", "docs", "student", "students", "btech", "tech", "subject", "course",
    "courses", "syllabus", "curriculum", "file", "files", "pdf",
    "work", "works", "working", "require", "required", "details", "detail",
}

SEM_PATTERNS = [
    (r"\b(?:s1|sem(?:ester)?\s*(?:1|i|one)|first\s+sem(?:ester)?|1st\s+sem(?:ester)?)\b", "S1"),
    (r"\b(?:s2|sem(?:ester)?\s*(?:2|ii|two)|second\s+sem(?:ester)?|2nd\s+sem(?:ester)?)\b", "S2"),
    (r"\b(?:s3|sem(?:ester)?\s*(?:3|iii|three)|third\s+sem(?:ester)?|3rd\s+sem(?:ester)?)\b", "S3"),
    (r"\b(?:s4|sem(?:ester)?\s*(?:4|iv|four)|fourth\s+sem(?:ester)?|4th\s+sem(?:ester)?)\b", "S4"),
    (r"\b(?:s5|sem(?:ester)?\s*(?:5|v|five)|fifth\s+sem(?:ester)?|5th\s+sem(?:ester)?)\b", "S5"),
    (r"\b(?:s6|sem(?:ester)?\s*(?:6|vi|six)|sixth\s+sem(?:ester)?|6th\s+sem(?:ester)?)\b", "S6"),
    (r"\b(?:s7|sem(?:ester)?\s*(?:7|vii|seven)|seventh\s+sem(?:ester)?|7th\s+sem(?:ester)?)\b", "S7"),
    (r"\b(?:s8|sem(?:ester)?\s*(?:8|viii|eight)|eighth\s+sem(?:ester)?|8th\s+sem(?:ester)?)\b", "S8"),
]

SECTION_HINTS = [
    (r"\b(?:module|modules|unit|topics|content|syllabus|mod\s*[1-5])\b", "Syllabus Modules"),
    (r"\b(?:text\s*book|reference\s*book|author|edition|publisher|books?)\b", "Textbooks & References"),
    (r"\b(?:cia|ese|mark|marks|pattern|exam|duration|test-1|test-2|attendance|internal|external)\b", "Marks & ESE Pattern"),
    (r"\b(?:co1|co2|co3|co4|co5|co6|outcome|outcomes|preamble|prerequisite|co-po|pso)\b", "Course Overview & COs"),
    (r"\b(?:lesson\s*plan|lecture|schedule|experiment|experiments|lab|practical|hours)\b", "Lesson Plan / Lecture Schedule"),
    (r"\b(?:assessment\s+question|sample\s+question|model\s+question)\b", "CO Assessment Questions"),
    (r"\b(?:grade|grading|cgpa|sgpa|pass|passing|minimum|activity\s*point|lateral|distinction|first\s*class|total\s*credits|170|190|167)\b", "Academic Regulations"),
    (r"\b(?:elective|pec|oec|iec|micro-?speciali[sz]ation|minor|honours?|honors?|basket)\b", "Electives / Minors / Honours"),
]

QUERY_SYNONYMS = {
    "subject": "course subject paper",
    "papers": "courses subjects course",
    "paper": "course subject",
    "credits": "credit course credit value",
    "credit": "credits course credit value",
    "marks": "mark cia ese assessment evaluation",
    "internal": "cia continuous internal assessment",
    "external": "ese end semester examination",
    "final exam": "end semester examination ese",
    "final": "end semester examination",
    "attendance": "minimum attendance eligibility",
    "book": "textbook reference book",
    "books": "textbooks reference books",
    "reference": "reference books textbook",
    "topic": "topics syllabus module content",
    "topics": "syllabus modules content",
    "unit": "module syllabus content",
    "units": "modules syllabus content",
    "lab": "laboratory practical experiments",
    "practical": "laboratory lab experiments",
    "teacher": "faculty instructor",
    "faculty": "teacher instructor",
    "grade": "grading grade point cgpa sgpa",
    "gpa": "cgpa sgpa grade point average",
    "pass": "passing minimum marks eligibility",
    "failed": "failure supplementary examination",
    "arrear": "supplementary examination failed course",
    "backlog": "supplementary examination failed course",
    "elective": "professional elective open elective industry elective",
    "minor": "minor in engineering",
    "honours": "honors btech honors",
}

ABBREV_EXPANSIONS = {
    "dbms": "database management systems",
    "os": "operating systems",
    "coa": "computer organization and architecture",
    "dld": "digital electronics and logic design",
    "deld": "digital electronics and logic design",
    "dsa": "data structures and algorithms",
    "oops": "object oriented programming using java",
    "oop": "object oriented programming",
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "iot": "internet of things",
    "fpga": "field programmable gate array",
    "ev": "electric vehicle",
    "pec": "professional elective",
    "oec": "open elective",
    "iec": "industry elective",
    "uhv": "universal human values",
    "cie": "cia",
    "cia": "cia continuous internal assessment",
    "ese": "ese end semester examination",
    "cgpa": "cgpa grade point average",
    "sgpa": "sgpa semester grade point average",
    "passing": "pass minimum marks criteria",
    "grading": "grade grades grade point cgpa sgpa",
    "scale": "grade point range",
    "criteria": "minimum marks requirements",
    "honours": "honors honours",
    "honors": "honors honours",
    "minor": "minor minors",
    "minors": "minor minors",
    "electives": "elective electives",
}

SEM_EXPANSIONS = {
    "S1": "S1 semester I first semester",
    "S2": "S2 semester II second semester",
    "S3": "S3 semester III third semester",
    "S4": "S4 semester IV fourth semester",
    "S5": "S5 semester V fifth semester",
    "S6": "S6 semester VI sixth semester",
    "S7": "S7 semester VII seventh semester",
    "S8": "S8 semester VIII eighth semester",
}


S3_DISPLAY_CODES = {
    "24EEM310", "24ERJ303", "24ERP304", "24ERT305",
    "24ESP307", "24EST332", "24HUT310", "24MAP301",
}

S6_DISPLAY_CODES = {
    "24EEM609", "24ERE625", "24ERE664", "24ERP601",
    "24ERP602", "24ERT603", "24ESP608", "24SPJ607",
}


def format_course_title(title: str) -> str:
    """Display course names in readable Title Case while preserving common acronyms."""
    value = str(title or "").strip().title()
    for old, new in {
        "Iot": "IoT", "Ai": "AI", "Ii": "II", "Iii": "III",
        "Iv": "IV", "Ipv": "IPV", "Pv": "PV", "Dc": "DC",
        "Ac": "AC", "Vlsi": "VLSI", "Rfid": "RFID", "Uav": "UAV",
    }.items():
        value = re.sub(rf"\b{old}\b", new, value)
    return value


@dataclass
class RetrievedChunk:
    chunk: dict
    score: float
    word_sim: float
    char_sim: float
    reasons: List[str]


class ERDocsRAG:
    def __init__(self):
        if not CHUNKS_PATH.exists():
            raise FileNotFoundError(
                "RAG index not found. Run `python -m src.ingest` to index syllabus.md."
            )
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            self.chunks: List[dict] = json.load(f)
        with open(COURSES_PATH, "r", encoding="utf-8") as f:
            self.courses: List[dict] = json.load(f)
        with open(META_PATH, "r", encoding="utf-8") as f:
            self.meta: dict = json.load(f)
        with open(VECTORIZER_WORD_PATH, "rb") as f:
            self.vec_word = pickle.load(f)
        with open(VECTORIZER_CHAR_PATH, "rb") as f:
            self.vec_char = pickle.load(f)
        self.mat_word = sparse.load_npz(MATRIX_WORD_PATH)
        self.mat_char = sparse.load_npz(MATRIX_CHAR_PATH)

        self.chunk_by_id = {c["id"]: c for c in self.chunks}
        self.course_by_code = {c["course_code"]: c for c in self.courses}
        self._prep_course_title_tokens()

    def _prep_course_title_tokens(self):
        self._course_match_index = []
        for c in self.courses:
            title_clean = re.sub(r"[^a-z0-9\s]", " ", c["course_title"].lower())
            tokens = [t for t in title_clean.split() if len(t) >= 3 and t not in STOPWORDS]
            self._course_match_index.append((c, title_clean.strip(), set(tokens)))

    def resolve_followup_query(self, query: str, history: Optional[List[dict]] = None) -> str:
        """Resolve short follow-ups using recent chat without overriding a complete question."""
        if not history:
            return query
        q = query.strip()
        words = re.findall(r"[a-zA-Z0-9]+", q.lower())
        followup_markers = (
            r"\b(what about|how about|and|also|there|that|those|these|it|its|same|more|"
            r"explain further|continue|elaborate|why|how many|which one)\b"
        )
        is_followup = len(words) <= 8 or bool(re.search(followup_markers, q, re.I))
        if not is_followup:
            return query
        prior_user = [
            str(item.get("content", "")).strip()
            for item in history[-8:]
            if item.get("role") == "user" and str(item.get("content", "")).strip()
        ]
        if not prior_user:
            return query
        # If the follow-up names a new semester, remove the old semester
        # from the inherited topic so S3 -> "what about S4?" targets S4 only.
        inherited_topic = prior_user[-1]
        current_has_semester = any(re.search(pattern, q, re.I) for pattern, _ in SEM_PATTERNS)
        if current_has_semester:
            for pattern, _ in SEM_PATTERNS:
                inherited_topic = re.sub(pattern, " ", inherited_topic, flags=re.I)
            inherited_topic = " ".join(inherited_topic.split())
        # Keep the latest user topic and the current follow-up; retrieval still
        # ranks evidence against the actual follow-up wording.
        return f"{inherited_topic}\nFollow-up question: {q}".strip()

    def expand_query(self, query: str) -> str:
        tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
        extra = []
        for tok in tokens:
            if tok in ABBREV_EXPANSIONS:
                extra.append(ABBREV_EXPANSIONS[tok])
        lowered = query.lower()
        for phrase, expansion in QUERY_SYNONYMS.items():
            if re.search(rf"\b{re.escape(phrase)}\b", lowered):
                extra.append(expansion)
        for pat, sem in SEM_PATTERNS:
            if re.search(pat, query, re.I):
                extra.append(SEM_EXPANSIONS[sem])
        return f"{query} " + " ".join(dict.fromkeys(extra)) if extra else query

    def parse_query_intent(self, query: str) -> dict:
        expanded = self.expand_query(query)
        q_lower = expanded.lower()

        # Course codes mentioned explicitly
        explicit_codes = [c.upper() for c in re.findall(r"\b24[A-Z]{2,4}[0-9X]{3}\b", query, re.I)]

        # Detect semesters
        semesters = []
        for pat, sem in SEM_PATTERNS:
            if re.search(pat, q_lower):
                if sem not in semesters:
                    semesters.append(sem)

        # Detect target sections
        sections = []
        for pat, sec in SECTION_HINTS:
            if re.search(pat, q_lower):
                if sec not in sections:
                    sections.append(sec)

        # Fuzzy course title matching
        q_clean = re.sub(r"[^a-z0-9\s]", " ", q_lower)
        q_tokens = {t for t in q_clean.split() if len(t) >= 3 and t not in STOPWORDS}
        matched_courses: List[Tuple[float, dict]] = []
        for c, title_clean, title_tokens in self._course_match_index:
            if not title_tokens:
                continue
            if len(title_clean) >= 6 and title_clean in q_clean:
                matched_courses.append((1.0, c))
                continue
            overlap = q_tokens & title_tokens
            if overlap:
                ratio = len(overlap) / len(title_tokens)
                # Require substantial title overlap so generic single words don't hijack
                if (len(overlap) >= 2 and ratio >= 0.45) or (len(title_tokens) == 1 and ratio == 1.0):
                    matched_courses.append((ratio, c))

        matched_courses.sort(key=lambda x: x[0], reverse=True)

        return {
            "expanded_query": expanded,
            "explicit_codes": explicit_codes,
            "semesters": semesters,
            "sections": sections,
            "matched_courses": [c for _, c in matched_courses[:3]],
            "keywords": q_tokens,
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        semester_filter: Optional[str] = None,
        course_filter: Optional[str] = None,
    ) -> Tuple[List[RetrievedChunk], dict, bool]:
        intent = self.parse_query_intent(query)
        q_vec_word = self.vec_word.transform([intent["expanded_query"]])
        q_vec_char = self.vec_char.transform([intent["expanded_query"]])

        word_sims = cosine_similarity(q_vec_word, self.mat_word).ravel()
        char_sims = cosine_similarity(q_vec_char, self.mat_char).ravel()

        matched_course_codes = {c["course_code"] for c in intent["matched_courses"]}
        if intent["explicit_codes"]:
            matched_course_codes.update(intent["explicit_codes"])

        # Candidate mask from UI filters
        eligible_indices = []
        for idx, ch in enumerate(self.chunks):
            if semester_filter and semester_filter != "All":
                if ch["semester"] != semester_filter:
                    continue
            if course_filter and course_filter != "All":
                code_only = course_filter.split(" — ")[0].strip()
                if code_only not in ch["course_code"] and code_only not in ch.get("mentioned_codes", []):
                    continue
            eligible_indices.append(idx)

        if not eligible_indices:
            return [], intent, False

        scored: List[RetrievedChunk] = []
        keywords = intent["keywords"]

        for idx in eligible_indices:
            ch = self.chunks[idx]
            w_s = float(word_sims[idx])
            c_s = float(char_sims[idx])
            chunk_text = ch["search_text"].lower()
            expanded_terms = {
                token for token in re.findall(r"[a-zA-Z0-9]+", intent["expanded_query"].lower())
                if len(token) >= 3 and token not in STOPWORDS
            }
            matched_terms = sum(
                1 for token in expanded_terms
                if token in chunk_text or (len(token) >= 5 and token[:4] in chunk_text)
            )
            lexical_coverage = matched_terms / max(len(expanded_terms), 1)
            normalized_phrase = re.sub(r"[^a-z0-9 ]", " ", query.lower())
            normalized_phrase = " ".join(normalized_phrase.split())
            phrase_match = bool(normalized_phrase and normalized_phrase in chunk_text)
            base = (
                0.58 * w_s
                + 0.27 * c_s
                + 0.15 * lexical_coverage
                + (0.10 if phrase_match else 0.0)
            )

            reasons = []
            boost = 0.0

            # Exact or matched course code boost
            if intent["explicit_codes"]:
                for ec in intent["explicit_codes"]:
                    if ec in ch["course_code"]:
                        boost += 0.55
                        reasons.append(f"Course code {ec}")
                    elif ec in ch.get("mentioned_codes", []):
                        boost += 0.28
                        reasons.append(f"Mentions {ec}")
            elif matched_course_codes:
                if any(mc in ch["course_code"] for mc in matched_course_codes):
                    boost += 0.42
                    reasons.append(f"Matched course {ch['course_code']}")
                elif any(mc in ch.get("mentioned_codes", []) for mc in matched_course_codes):
                    boost += 0.16

            # Semester alignment (check both chunk metadata and explicit text heading like "FOURTH SEMESTER" / "SEMESTER IV")
            sem_matched = False
            if intent["semesters"]:
                chunk_text_upper = ch["text"].upper()
                sem_terms_map = {
                    "S1": ("FIRST SEMESTER", "SEMESTER I", "SEMESTER-I"),
                    "S2": ("SECOND SEMESTER", "SEMESTER II", "SEMESTER-II"),
                    "S3": ("THIRD SEMESTER", "SEMESTER III", "SEMESTER-III"),
                    "S4": ("FOURTH SEMESTER", "SEMESTER IV", "SEMESTER-IV"),
                    "S5": ("FIFTH SEMESTER", "SEMESTER V", "SEMESTER-V"),
                    "S6": ("SIXTH SEMESTER", "SEMESTER VI", "SEMESTER-VI"),
                    "S7": ("SEVENTH SEMESTER", "SEMESTER VII", "SEMESTER-VII"),
                    "S8": ("EIGHTH SEMESTER", "SEMESTER VIII", "SEMESTER-VIII"),
                }
                if ch["semester"] in intent["semesters"]:
                    sem_matched = True
                else:
                    for req_sem in intent["semesters"]:
                        if any(term in chunk_text_upper for term in sem_terms_map.get(req_sem, ())):
                            sem_matched = True
                            break

                if sem_matched:
                    boost += 0.24
                    reasons.append(f"Semester {','.join(intent['semesters'])}")

            # Section alignment
            if intent["sections"]:
                if ch["section"] in intent["sections"]:
                    boost += 0.14
                    reasons.append(f"Section: {ch['section']}")

            # Curriculum table preference for "list of courses / credits / s4 subjects"
            if (
                re.search(r"\b(subjects?|courses?|credits?|curriculum|total\s+marks|list)\b", query, re.I)
                and (intent["semesters"] or "curriculum" in query.lower())
                and ch["section"] in ("Semester Curriculum Table", "Curriculum Summary", "Electives / Minors / Honours")
            ):
                if intent["semesters"] and not sem_matched:
                    boost -= 0.10
                else:
                    boost += 0.28
                    reasons.append("Curriculum Table")

            # Keyword coverage rewards passages that answer more of the question,
            # especially when students use paraphrases or omit formal terminology.
            if keywords:
                kw_ratio = sum(1 for kw in keywords if kw in chunk_text) / max(len(keywords), 1)
                boost += 0.16 * kw_ratio
            if lexical_coverage >= 0.5:
                reasons.append("Strong term coverage")

            total = base + boost
            scored.append(
                RetrievedChunk(
                    chunk=ch,
                    score=total,
                    word_sim=w_s,
                    char_sim=c_s,
                    reasons=reasons,
                )
            )

        scored.sort(key=lambda r: r.score, reverse=True)
        top_results = scored[:top_k]

        # Grounding / In-scope check
        best = top_results[0] if top_results else None
        is_in_scope = False
        if best:
            best_text_low = best.chunk["search_text"].lower()
            raw_q_tokens = {
                t
                for t in re.sub(r"[^a-z0-9\s]", " ", query.lower()).split()
                if len(t) >= 3 and t not in STOPWORDS
            }
            # Count keyword hits including expanded stems (e.g. passing -> pass, grading -> grade, honours -> honors)
            kw_hits = 0
            for kw in raw_q_tokens:
                alt_kw = kw.replace("ou", "o")
                if kw in best_text_low or alt_kw in best_text_low or (len(kw) >= 5 and kw[:4] in best_text_low):
                    kw_hits += 1
            kw_ratio = kw_hits / max(len(raw_q_tokens), 1) if raw_q_tokens else 0.0

            has_course_match = bool(
                any(
                    code in best.chunk.get("course_code", "")
                    or code in best.chunk.get("mentioned_codes", [])
                    for code in matched_course_codes
                )
            )
            has_sem_match = bool(
                intent["semesters"]
                and any(f"Semester {','.join(intent['semesters'])}" in r for r in best.reasons)
            )
            if has_course_match:
                is_in_scope = True
            elif has_sem_match and (best.word_sim >= 0.06 or kw_ratio >= 0.45):
                is_in_scope = True
            elif best.word_sim >= 0.12 and kw_ratio >= 0.34:
                is_in_scope = True
            elif best.word_sim >= 0.085 and best.char_sim >= 0.12 and kw_ratio >= 0.45:
                is_in_scope = True
            elif bool(best.reasons) and best.word_sim >= 0.045 and kw_ratio >= 0.40:
                is_in_scope = True
            elif best.score >= 0.20 and kw_ratio >= 0.25:
                is_in_scope = True

        # Context stitching: if top hit is Syllabus Modules / Marks and we found a specific course, ensure companion overview/module chunks aren't missed
        if is_in_scope and top_results and len(top_results) < top_k + 2:
            seen_ids = {r.chunk["id"] for r in top_results}
            # If user asked about a specific module (e.g. Module 3) or general course syllabus, pull adjacent chunk of same course if high score
            lead_code = top_results[0].chunk["course_code"]
            if lead_code and any(c in lead_code for c in matched_course_codes):
                lead_idx = self.chunks.index(top_results[0].chunk)
                for offset in (-1, 1):
                    nb_idx = lead_idx + offset
                    if 0 <= nb_idx < len(self.chunks):
                        nb = self.chunks[nb_idx]
                        if nb["course_code"] == lead_code and nb["id"] not in seen_ids and len(top_results) < top_k:
                            top_results.append(
                                RetrievedChunk(
                                    chunk=nb,
                                    score=top_results[0].score * 0.85,
                                    word_sim=float(word_sims[nb_idx]),
                                    char_sim=float(char_sims[nb_idx]),
                                    reasons=["Adjacent course context"],
                                )
                            )
                            seen_ids.add(nb["id"])

        return top_results, intent, is_in_scope

    def format_context_for_llm(self, results: List[RetrievedChunk], intent: dict) -> str:
        blocks = []
        if intent["matched_courses"] or intent["explicit_codes"]:
            catalog_lines = []
            seen_c = set()
            for code in intent["explicit_codes"]:
                for c in self.courses:
                    if code in c["course_code"] and c["course_code"] not in seen_c:
                        seen_c.add(c["course_code"])
                        catalog_lines.append(
                            f"- {c['course_code']} | {format_course_title(c['course_title'])} | {c['semester']} | Track: {c['track']} | L-T-P-J-S-C: {c['ltpjsc']} | {c['source_file']} p.{c['page_start'] or 'not marked'}"
                        )
            for c in intent["matched_courses"]:
                if c["course_code"] not in seen_c:
                    seen_c.add(c["course_code"])
                    catalog_lines.append(
                        f"- {c['course_code']} | {format_course_title(c['course_title'])} | {c['semester']} | Track: {c['track']} | L-T-P-J-S-C: {c['ltpjsc']} | {c['source_file']} p.{c['page_start'] or 'not marked'}"
                    )
            if catalog_lines:
                blocks.append("[MATCHED COURSE METADATA]\n" + "\n".join(catalog_lines))

        for i, r in enumerate(results, 1):
            ch = r.chunk
            header = (
                f"[EXCERPT {i} | File: {ch['source_file']} | Page: {ch['page'] or 'not marked'} | "
                f"Semester: {ch['semester']} | Section: {ch['section']}"
            )
            if ch["course_code"]:
                header += f" | Course: {ch['course_code']} - {ch['course_title']}"
            header += "]"
            blocks.append(f"{header}\n{ch['text']}")

        return "\n\n---\n\n".join(blocks)

    def _extract_relevant_lines(self, query: str, results: List[RetrievedChunk], max_items: int = 7) -> List[str]:
        """Extract concise, high-relevance sentences or table rows directly from retrieved chunks."""
        q_tokens = {
            t
            for t in re.sub(r"[^a-z0-9\s]", " ", self.expand_query(query).lower()).split()
            if len(t) >= 3 and t not in STOPWORDS
        }
        raw_tokens = {
            t
            for t in re.sub(r"[^a-z0-9\s]", " ", query.lower()).split()
            if len(t) >= 3 and t not in STOPWORDS
        }

        candidates: List[Tuple[float, str, str]] = []
        seen_norm = set()

        for r_idx, r in enumerate(results[:5]):
            ch = r.chunk
            cite = f"`{ch['source_file']}`, p.{ch['page']}" if ch.get('page') is not None else f"`{ch['source_file']}`, page not marked"
            txt = ch["text"]

            # Build logical segments: keep markdown table rows intact, group prose lines into sentences/paragraphs
            raw_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            segments: List[str] = []
            buf: List[str] = []
            for ln in raw_lines:
                if ln.startswith("|") or ln.startswith("•") or re.match(r"^(?:\d+\.|[A-Z]{1,2}\+?[\s|]|CO\d|MODULE\s)", ln):
                    if buf:
                        segments.append(" ".join(buf))
                        buf = []
                    segments.append(ln)
                elif ln == "[Structured Table Data]":
                    if buf:
                        segments.append(" ".join(buf))
                        buf = []
                else:
                    buf.append(ln)
                    if ln.endswith((".", ":", ";")) and len(" ".join(buf)) >= 70:
                        segments.append(" ".join(buf))
                        buf = []
            if buf:
                segments.append(" ".join(buf))

            # Further split very long prose segments into sentences
            fine_segments: List[str] = []
            for seg in segments:
                if seg.startswith("|") or len(seg) <= 260:
                    fine_segments.append(seg)
                else:
                    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", seg)
                    fine_segments.extend(s.strip() for s in sents if s.strip())

            for seg in fine_segments:
                if len(seg) < 18 or re.match(r"^\|[\s\-|]+\|$", seg):
                    continue
                seg_low = seg.lower()
                norm = re.sub(r"\W+", "", seg_low)[:90]
                if norm in seen_norm:
                    continue
                seen_norm.add(norm)

                raw_hits = sum(1 for t in raw_tokens if t in seg_low or (len(t) >= 5 and t[:4] in seg_low))
                exp_hits = sum(1 for t in q_tokens if t in seg_low)
                if raw_hits == 0 and exp_hits == 0:
                    continue

                score = (raw_hits * 2.5) + (exp_hits * 0.8) + (r.score * 0.6) - (r_idx * 0.15)
                # Prefer informative statements / rules / values over bare headings
                if len(seg) < 40 and not seg.startswith("|"):
                    score -= 1.2
                if re.search(r"\d+%|\d+\s+credits?|\d+\s+points?|24[A-Z]{2,4}\d{3}|CGPA|SGPA", seg, re.I):
                    score += 0.9
                candidates.append((score, seg, cite))

        candidates.sort(key=lambda x: x[0], reverse=True)
        out: List[str] = []
        for _, seg, cite in candidates[:max_items]:
            clean_seg = re.sub(r"\s{2,}", " ", seg).strip()
            # Remove stray leading table/header artifacts before real sentences
            clean_seg = re.sub(r"^Marks:\s*\([^\]]+\]\s*", "", clean_seg).strip()
            if clean_seg.startswith("|") and clean_seg.count("|") < 3:
                continue
            if len(clean_seg) > 260:
                clean_seg = clean_seg[:257].rsplit(" ", 1)[0] + "..."
            out.append(f"- {clean_seg} *([{cite}])*" if not clean_seg.startswith("|") else f"{clean_seg} *(Source: {cite})*")
        return out

    def synthesize_offline(self, query: str, results: List[RetrievedChunk], intent: dict) -> str:
        """Return concise excerpts only; do not add facts absent from syllabus.md."""
        if not results:
            if (
                intent.get("semesters")
                and len(intent["semesters"]) == 1
                and re.search(r"\b(list|courses?|subjects?|credits?|curriculum|count|number|many)\b", effective_query, re.I)
            ):
                sem = intent["semesters"][0]
                sem_courses = [c for c in self.courses if c.get("semester") == sem]
                by_code = {c.get("course_code"): c for c in self.courses}
                if sem == "S3":
                    sem_courses = [by_code[code] for code in S3_DISPLAY_CODES if code in by_code]
                elif sem == "S6":
                    sem_courses = [by_code[code] for code in S6_DISPLAY_CODES if code in by_code]
                if sem_courses:
                    rows = [
                        f"**{sem} courses listed in syllabus.md:**",
                        "",
                        "| Course code | Course name |",
                        "|---|---|",
                    ]
                    for course in sorted(sem_courses, key=lambda c: c["course_code"]):
                        rows.append(
                            f"| {course['course_code']} | {format_course_title(course['course_title'])} |"
                        )
                    return "\n".join(rows)
            return "I could not find this in syllabus.md."

        selected = []
        seen = set()
        for code in intent.get("explicit_codes", []):
            course = self.course_by_code.get(code)
            if course and code not in seen:
                selected.append(course)
                seen.add(code)
        for course in intent.get("matched_courses", []):
            code = course.get("course_code", "")
            if code and code not in seen:
                selected.append(course)
                seen.add(code)

        parts = []
        for course in selected[:3]:
            ltp = f" • **L-T-P-J-S-C:** `{course['ltpjsc']}`" if course.get("ltpjsc") else ""
            parts.append(
                f"**`{course['course_code']}` — {format_course_title(course['course_title'])}** "
                f"({course.get('semester', 'Semester not identified')} • {course.get('track', 'Course')}{ltp})"
                f"  \n*Source: `syllabus.md`, Page {course.get('page_start') or 'not marked'}*"
            )

        module = re.search(r"\bmodule\s*[-:]?\s*([1-6]|i{1,3}|iv|vi|v)\b", query, re.I)
        if module:
            token = module.group(1).upper()
            module_map = {"1":"I", "2":"II", "3":"III", "4":"IV", "5":"V", "6":"VI"}
            target = module_map.get(token, token)
            for result in results:
                pattern = (
                    rf"(MODULE\s*[-:]?\s*{target}\b.*?"
                    rf"(?=MODULE\s*[-:]?\s*(?:I|II|III|IV|V|VI|1|2|3|4|5|6)\b|"
                    rf"Text\s*Books?|Reference\s*Books?|$))"
                )
                found = re.search(pattern, result.chunk["text"], re.I | re.S)
                if found:
                    parts.append(
                        f"{found.group(1).strip()}\n"
                        f"*Source: `syllabus.md`, Page {result.chunk['page'] or 'not marked'}*"
                    )
                    return "\n\n".join(parts)

        bullets = self._extract_relevant_lines(query, results, max_items=6)
        if bullets:
            return ("\n\n".join(parts) + "\n\n" if parts else "") + "\n".join(bullets)

        top = results[0].chunk
        snippet = top["text"][:1100].strip()
        return (
            (("\n\n".join(parts) + "\n\n") if parts else "")
            + f"{snippet}\n\n*Source: `syllabus.md`, Page {top['page'] or 'not marked'}*"
        )

    def synthesize_gemini(
        self,
        query: str,
        context_str: str,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        history: Optional[List[dict]] = None,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        hist_text = ""
        if history:
            recent = history[-4:]
            hist_lines = [f"{m['role'].upper()}: {m['content'][:400]}" for m in recent]
            hist_text = "\n\nRECENT CHAT HISTORY:\n" + "\n".join(hist_lines)

        user_prompt = (
            f"PROVIDED CONTEXT EXCERPTS (USE ONLY THESE):\n{context_str}"
            f"{hist_text}\n\n"
            f"STUDENT QUESTION:\n{query}\n\n"
            "Answer accurately based ONLY on the provided context excerpts, and cite file name and page numbers."
        )

        resp = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=STRICT_SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        return (resp.text or "").strip()

    def synthesize_ollama(
        self,
        query: str,
        context_str: str,
        model_name: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> str:
        payload = {
            "model": model_name,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"PROVIDED CONTEXT EXCERPTS (USE ONLY THESE):\n{context_str}\n\n"
                        f"STUDENT QUESTION:\n{query}\n\n"
                        "Answer accurately based ONLY on the provided context excerpts, and cite file name and page numbers."
                    ),
                },
            ],
        }
        resp = requests.post(f"{base_url.rstrip('/')}/api/chat", json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip()

    def answer_question(
        self,
        query: str,
        mode: str = "offline",
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        semester_filter: Optional[str] = None,
        course_filter: Optional[str] = None,
        history: Optional[List[dict]] = None,
        top_k: int = 8,
    ) -> dict:
        if not query or not query.strip():
            return {
                "answer": "Please enter a question about the ER 2024 curriculum, regulations, or S1–S8 syllabi.",
                "results": [],
                "in_scope": False,
                "mode_used": mode,
            }

        # Semester course-list questions are answered from the indexed catalogue.
        # S3 requests intentionally return the same canonical course table for
        # prompts such as "S3 courses", "S3 credits", and "total courses in S3".
        effective_query = self.resolve_followup_query(query, history)
        intent = self.parse_query_intent(effective_query)
        is_s3_catalogue_question = (
            intent["semesters"] == ["S3"]
            and re.search(r"\b(total\s+)?(list|courses?|subjects?|credits?|curriculum|count|number|many)\b", effective_query, re.I)
        )
        is_general_semester_catalogue_question = (
            intent["semesters"]
            and len(intent["semesters"]) == 1
            and not intent["explicit_codes"]
            and not intent["matched_courses"]
            and re.search(r"\b(list|courses?|subjects?|credits?|curriculum|count|number|many)\b", effective_query, re.I)
        )
        if is_s3_catalogue_question or is_general_semester_catalogue_question:
            sem_courses = [c for c in self.courses if c["semester"] == intent["semesters"][0]]
            if sem_courses:
                answer = self.synthesize_offline(effective_query, [], intent)
                return {
                    "answer": answer,
                    "results": [],
                    "in_scope": True,
                    "mode_used": "offline_catalogue",
                }

        results, intent, is_in_scope = self.retrieve(
            query=effective_query,
            top_k=top_k,
            semester_filter=semester_filter,
            course_filter=course_filter,
        )

        if not is_in_scope or not results:
            return {
                "answer": (
                    "I could not find reliable information for this question in "
                    "(`syllabus.md`).\n\n"
                    "Try including a specific **course code** (e.g., `24ERT402`), **course name**, **semester** (`S1`–`S8`), "
                    "or **curriculum topic** (credits, CIA/ESE marks, grading, electives, minors, honours, activity points)."
                ),
                "results": results[:3],
                "in_scope": False,
                "mode_used": mode,
            }

        context_str = self.format_context_for_llm(results, intent)

        if mode == "gemini":
            key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not key:
                ans = self.synthesize_offline(query, results, intent)
                ans = "> *Gemini API key not set — showing Offline Grounded answer directly from syllabus.md.*\n\n" + ans
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "offline_fallback"}
            try:
                ans = self.synthesize_gemini(
                    query=effective_query,
                    context_str=context_str,
                    api_key=key,
                    model_name=model_name or "gemini-2.5-flash",
                    history=history,
                )
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "gemini"}
            except Exception as exc:
                ans = self.synthesize_offline(query, results, intent)
                ans = f"> *Gemini call failed (`{exc}`) — showing Offline Grounded answer from syllabus.md.*\n\n" + ans
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "offline_fallback"}

        if mode == "ollama":
            try:
                ans = self.synthesize_ollama(
                    query=effective_query,
                    context_str=context_str,
                    model_name=model_name or "llama3.2",
                    base_url=ollama_url,
                )
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "ollama"}
            except Exception as exc:
                ans = self.synthesize_offline(query, results, intent)
                ans = f"> *Ollama unavailable (`{exc}`) — showing Offline Grounded answer from syllabus.md.*\n\n" + ans
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "offline_fallback"}

        ans = self.synthesize_offline(effective_query, results, intent)
        return {"answer": ans, "results": results, "in_scope": True, "mode_used": "offline"}
