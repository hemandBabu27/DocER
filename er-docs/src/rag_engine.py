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
                "RAG index not found. Run `python -m src.ingest` first to index the two ER PDFs."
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

    def expand_query(self, query: str) -> str:
        tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
        extra = []
        for tok in tokens:
            if tok in ABBREV_EXPANSIONS:
                extra.append(ABBREV_EXPANSIONS[tok])
        for pat, sem in SEM_PATTERNS:
            if re.search(pat, query, re.I):
                extra.append(SEM_EXPANSIONS[sem])
        if extra:
            return f"{query} " + " ".join(extra)
        return query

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
            base = 0.68 * w_s + 0.32 * c_s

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

            # Keyword exact density bonus
            if keywords:
                ch_low = ch["search_text"].lower()
                hits = sum(1 for kw in keywords if kw in ch_low)
                kw_ratio = hits / max(len(keywords), 1)
                boost += 0.12 * kw_ratio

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
                best.chunk["course_code"] and any(c in best.chunk["course_code"] for c in matched_course_codes)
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
            elif bool(best.reasons) and best.word_sim >= 0.055 and kw_ratio >= 0.50:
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
                            f"- {c['course_code']} | {c['course_title']} | {c['semester']} | Track: {c['track']} | L-T-P-J-S-C: {c['ltpjsc']} | {c['source_file']} pp.{c['page_start']}-{c['page_end']}"
                        )
            for c in intent["matched_courses"]:
                if c["course_code"] not in seen_c:
                    seen_c.add(c["course_code"])
                    catalog_lines.append(
                        f"- {c['course_code']} | {c['course_title']} | {c['semester']} | Track: {c['track']} | L-T-P-J-S-C: {c['ltpjsc']} | {c['source_file']} pp.{c['page_start']}-{c['page_end']}"
                    )
            if catalog_lines:
                blocks.append("[MATCHED COURSE METADATA]\n" + "\n".join(catalog_lines))

        for i, r in enumerate(results, 1):
            ch = r.chunk
            header = (
                f"[EXCERPT {i} | File: {ch['source_file']} | Page: {ch['page']} | "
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
            cite = f"`{ch['source_file']}`, p.{ch['page']}"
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
        """Concise, strictly grounded single-answer builder for Offline Grounded mode."""
        q_low = query.lower()

        # 1. Open Electives (OEC) direct concise answer
        if re.search(r"\bopen\s+electives?\b|\boec\b", q_low) and not intent["explicit_codes"]:
            oec_courses = [c for c in self.courses if "Open Elective" in c["track"] or re.search(r"24[A-Z]{2}O\d{3}", c["course_code"])]
            lines = [
                "**Open Elective Courses (OEC)** are cross-disciplinary electives studied alongside your primary ER stream *(er-curriculum-syllabus.pdf, p. 7)*, offered in **S7** (OEC-I) and **S8** (OEC-II & OEC-III, 3 credits each):",
                "",
                "| Semester | Group | Code | Course Title | L-T-P-J-S-C | Source |",
                "|---|---|---|---|---|---|",
            ]
            slot_hint = {
                "24EEO714": "OEC-I (Industry – ANERT)",
                "24EEO812": "OEC-II",
                "24EEO822": "OEC-II",
                "24EEO813": "OEC-III",
                "24EEO823": "OEC-III",
            }
            for c in sorted(oec_courses, key=lambda x: (x["semester"], x["course_code"])):
                code = c["course_code"]
                slot = slot_hint.get(code, "OEC")
                ltp = f"`{c['ltpjsc']}`" if c["ltpjsc"] else "`3 0 0 0 3 3`"
                lines.append(
                    f"| {c['semester']} | {slot} | `{code}` | {c['course_title'].title()} | {ltp} | `{c['source_file']}`, pp.{c['page_start']}–{c['page_end']} |"
                )
            lines.append("\n*Also summarized in `er-curriculum-syllabus.pdf`, pp. 21–24.*")
            return "\n".join(lines)

        # 2. Professional Electives (PEC) direct concise answer
        if re.search(r"\bprofessional\s+electives?\b|\bpec\b|\bmicro-?speciali", q_low) and not intent["explicit_codes"]:
            pec_courses = [c for c in self.courses if "Elective" in c["track"] and "Open" not in c["track"]]
            if pec_courses:
                lines = [
                    "**Professional Electives (PEC / IEC)** allow specialization in S6–S8; choosing **any 2 theory PEC courses** aligned with a Program Core Course earns a **Micro-specialization** *(er-curriculum-syllabus.pdf, pp. 7, 23)*:",
                    "",
                    "| Semester | Code | Title | L-T-P-J-S-C | Pages |",
                    "|---|---|---|---|---|",
                ]
                for c in pec_courses:
                    ltp = f"`{c['ltpjsc']}`" if c["ltpjsc"] else "`3 0 0 0 3 3`"
                    lines.append(
                        f"| {c['semester']} | `{c['course_code']}` | {c['course_title'].title()} | {ltp} | `{c['source_file']}`, pp.{c['page_start']}–{c['page_end']} |"
                    )
                return "\n".join(lines)

        # 3. Passing Criteria & Grading Scale / CGPA
        if re.search(r"\b(pass(?:ing)?|grade|grades|grading|cgpa|sgpa|distinction|first\s+class)\b", q_low) and not intent["explicit_codes"] and not intent["matched_courses"]:
            return (
                "**Passing Criteria** *(`er-curriculum-syllabus.pdf`, p. 13)*:\n"
                "- **With ESE:** Minimum **40% in ESE**, **40% in CIA**, and **50% overall (CIA + ESE)**.\n"
                "- **CIA-only courses (no ESE):** Minimum **50% in CIA**.\n\n"
                "**Grading Scale & Honours Class** *(`er-curriculum-syllabus.pdf`, p. 14)*:\n"
                "- **S:** ≥90% (`10`) • **A+:** 85–<90% (`9.0`) • **A:** 80–<85% (`8.5`) • **B+:** 75–<80% (`8.0`) • **B:** 70–<75% (`7.5`) • **C+:** 65–<70% (`7.0`) • **C:** 60–<65% (`6.5`) • **D:** 55–<60% (`6.0`) • **P:** 50–<55% (`5.5`) • **F/FE/I:** `0`\n"
                "- **First Class with Distinction:** CGPA ≥ **8.0** • **First Class:** CGPA ≥ **6.5** • **Equivalent %:** `10 × CGPA`"
            )

        # 4. Minor and Honours
        if re.search(r"\b(minor|minors|honour|honours|honor|honors)\b", q_low) and not intent["explicit_codes"] and not intent["matched_courses"]:
            return (
                "**Minor & Honours Additional Credit Rules** *(`er-curriculum-syllabus.pdf`, pp. 7–8, 24)*:\n"
                "- **Additional Credits Required:** **20 credits** above the regular 170 credits (**190 total**).\n"
                "- **Breakup:** **12 credits** from at least **3 courses** (including **1 mini project** in the chosen area) + **8 credits** via courses or **2 MOOCs**.\n"
                "- **ER Minor Baskets (S3–S7, 4 credits each):**\n"
                "  - *Energy Management:* `24EEM309` Electrical Energy System, `24EEM409` Distributed Generation, `24EEM509` Smart Grid, `24EEM609` Energy Management & Audit, `24EEM709` Project.\n"
                "  - *Electric Vehicle Technology:* `24EEM310` Electrical Machines, `24EEM410` Power Electronic Converters, `24EEM510` Battery Technology, `24EEM610` Thermal Management of EVs, `24EEM710` Project.\n"
                "- **ER Honours Baskets (S4–S8, 4 credits each):**\n"
                "  - *Smart Grids:* `24EEH409/24ERH409`, `24EEH509/24ERH509`, `24EEH609/24ERH609`, `24EEH709/24ERH709`, `24EEH809/24ERH809` Project.\n"
                "  - *Cyber Security:* `24ERH410`, `24ERH510`, `24ERH610`, `24ERH710`, `24ERH810` Project."
            )

        # 5. Total Credits & Activity Points
        if re.search(r"\b(activity\s*points?|total\s*credits?|170|167|credit\s+calculation)\b", q_low) and not intent["explicit_codes"] and not intent["matched_courses"] and not intent["semesters"]:
            return (
                "**B.Tech ER Credit & Activity Point Requirements** *(`er-curriculum-syllabus.pdf`, pp. 5, 8, 10, 14)*:\n"
                "- **Total Degree Credits:** **170 credits** (**167 academic** across S1–S8 + **3 pass/fail** from activity points; **190 credits** with Minor or Honours).\n"
                "- **Semester Credits (Circuit Branches incl. ER):** S1: `20`, S2: `23` (cum. 43), S3: `24` (67), S4: `22` (89), S5: `21` (110), S6: `20` (130), S7: `21` (151), S8: `16` (167).\n"
                "- **Activity Points:** **100 points** mandatory (**75 points** for lateral-entry students from S3), carrying **3 non-graded credits** excluded from CGPA.\n"
                "- **Credit Formula:** `C = L + T + [P/2] + J` (Mandatory courses `MC` carry `1*` credit); self-learning hours `S = L + [J/2] + P`."
            )

        # 3. Semester course list query ("List Semester 4 courses...")
        if (
            intent["semesters"]
            and len(intent["semesters"]) == 1
            and not intent["explicit_codes"]
            and not intent["matched_courses"]
            and re.search(r"\b(list|courses?|subjects?|credits?|curriculum|subjects?)\b", q_low)
        ):
            sem = intent["semesters"][0]
            sem_courses = [c for c in self.courses if c["semester"] == sem]
            if sem_courses:
                lines = [
                    f"**{sem} Courses in B.Tech ER (2024 Scheme):**",
                    "",
                    "| Code | Course Title | Track | L-T-P-J-S-C | Syllabus Pages |",
                    "|---|---|---|---|---|",
                ]
                for c in sem_courses:
                    ltp = f"`{c['ltpjsc']}`" if c["ltpjsc"] else "-"
                    lines.append(
                        f"| `{c['course_code']}` | {c['course_title'].title()} | {c['track']} | {ltp} | `{c['source_file']}`, pp.{c['page_start']}–{c['page_end']} |"
                    )
                # Append total/summary bullets from curriculum table if retrieved
                bullets = self._extract_relevant_lines(query, results, max_items=3)
                if bullets:
                    lines.append("\n**Curriculum Highlights:**")
                    lines.extend(bullets)
                return "\n".join(lines)

        # 4. Specific course matched (by code or title)
        shown_courses = []
        seen_c = set()
        for code in intent["explicit_codes"]:
            for c in self.courses:
                if code in c["course_code"] and c["course_code"] not in seen_c:
                    seen_c.add(c["course_code"])
                    shown_courses.append(c)
        if not shown_courses:
            for c in intent["matched_courses"]:
                if c["course_code"] not in seen_c:
                    seen_c.add(c["course_code"])
                    shown_courses.append(c)

        parts = []
        if shown_courses and len(shown_courses) <= 2:
            for c in shown_courses:
                ltp_str = f" • **L-T-P-J-S-C:** `{c['ltpjsc']}`" if c["ltpjsc"] else ""
                parts.append(
                    f"**`{c['course_code']}` — {c['course_title']}** "
                    f"({c['semester']} • {c['track']}{ltp_str})  \n"
                    f"*Source:* `{c['source_file']}`, Pages {c['page_start']}–{c['page_end']}"
                )

            # Check if a specific Module N was asked
            mod_req = re.search(r"\bmodule\s*[-:]?\s*([1-6]|i{1,3}|iv|vi|v)\b", query, re.I)
            mod_map = {"1": "I", "2": "II", "3": "III", "4": "IV", "5": "V", "6": "VI"}
            if mod_req:
                tok = mod_req.group(1).upper()
                target_mod = mod_map.get(tok, tok)
                for r in results:
                    m_block = re.search(
                        rf"(MODULE\s*[-:]?\s*{target_mod}\b.*?)(?=MODULE\s*[-:]?\s*(?:I|II|III|IV|V|VI|1|2|3|4|5|6)\b|Text\s*Books?|Reference\s*Books?|$)",
                        r.chunk["text"],
                        re.I | re.S,
                    )
                    if m_block:
                        parts.append(f"**{m_block.group(1).strip()}**\n*(`{r.chunk['source_file']}`, p.{r.chunk['page']})*")
                        return "\n\n".join(parts)

            # Check if Textbooks / References were asked
            if "Textbooks & References" in intent["sections"]:
                for r in results:
                    tb_match = re.search(
                        r"((?:Text\s*Books?|Reference\s*Books?).*?)(?=Lesson\s*Plan|Lecture\s*Schedule|CO\s+Assessment|$)",
                        r.chunk["text"],
                        re.I | re.S,
                    )
                    if tb_match:
                        txt_tb = tb_match.group(1).strip()
                        if len(txt_tb) > 1000:
                            txt_tb = txt_tb[:1000].rsplit("\n", 1)[0] + "\n..."
                        parts.append(f"{txt_tb}\n*(`{r.chunk['source_file']}`, p.{r.chunk['page']})*")
                        return "\n\n".join(parts)

            # Check if Marks / CIA / ESE pattern was asked
            if "Marks & ESE Pattern" in intent["sections"]:
                for r in results:
                    if re.search(r"Mark\s+Distribution|End\s+Semester\s+Examination|CIA\s*\(Marks\)", r.chunk["text"], re.I):
                        mk_match = re.search(
                            r"((?:Mark\s+Distribution|Total\s+Marks\s+distribution|End\s+Semester\s+Examination).*?)(?=SYLLABUS|MODULE\s+I|$)",
                            r.chunk["text"],
                            re.I | re.S,
                        )
                        excerpt = (mk_match.group(1) if mk_match else r.chunk["text"]).strip()
                        if len(excerpt) > 950:
                            excerpt = excerpt[:950].rsplit("\n", 1)[0] + "\n..."
                        parts.append(f"{excerpt}\n*(`{r.chunk['source_file']}`, p.{r.chunk['page']})*")
                        return "\n\n".join(parts)

            # General course overview -> concise focused lines
            bullets = self._extract_relevant_lines(query, results, max_items=6)
            if bullets:
                parts.extend(bullets)
                return "\n\n".join(parts)

        # 6. General regulation / multi-topic query -> crisp single-answer bullets
        bullets = self._extract_relevant_lines(query, results, max_items=4)
        if bullets:
            return "\n".join(bullets)

        # Last-resort concise single excerpt
        top = results[0].chunk
        snippet = top["text"][:650].rsplit("\n", 1)[0]
        return f"{snippet}\n\n*Source: `{top['source_file']}`, Page {top['page']} ({top['section']})*"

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

        # Semester-only course-list questions are answered directly from the
        # indexed course catalogue. They should not depend on semantic retrieval
        # scoring, which can incorrectly mark short queries such as "S6 courses"
        # as out of scope.
        intent = self.parse_query_intent(query)
        if (
            intent["semesters"]
            and len(intent["semesters"]) == 1
            and not intent["explicit_codes"]
            and not intent["matched_courses"]
            and re.search(r"\\b(list|courses?|subjects?|credits?|curriculum)\\b", query, re.I)
        ):
            sem_courses = [c for c in self.courses if c["semester"] == intent["semesters"][0]]
            if sem_courses:
                answer = self.synthesize_offline(query, [], intent)
                return {
                    "answer": answer,
                    "results": [],
                    "in_scope": True,
                    "mode_used": "offline_catalogue",
                }

        results, intent, is_in_scope = self.retrieve(
            query=query,
            top_k=top_k,
            semester_filter=semester_filter,
            course_filter=course_filter,
        )

        if not is_in_scope or not results:
            return {
                "answer": (
                    "I could not find reliable information for this question in the provided ER files "
                    "(`er-curriculum-syllabus.pdf` and `b-tech-e-r-s3-s8-syllabus-2024-scheme.pdf`).\n\n"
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
                ans = "> *Gemini API key not set — showing Offline Grounded answer directly from the two ER PDFs.*\n\n" + ans
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "offline_fallback"}
            try:
                ans = self.synthesize_gemini(
                    query=query,
                    context_str=context_str,
                    api_key=key,
                    model_name=model_name or "gemini-2.5-flash",
                    history=history,
                )
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "gemini"}
            except Exception as exc:
                ans = self.synthesize_offline(query, results, intent)
                ans = f"> *Gemini call failed (`{exc}`) — showing Offline Grounded answer from the two ER PDFs.*\n\n" + ans
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "offline_fallback"}

        if mode == "ollama":
            try:
                ans = self.synthesize_ollama(
                    query=query,
                    context_str=context_str,
                    model_name=model_name or "llama3.2",
                    base_url=ollama_url,
                )
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "ollama"}
            except Exception as exc:
                ans = self.synthesize_offline(query, results, intent)
                ans = f"> *Ollama unavailable (`{exc}`) — showing Offline Grounded answer from the two ER PDFs.*\n\n" + ans
                return {"answer": ans, "results": results, "in_scope": True, "mode_used": "offline_fallback"}

        ans = self.synthesize_offline(query, results, intent)
        return {"answer": ans, "results": results, "in_scope": True, "mode_used": "offline"}
