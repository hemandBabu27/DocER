import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.config import CHUNKS_PATH, META_PATH, SOURCE_FILES
from src.ingest import build_index
from src.rag_engine import ERDocsRAG

load_dotenv()

st.set_page_config(
    page_title="ER Docs — ER Curriculum & Syllabus Chatbot",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .er-banner {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(14, 116, 144, 0.14), rgba(30, 64, 175, 0.10));
        border: 1px solid rgba(56, 189, 248, 0.25);
        margin-bottom: 1rem;
    }
    .er-badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(14, 116, 144, 0.18);
        border: 1px solid rgba(56, 189, 248, 0.35);
        margin-right: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading ER Docs knowledge index...")
def load_rag(_index_stamp: float) -> ERDocsRAG:
    if not CHUNKS_PATH.exists():
        build_index()
    return ERDocsRAG()


def main():
    try:
        stamp = META_PATH.stat().st_mtime if META_PATH.exists() else 0.0
        rag = load_rag(stamp)
    except Exception as exc:
        st.error(f"Failed to load ER Docs index: {exc}")
        if st.button("Build Index Now"):
            with st.spinner("Indexing the two ER PDFs..."):
                build_index()
                st.cache_resource.clear()
                st.rerun()
        st.stop()

    # Sidebar
    with st.sidebar:
        st.title("⚡ ER Docs")
        st.caption("TKMCE • B.Tech Electrical & Computer Engineering (2024 Scheme)")

        st.markdown("**Indexed Source Files (Closed-Book):**")
        for sf in SOURCE_FILES:
            st.markdown(f"- `{sf['filename']}`")

        col1, col2 = st.columns(2)
        col1.metric("Chunks", rag.meta.get("total_chunks", len(rag.chunks)))
        col2.metric("Courses", rag.meta.get("total_courses", len(rag.courses)))

        st.divider()
        st.subheader("🎯 Scope Filters")
        sem_options = ["All"] + sorted(
            {c["semester"] for c in rag.chunks},
            key=lambda s: (0, int(s[1:])) if s.startswith("S") and s[1:].isdigit() else (1, s),
        )
        semester_filter = st.selectbox("Semester / Section", sem_options, index=0)

        filtered_courses = [
            c for c in rag.courses
            if semester_filter == "All" or c["semester"] == semester_filter
        ]
        course_options = ["All"] + [
            f"{c['course_code']} — {c['course_title']}" for c in filtered_courses
        ]
        course_filter = st.selectbox("Course", course_options, index=0)

        st.divider()
        st.subheader("🧠 Answer Mode")
        mode_choice = st.radio(
            "Synthesis Engine",
            options=["Offline Grounded (No API Key)", "Gemini (API Key)", "Local Ollama"],
            index=0,
            help="Every mode retrieves strictly from the two ER PDFs only.",
        )

        api_key = ""
        model_name = None
        ollama_url = "http://localhost:11434"

        if mode_choice == "Gemini (API Key)":
            mode = "gemini"
            api_key = st.text_input(
                "Gemini API Key",
                value=os.getenv("GEMINI_API_KEY", ""),
                type="password",
                placeholder="AIza...",
            )
            model_name = st.text_input("Gemini Model", value="gemini-2.5-flash")
        elif mode_choice == "Local Ollama":
            mode = "ollama"
            ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")
            model_name = st.text_input("Ollama Model", value="llama3.2")
        else:
            mode = "offline"

        top_k = st.slider("Retrieved Passages (Top-K)", min_value=3, max_value=12, value=7)

        st.divider()
        c_btn1, c_btn2 = st.columns(2)
        if c_btn1.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        if c_btn2.button("Rebuild Index", use_container_width=True):
            with st.spinner("Re-indexing both ER PDFs..."):
                build_index()
                st.cache_resource.clear()
            st.rerun()

    # Main header
    st.markdown(
        """
        <div class="er-banner">
            <h2 style="margin:0 0 0.35rem 0;">⚡ ER Docs — Curriculum &amp; Syllabus Assistant</h2>
            <p style="margin:0 0 0.5rem 0;">
                Ask anything about <strong>B.Tech Electrical &amp; Computer Engineering (2024 Scheme)</strong> — credits, CIA/ESE marks,
                grading &amp; passing rules, S1–S8 course syllabi, modules, textbooks, labs, COs, electives, minors, honours, and activity points.
            </p>
            <span class="er-badge">Strictly Grounded in Provided ER PDFs Only</span>
            <span class="er-badge">Page &amp; Course Citations Included</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick-pick prompts
    st.caption("Quick Questions:")
    quick_questions = [
        "What are the passing criteria and grading scale (CGPA)?",
        "List all Semester 4 courses with credits and CIA/ESE marks",
        "What is the Module 3 syllabus for 24ERT402 Signals & Systems?",
        "What are the textbooks and lab experiments for 24ERP304 Data Structures?",
        "How do Minor and Honours 20 additional credits work?",
        "What are the activity point requirements and credit calculation formula?",
    ]
    q_cols = st.columns(3)
    picked_prompt = None
    for idx, q_txt in enumerate(quick_questions):
        if q_cols[idx % 3].button(q_txt, key=f"quick_{idx}", use_container_width=True):
            picked_prompt = q_txt

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I am **ER Docs** ⚡. I answer questions **strictly from your two official ER files** "
                    "(`er-curriculum-syllabus.pdf` and `b-tech-e-r-s3-s8-syllabus-2024-scheme.pdf`).\n\n"
                    "Ask me about any course code (like `24ERT402`, `24ERP304`, `24ERJ303`), semester syllabus, "
                    "credits, CIA/ESE pattern, textbooks, electives, minors, honours, or academic rules!"
                ),
                "sources": [],
            }
        ]

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📚 View Grounded Sources ({len(msg['sources'])} excerpts)"):
                    for idx, src in enumerate(msg["sources"], 1):
                        course_tag = f" | `{src['course_code']}` {src['course_title']}" if src.get("course_code") else ""
                        st.markdown(
                            f"**{idx}. `{src['source_file']}` — Page {src['page']}** "
                            f"({src['semester']} • {src['section']}{course_tag}) "
                            f"`score={src['score']:.3f}`"
                        )
                        st.text(src["text"][:900] + ("..." if len(src["text"]) > 900 else ""))

    user_input = st.chat_input("Ask ER Docs about courses, credits, marks, modules, textbooks, rules...")
    prompt = picked_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching ER curriculum & syllabus documents..."):
                response = rag.answer_question(
                    query=prompt,
                    mode=mode,
                    api_key=api_key,
                    model_name=model_name,
                    ollama_url=ollama_url,
                    semester_filter=semester_filter,
                    course_filter=course_filter,
                    history=st.session_state.messages[:-1],
                    top_k=top_k,
                )
            st.markdown(response["answer"])

            sources_payload = []
            for r in response.get("results", []):
                ch = r.chunk
                sources_payload.append(
                    {
                        "source_file": ch["source_file"],
                        "page": ch["page"],
                        "semester": ch["semester"],
                        "section": ch["section"],
                        "course_code": ch.get("course_code", ""),
                        "course_title": ch.get("course_title", ""),
                        "score": r.score,
                        "text": ch["text"],
                    }
                )

            if sources_payload:
                with st.expander(f"📚 View Grounded Sources ({len(sources_payload)} excerpts)"):
                    for idx, src in enumerate(sources_payload, 1):
                        course_tag = f" | `{src['course_code']}` {src['course_title']}" if src.get("course_code") else ""
                        st.markdown(
                            f"**{idx}. `{src['source_file']}` — Page {src['page']}** "
                            f"({src['semester']} • {src['section']}{course_tag}) "
                            f"`score={src['score']:.3f}`"
                        )
                        st.text(src["text"][:900] + ("..." if len(src["text"]) > 900 else ""))

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response["answer"],
                "sources": sources_payload,
            }
        )


if __name__ == "__main__":
    main()
